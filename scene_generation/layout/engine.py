from pathlib import Path
from collections import Counter,defaultdict
import copy
import hashlib
import itertools
import json
import math
import random
import sys

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
sys.path.insert(0,str(HERE))
import rebuild_engine as e
b=e.b;m=e.v.m;v=e.v;a=e.a
CATALOG=Path('/home/share/public_nas/Dataset/3d_object/ASE_AssetScope_V26_NoUnsupportedHanging_20260907/asset_catalog_v26.json')
NAS=Path('/home/share/public_nas/Dataset/3D_scene/ASE_Layouts_V25_UIDFirst_20260907')
ASSETS={};CAT={};SIGNATURE='';CAT_SHA=''


def initialize():
    global ASSETS,CAT,SIGNATURE,CAT_SHA
    raw=CATALOG.read_bytes();CAT=json.loads(raw)
    CAT_SHA=hashlib.sha256(raw).hexdigest()
    active={u for us in CAT['by_fine'].values() for u in us}
    ASSETS={u:CAT['assets'][u] for u in sorted(active)}
    assert len(ASSETS)==6961
    assert not any(r['fine_category'] in {'clothes','towel'} and r.get('placement_requires') for r in ASSETS.values())
    assert not {'door','window','treadmill','exercise_bike'}&set(CAT['by_fine'])
    e.ASSETS=ASSETS;e.CATDOC=CAT;e.CATALOG=CATALOG
    m.CATALOG=CATALOG;m.ASSETS=ASSETS;m.POOLS=defaultdict(list)
    v.ASSETS=ASSETS;v.POOLS=defaultdict(list)
    for u,r in ASSETS.items():m.POOLS[r['fine_category']].append(u);v.POOLS[r['fine_category']].append(u)
    def bounded(asset,scale):
        p=asset['physical_size_policy'];return min(p['scale_max'],max(p['scale_min'],scale))
    m.bounded=bounded
    code_paths={HERE/'engine.py',HERE/'run.py',HERE/'batch.py'}
    code_paths.update(Path(mod.__file__).resolve() for mod in list(sys.modules.values())
        if getattr(mod,'__file__',None) and str(PROJECT) in str(mod.__file__) and str(mod.__file__).endswith('.py'))
    SIGNATURE=hashlib.sha256(raw+b''.join(str(p).encode()+p.read_bytes() for p in sorted(code_paths))).hexdigest()


def density(area):return min(160,60+math.ceil(max(0,area-40)*.12))


def valid(doc,record,rooms,record_id=None):
    if not e.wall_attachment_ok(doc,record):return False
    role=record['placement_role'];par=m.parent(record)
    if role in {'supported_small','soft_surface','attached_plumbing','desk_edge_attached'}:
        if par not in doc['instances'] or not m.support_fits(record,doc['instances'][par]):return False
    if role in {'floor_against_wall','floor_freestanding','floor_covering'}:
        if not any(b.box_in_polygon(record['resolved_obb'],p) for p in rooms):return False
    bb=m.bounds(record)
    for iid,other in m.fixed(doc).items():
        if record_id is not None and m.parent(other)==record_id:continue
        if role=='floor_covering' and other['placement_role']=='floor_covering':
            x=copy.deepcopy(record['resolved_obb']);y=copy.deepcopy(other['resolved_obb'])
            x['center'][2]=y['center'][2]=0;x['size'][2]=y['size'][2]=1
            if b.boxes_overlap(x,y,margin=.005):return False
        if iid!=par and m.overlaps(record,other,bb,m.bounds(other)):return False
    if role!='floor_covering':
        for op in v.opening_boxes(doc):
            other={'resolved_obb':op}
            if m.overlaps(record,other,bb,m.bounds(other)):return False
    return True


def poses(doc,asset,seed,salt):
    role=asset['placement_role'];p=asset['physical_size_policy']
    if asset['fine_category'] in {'clothes','towel'} and asset.get('placement_requires'):return
    if role in {'supported_small','soft_surface','attached_plumbing','desk_edge_attached'}:
        scale=m.bounded(asset,1.)
        for pose in m.supported_poses(doc,asset,scale,soft=role=='soft_surface'):
            if role=='attached_plumbing':
                par=next((r.get('parent') for r in pose[3] if r.get('type')=='supported_by'),None)
                if doc['instances'].get(par,{}).get('fine_class')!='sink_cabinet':continue
            yield pose
    for trial in range(3):
        pose=b.find_asset_pose(doc,asset,seed,f'{salt}:{trial}')
        if pose:
            s,bottom,yaw,rels,method=pose
            if p['scale_min']-1e-7<=s<=p['scale_max']+1e-7:yield pose


class Planner:
    def __init__(self,quotas,seed):
        self.quotas=quotas;self.seed=seed;self.counts=Counter();self.stats=Counter()
        self.pools=defaultdict(list)
        for u,r in ASSETS.items():self.pools[r['fine_category']].append(u)
        self.fine_quota={f:sum(quotas.get(u,0) for u in us) for f,us in self.pools.items()}
        self.fine_counts=Counter()

    def uid_util(self,u,scene_uid,split):
        return (self.counts[u]+scene_uid[u])/max(1,self.quotas.get(u,0)) if split=='train' else scene_uid[u]

    def cap(self,f,area):
        if f in {'rug','floor_mat'}:return max(1,math.ceil(area/80))
        if area<25 and f in {'cap_pen','mechanical_pen','book','cup','bowl','plate','bottle','remote','mouse'}:return 12
        if f in {'bed','refrigerator','washing_machine','toilet','dishwasher','oven','piano'}:return max(1,math.ceil(area/100))
        if f in {'book','cup','bowl','plate','pillow','cushion','towel'}:return max(8,min(24,math.ceil(area/8)))
        if f in {'dining_chair','stool','bar_stool','single_seat_sofa'}:return max(4,math.ceil(area/20))
        return max(3,min(8,math.ceil(area/30)))

    def order(self,doc,split,roles,failed,area,allowed_fines=None):
        fixed=m.fixed(doc);su=Counter(r['asset']['asset_id'] for r in fixed.values());sf=Counter(r['fine_class'] for r in fixed.values())
        contextsets=b.room_contexts(doc,b.room_polygons(doc['structure']))
        contexts=set().union(*contextsets) if contextsets else set()
        fine=[]
        for f,us in self.pools.items():
            if allowed_fines is not None and f not in allowed_fines:continue
            if failed[f]>=2 or sf[f]>=self.cap(f,area):continue
            candidates=[]
            for u in us:
                r=ASSETS[u]
                if su[u] or (roles is not None and r['placement_role'] not in roles):continue
                if split=='train' and self.counts[u]+su[u]>=self.quotas.get(u,0):continue
                if not a.context_allows(r,contexts):continue
                if r['fine_category'] in {'clothes','towel'} and r.get('placement_requires'):continue
                if area<25 and f=='exercise_equipment':continue
                candidates.append(u)
            if not candidates:continue
            candidates.sort(key=lambda u:(self.uid_util(u,su,split),b.stable_int(self.seed,doc['scene'],len(fixed),u)))
            util=(self.fine_counts[f]+sf[f])/max(1,self.fine_quota[f]) if split=='train' else sf[f]/max(1,len(us))
            fine.append((util,b.stable_int(self.seed,doc['scene'],f),f,candidates[:8]))
        fine.sort()
        return fine

    def insert(self,doc,u,rooms,phase):
        asset=ASSETS[u]
        for s,bottom,yaw,relations,method in poses(doc,asset,self.seed,f'{phase}:{len(m.fixed(doc))}:{u}'):
            if asset['fine_category'] in v.BINS:
                s=.35/asset['native_size'][2]
            probe=b.generated_record(u,asset,s,bottom,yaw,relations,method,1)
            area=doc['_v25_area']
            if probe['placement_role'] in {'floor_against_wall','floor_freestanding'}:
                occupied=sum(math.prod(r['resolved_obb']['size'][:2]) for r in m.fixed(doc).values() if r['placement_role'] in {'floor_against_wall','floor_freestanding'})
                if occupied+math.prod(probe['resolved_obb']['size'][:2])>area*.60:continue
            if asset['placement_role']=='attached_plumbing' and doc['instances'].get(m.parent(probe),{}).get('fine_class')!='sink_cabinet':continue
            if not valid(doc,probe,rooms):continue
            iid=f'v25:{u}'
            probe['training_semantic']=asset['fine_category']
            probe['provenance'].update(generator='v25_uid_budgeted_rebuild',phase=phase)
            doc['instances'][iid]=probe;return True
        return False

    def fill(self,doc,target,split,roles,area,phase,allowed_fines=None):
        failed=Counter();rooms=b.room_polygons(doc['structure'])
        while len(m.fixed(doc))<target:
            placed=False
            for _,_,fine,candidates in self.order(doc,split,roles,failed,area,allowed_fines)[:35]:
                for u in candidates:
                    if self.insert(doc,u,rooms,phase):placed=True;break
                if placed:break
                failed[fine]+=1
            if not placed:break

    def build(self,row):
        counts=self.counts.copy();fines=self.fine_counts.copy();seed=self.seed;best=None
        try:
            for attempt in range(6):
                self.counts=counts.copy();self.fine_counts=fines.copy();self.seed=seed+attempt*15485863
                doc,result=self.build_attempt(row)
                doc['rebuild_v25']['placement_attempt']=attempt+1
                if best is None or result['count']>best[1]['count']:best=(doc,result)
                if result['count']>=result['target']:break
            self.counts=counts.copy();self.fine_counts=fines.copy()
            if row['split']=='train':
                self.counts.update(best[1]['uid']);self.fine_counts.update(best[1]['fine'])
            return best
        except Exception:
            self.counts=counts;self.fine_counts=fines;raise
        finally:self.seed=seed

    def build_attempt(self,row):
        raw=Path(row['source_v2']).read_bytes();doc=json.loads(raw)
        assert doc['version']==2 and str(doc['scene'])==row['base_scene']
        doc.update(scene=row['scene_key'],base_scene=row['base_scene'],split=row['split'])
        for r in doc['instances'].values():
            if r.get('asset'):a.clear_render_binding(r,'v25_original_source_rebuild')
        area=row['floor_area_m2'];target=density(area);split=row['split']
        doc['_v25_area']=area
        floor_target=max(10,min(target-20,round(target*.48)))
        self.fill(doc,min(4,max(1,math.ceil(area/35))),split,{'floor_against_wall','floor_freestanding'},area,'seed_supports',
            {'desk','dining_table','coffee_table','nightstand','chest_of_drawers','sideboard','tv_stand','cabinet','sink_cabinet'})
        self.fill(doc,floor_target,split,{'floor_against_wall','floor_freestanding','floor_covering'},area,'support_furniture')
        floor_count=len(m.fixed(doc))
        wall_target=max(3,min(8,math.ceil(area/35)))
        self.fill(doc,floor_count+wall_target,split,{'wall_mounted'},area,'wall_enrichment')
        self.fill(doc,target,split,{'supported_small','soft_surface','attached_plumbing','desk_edge_attached'},area,'surface_objects')
        if len(m.fixed(doc))<target:self.fill(doc,target,split,None,area,'remaining_capacity')
        doc.pop('_v25_area',None)
        fixed=m.fixed(doc)
        for index,(iid,r) in enumerate(sorted(fixed.items()),1):
            r['render_instance_id']=index;r['training_semantic']=r['fine_class']
        doc.update(version=25,layout_policy='uid_first_area_adaptive_original_ase_v25',
            asset_catalog=dict(path=str(CATALOG),sha256=CAT_SHA))
        doc['rebuild_v25']=dict(build_signature=SIGNATURE,source_v2=row['source_v2'],source_sha256=hashlib.sha256(raw).hexdigest(),
            source_stage='original_ASE_v2_no_old_asset_bindings',floor_area_m2=area,target_instances=target,
            actual_instances=len(fixed),wall_target=wall_target,wall_actual=sum(r['placement_role']=='wall_mounted' for r in fixed.values()),
            density_pass=len(fixed)>=60,asset_scope_complete=True)
        errors=e.audit_document(doc)
        if errors:raise RuntimeError(str(errors[:12]))
        uid=Counter(r['asset']['asset_id'] for r in fixed.values());fine=Counter(r['fine_class'] for r in fixed.values())
        if split=='train':
            assert all(self.counts[u]+n<=self.quotas[u] for u,n in uid.items())
            self.counts.update(uid);self.fine_counts.update(fine)
        return doc,dict(uid=uid,fine=fine,count=len(fixed),target=target,area=area,qa_pass=True,density_pass=len(fixed)>=60)
