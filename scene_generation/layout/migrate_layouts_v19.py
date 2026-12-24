import argparse
import concurrent.futures
import copy
import hashlib
import json
import math
import random
import time
from collections import Counter,defaultdict
from pathlib import Path
from audit_sizes import ROOT,PIPELINE,MANIFEST
from ase_balance_layouts_v4 import (asset_selection_usable,generated_record,room_polygons,box_in_polygon,
    find_asset_pose,floor_pose,ceiling_height,stable_int)

CATALOG=PIPELINE/'asset_catalog_size_calibrated_v19.json'
OUT=MANIFEST.parent.parent/'_layout_build_v19_size_calibrated_fine110'
ASSETS={};POOLS={};CATALOG_REFERENCE={}

def initialize():
    global ASSETS,POOLS,CATALOG_REFERENCE
    payload=CATALOG.read_bytes();catalog=json.loads(payload)
    CATALOG_REFERENCE=dict(path=str(CATALOG),sha256=hashlib.sha256(payload).hexdigest())
    ASSETS={u:a for u,a in catalog['assets'].items() if asset_selection_usable(a)}
    POOLS=defaultdict(list)
    for uid,a in ASSETS.items():POOLS[a['fine_category']].append(uid)
    for pool in POOLS.values():pool.sort()

def fixed(doc):return {str(i):r for i,r in doc['instances'].items() if r.get('asset',{}).get('asset_id')}
def bounds(r):
    b=r['resolved_obb'];c=b['center'];s=b['size'];co=abs(math.cos(b['yaw']));si=abs(math.sin(b['yaw']))
    dx=(s[0]*co+s[1]*si)/2;dy=(s[0]*si+s[1]*co)/2
    return (c[0]-dx,c[1]-dy,c[2]-s[2]/2,c[0]+dx,c[1]+dy,c[2]+s[2]/2)
def parent(r):return next((str(rel['parent']) for rel in r.get('relations',[]) if rel.get('type')=='supported_by' and rel.get('parent') is not None),None)
def overlaps(a,b,aa,bb):
    if a.get('placement_role')=='floor_covering' or b.get('placement_role')=='floor_covering':return False
    if any(min(aa[k+3],bb[k+3])-max(aa[k],bb[k])<=.005 for k in range(3)):return False
    x=a['resolved_obb'];y=b['resolved_obb'];dx=y['center'][0]-x['center'][0];dy=y['center'][1]-x['center'][1]
    for angle in (x['yaw'],x['yaw']+math.pi/2,y['yaw'],y['yaw']+math.pi/2):
        separation=abs(dx*math.cos(angle)+dy*math.sin(angle))
        radius=sum((z['size'][0]*abs(math.cos(z['yaw']-angle))+z['size'][1]*abs(math.sin(z['yaw']-angle)))/2 for z in (x,y))
        if radius-separation<=.005:return False
    return True
def collisions(doc):
    rows=list(fixed(doc).items());bs={i:bounds(r) for i,r in rows};ps={i:parent(r) for i,r in rows};out=set()
    for index,(i,a) in enumerate(rows):
        for j,b in rows[index+1:]:
            if ps[i]==j or ps[j]==i:continue
            if overlaps(a,b,bs[i],bs[j]):out.add(tuple(sorted((i,j))))
    return out
def fit_scale(asset,target):
    native=sorted(asset['native_size'][:2],reverse=True)+[asset['native_size'][2]]
    ratios=sorted(t/n for t,n in zip(target,native))
    return bounded(asset,ratios[1])
def bounded(asset,scale):
    policy=asset['physical_size_policy']
    return min(policy['scale_max']*(1-1e-7),max(policy['scale_min']*(1+1e-7),scale))
def update(record,asset,scale,bottom=None,yaw=None,relations=None,reason='v19_size_calibration'):
    old=record['render_pose'];bottom=bottom if bottom is not None else old['bottom_center'];yaw=old['yaw'] if yaw is None else yaw
    relations=copy.deepcopy(record.get('relations',[])) if relations is None else relations
    probe=generated_record(asset['asset_uid'],asset,bounded(asset,scale),bottom,yaw,relations,reason,int(record.get('render_instance_id') or 0))
    assert probe['fine_class']==record['fine_class'],(probe['fine_class'],record['fine_class'])
    for key in ('asset','render_pose','resolved_obb','resolved_aabb_min','resolved_aabb_max','obb','aabb_min','aabb_max','relations','placement_role'):
        record[key]=probe[key]
    record.setdefault('size_repair_v19',[]).append(reason)

def choose(record,scene,iid):
    pool=POOLS[record['fine_class']];target=record['resolved_obb']['size']
    def score(uid):
        a=ASSETS[uid];s=fit_scale(a,target);dims=sorted(a['native_size'][:2],reverse=True)+[a['native_size'][2]]
        return sum(abs(math.log(max(t,1e-6)/(d*s))) for t,d in zip(target,dims))+(0 if a['placement_role']==record.get('placement_role') else 1)
    pool=sorted(pool,key=lambda u:(score(u),u))[:12]
    return ASSETS[min(pool,key=lambda u:score(u)+.15*(stable_int(19,scene,iid,u)%1000)/1000)]

def support_height(r):
    asset=ASSETS[r['asset']['asset_id']];bottom=r['render_pose']['bottom_center'][2];scale=r['render_pose']['scale_xyz'][0]
    if asset.get('support_surfaces'):
        heights=[s['center'][2] for s in asset['support_surfaces'] if s.get('kind')=='horizontal_rectangle' and s.get('center')]
        if heights:return bottom+max(heights)*scale
    return bottom+r['resolved_obb']['size'][2]
def support_update(child,oldchild,par,oldpar):
    before=oldpar['resolved_obb'];after=par['resolved_obb'];bottom=list(child['render_pose']['bottom_center'])
    dx=oldchild['render_pose']['bottom_center'][0]-before['center'][0];dy=oldchild['render_pose']['bottom_center'][1]-before['center'][1]
    co=math.cos(before['yaw']);si=math.sin(before['yaw']);u=(co*dx+si*dy)/max(before['size'][0],1e-8);v=(-si*dx+co*dy)/max(before['size'][1],1e-8)
    co=math.cos(after['yaw']);si=math.sin(after['yaw']);x=u*after['size'][0];y=v*after['size'][1]
    bottom[:2]=[after['center'][0]+co*x-si*y,after['center'][1]+si*x+co*y]
    soft=child.get('placement_role')=='soft_surface' or any(rel.get('support_mode')=='soft_surface' for rel in child.get('relations',[]))
    if soft:
        fraction=(oldchild['render_pose']['bottom_center'][2]-oldpar['render_pose']['bottom_center'][2])/max(before['size'][2],1e-8)
        bottom[2]=par['render_pose']['bottom_center'][2]+max(0,min(1,fraction))*after['size'][2]
    else:bottom[2]=support_height(par)
    asset=ASSETS[child['asset']['asset_id']]
    update(child,asset,child['render_pose']['scale_xyz'][0],bottom=bottom,reason='v19_follow_calibrated_support')

def support_fits(child,par):
    b=par['resolved_obb'];co=math.cos(b['yaw']);si=math.sin(b['yaw'])
    for x,y in child['resolved_obb']['corners_xy']:
        dx=x-b['center'][0];dy=y-b['center'][1]
        if abs(co*dx+si*dy)>b['size'][0]/2+.015 or abs(-si*dx+co*dy)>b['size'][1]/2+.015:return False
    return True
def descendants(doc,iid):
    group={iid};rows=fixed(doc)
    for _ in range(len(rows)):
        more={i for i,r in rows.items() if parent(r) in group}
        if more<=group:break
        group.update(more)
    return group

def outside_floor(doc,rooms):
    if not rooms:return set()
    return {i for i,r in fixed(doc).items() if r.get('placement_role') in ('floor_freestanding','floor_against_wall','floor_covering')
            and not any(box_in_polygon(r['resolved_obb'],p) for p in rooms)}

def supported_poses(doc,asset,scale,soft=False):
    parents=[]
    for iid,record in fixed(doc).items():
        role=record.get('placement_role');fine=record['fine_class']
        if role not in ('floor_freestanding','floor_against_wall'):continue
        if soft and fine not in ('bed','sofa','loveseat','sectional_sofa','armchair','bench','stool','ottoman','mattress','chaise_lounge','single_seat_sofa'):continue
        if not soft and fine not in ('desk','dining_table','coffee_table','side_table','console_table','cabinet','nightstand','dresser','chest_of_drawers','sideboard','tv_stand','storage_bench','storage_chest','tool_cabinet','safe','shelf','bookcase','sink_cabinet'):continue
        z=support_height(record)
        if not soft and not .20<=z<=1.5:continue
        parents.append((iid,record,z))
    parents.sort(key=lambda p:-math.prod(p[1]['resolved_obb']['size'][:2]))
    for iid,record,z in parents:
        box=record['resolved_obb'];native=asset['native_size'];long=max(native[:2]);short=min(native[:2])
        fit=min((box['size'][0]-.025)/long,(box['size'][1]-.025)/short,scale)
        if fit<asset['physical_size_policy']['scale_min']:continue
        s=bounded(asset,fit)
        yaw=box['yaw']-(0 if native[0]>=native[1] else math.pi/2)
        dx=max(0,(box['size'][0]-long*s)/2-.012);dy=max(0,(box['size'][1]-short*s)/2-.012)
        if soft:z=record['render_pose']['bottom_center'][2]+min(.65,box['size'][2]*.55)
        co=math.cos(box['yaw']);si=math.sin(box['yaw'])
        for u in (0,-.9,.9,-.45,.45):
            for v in (0,-.9,.9,-.45,.45):
                x=u*dx;y=v*dy
                bottom=[box['center'][0]+co*x-si*y,box['center'][1]+si*x+co*y,z]
                relations=[dict(type='supported_by',parent=iid,surface_id='v19_calibrated_top',support_mode='soft_surface' if soft else 'horizontal_surface',surface_uv=[x/box['size'][0],y/box['size'][1]])]
                yield s,bottom,yaw,relations,'v19_physical_support_packing'

def relocate(doc,iid,baseline,scene,rooms,attempt):
    rows=fixed(doc);group=descendants(doc,iid);saved={i:copy.deepcopy(rows[i]) for i in sorted(group)}
    root=saved[iid];original_uid=root['asset']['asset_id'];asset=ASSETS[original_uid]
    candidates=[asset]
    if attempt>=2:
        pool=sorted(POOLS[root['fine_class']],key=lambda u:math.prod(ASSETS[u]['native_size'][:2])*ASSETS[u]['physical_size_policy']['scale_min']**2)
        candidates += [ASSETS[u] for u in pool[:6] if u!=original_uid]
    for i in sorted(group):doc['instances'].pop(i)
    rest=list(fixed(doc).items());restbounds={i:bounds(r) for i,r in rest}
    for asset in candidates:
        poses=[]
        scale=bounded(asset,root['render_pose']['scale_xyz'][0] if asset['asset_uid']==original_uid else 1.)
        if attempt>=1:scale=bounded(asset,asset['physical_size_policy']['scale_min']*1.01)
        if asset['placement_role'] in ('supported_small','soft_surface','desk_edge_attached','attached_plumbing'):
            poses.extend(supported_poses(doc,asset,scale,soft=asset['placement_role']=='soft_surface'))
        if root.get('placement_role') in ('floor_freestanding','floor_against_wall','floor_covering'):
            p=root['render_pose'];rng=random.Random(stable_int(19,scene,iid,attempt,asset['asset_uid']))
            for n in range(90):
                angle=rng.uniform(-math.pi,math.pi);radius=(.1+n*.04)*(1+attempt*.5)
                xy=[p['bottom_center'][0]+radius*math.cos(angle),p['bottom_center'][1]+radius*math.sin(angle)]
                poses.append((scale,xy+[p['bottom_center'][2]],p['yaw'] if n<30 else rng.uniform(-math.pi,math.pi),[], 'v19_local_floor_relocation'))
            if attempt>=2:
                for polygon in rooms:
                    xs=[p[0] for p in polygon];ys=[p[1] for p in polygon]
                    for xstep in range(1,12):
                        for ystep in range(1,12):
                            xy=[min(xs)+(max(xs)-min(xs))*xstep/12,min(ys)+(max(ys)-min(ys))*ystep/12]
                            for yaw in (0.,math.pi/2):
                                poses.append((scale,xy+[p['bottom_center'][2]],yaw,[],'v19_whole_room_grid_relocation'))
        for n in range(4):
            pose=find_asset_pose(doc,asset,19,f'v19:{scene}:{iid}:{attempt}:{n}')
            if pose and abs(bounded(asset,pose[0])-pose[0])<1e-5:poses.append(pose)
        for pose in poses:
            s,bottom,yaw,relations,method=pose
            probe=copy.deepcopy(root);update(probe,asset,s,bottom,yaw,relations,method)
            if asset['placement_role'] in ('floor_freestanding','floor_against_wall','floor_covering') and rooms and not any(box_in_polygon(probe['resolved_obb'],p) for p in rooms):continue
            bb=bounds(probe)
            if any(j!=parent(probe) and overlaps(probe,other,bb,restbounds[j]) for j,other in rest):continue
            probes={iid:probe};waiting=group-{iid}
            for _ in range(len(waiting)+1):
                progressed=False
                for childid in sorted(waiting,key=lambda i:(-math.prod(saved[i]['resolved_obb']['size'][:2]),i)):
                    par=parent(saved[childid])
                    if par not in probes:continue
                    child=copy.deepcopy(saved[childid]);support_update(child,saved[childid],probes[par],saved[par])
                    def child_ok(candidate):
                        if not support_fits(candidate,probes[par]):return False
                        bb=bounds(candidate)
                        if any(j!=par and overlaps(candidate,r,bb,bounds(r)) for j,r in probes.items()):return False
                        return not any(j!=par and overlaps(candidate,r,bb,restbounds[j]) for j,r in rest)
                    if not child_ok(child):
                        child_asset=ASSETS[child['asset']['asset_id']]
                        support_doc={'instances':{par:probes[par]}}
                        for cs,cb,cy,cr,cm in supported_poses(support_doc,child_asset,child['render_pose']['scale_xyz'][0],soft=child_asset['placement_role']=='soft_surface'):
                            candidate=copy.deepcopy(child);update(candidate,child_asset,cs,cb,cy,cr,cm)
                            if child_ok(candidate):child=candidate;break
                        else:continue
                    probes[childid]=child;waiting.remove(childid);progressed=True
                if not progressed:break
            if waiting:continue
            valid=True
            for i,r in probes.items():
                par=parent(r)
                parent_record=probes.get(par) or doc['instances'].get(par)
                if parent_record and not support_fits(r,parent_record):valid=False;break
                bb=bounds(r)
                for j,other in rest:
                    if par==j or parent(other)==i:continue
                    if overlaps(r,other,bb,restbounds[j]):valid=False;break
                if not valid:break
            if not valid:continue
            for i,r in probes.items():doc['instances'][i]=r
            return True
    for i,r in saved.items():doc['instances'][i]=r
    return False

def migrate(row,repair=True):
    payload=Path(row['output']).read_bytes();doc=json.loads(payload);old=fixed(doc);original=copy.deepcopy(old)
    counts_before=Counter(r['fine_class'] for r in old.values());baseline=collisions(doc);changed=set();stats=Counter()
    rooms=room_polygons(doc.get('structure',[]));baseline_outside=outside_floor(doc,rooms)
    for iid,record in old.items():
        uid=record['asset']['asset_id'];asset=ASSETS.get(uid)
        if asset is None:asset=choose(record,row['scene_key'],iid);stats['excluded_replacements']+=1
        prior=record['render_pose']['scale_xyz'][0]
        scale=bounded(asset,prior if asset['asset_uid']==uid else fit_scale(asset,record['resolved_obb']['size']))
        need=(asset['asset_uid']!=uid or asset['canonical_path']!=record['asset']['path'] or abs(scale-prior)>1e-6)
        if need:
            update(record,asset,scale);changed.add(iid)
            stats['initial_size_or_asset_changes']+=1
    done=set();waiting=set(old)
    for _ in range(len(old)+1):
        progressed=False
        for iid in sorted(waiting):
            record=old[iid];par=parent(record)
            if par in waiting:continue
            if par in old and (par in changed or iid in changed):
                support_update(record,original[iid],old[par],original[par]);changed.add(iid);stats['support_updates']+=1
            waiting.remove(iid);done.add(iid);progressed=True
        if not progressed:break
    failed_support=set()
    if repair:
        for attempt in range(4):
            new=collisions(doc)-baseline
            rows=fixed(doc)
            failed_support={i for i,r in rows.items() if i in changed and parent(r) in rows and not support_fits(r,rows[parent(r)])}
            outside=outside_floor(doc,rooms)-baseline_outside
            if not new and not failed_support and not outside:break
            targets=set(failed_support)|outside
            for a,b in new:
                targets.update((a,b))
            for iid in sorted(targets,key=lambda i:(i not in changed,len(descendants(doc,i)),math.prod(rows[i]['resolved_obb']['size']),i)):
                if relocate(doc,iid,baseline,row['scene_key'],rooms,attempt):stats['relocations']+=1;changed.update(descendants(doc,iid))
        new=collisions(doc)-baseline
        targets=(outside_floor(doc,rooms)-baseline_outside)|{i for pair in new for i in pair}
        targets.update(i for i,r in fixed(doc).items() if i in changed and parent(r) in doc['instances'] and not support_fits(r,doc['instances'][parent(r)]))
        for iid in sorted(targets):
            children=[i for i,r in fixed(doc).items() if parent(r)==iid]
            if not children:continue
            snapshot=copy.deepcopy(doc);root=doc['instances'].pop(iid);ok=True
            for child in sorted(children):
                if not relocate(doc,child,baseline,row['scene_key'],rooms,3):ok=False;break
            doc['instances'][iid]=root
            if ok and relocate(doc,iid,baseline,row['scene_key'],rooms,3):
                stats['support_group_rehomes']+=1;changed.update(children);changed.add(iid)
            else:
                doc.clear();doc.update(snapshot)
    rows=fixed(doc);after=collisions(doc);new=after-baseline
    bad_support=[i for i,r in rows.items() if i in changed and parent(r) in rows and not support_fits(r,rows[parent(r)])]
    physical=[];outside=outside_floor(doc,rooms)-baseline_outside
    for i,r in rows.items():
        a=ASSETS[r['asset']['asset_id']];s=r['render_pose']['scale_xyz'];p=a['physical_size_policy']
        if max(s)-min(s)>1e-6 or not p['scale_min']-1e-6<=s[0]<=p['scale_max']+1e-6:physical.append(i)
        expected=sorted([v*s[0] for v in a['native_size'][:2]],reverse=True)+[a['native_size'][2]*s[0]]
        assert max(abs(x-y) for x,y in zip(expected,r['resolved_obb']['size']))<2e-5,(row['scene_key'],i)
        if abs(r['asset']['uniform_scale']-s[0])>1e-7:
            r['asset']['uniform_scale']=s[0];stats['stale_asset_scale_metadata_synchronized']+=1
    assert Counter(r['fine_class'] for r in rows.values())==counts_before
    assert set(rows)==set(original)
    doc['version']=19;doc['layout_policy']='indoor_size_calibrated_same_fine_replacement_v19'
    doc['asset_catalog']=dict(CATALOG_REFERENCE)
    doc['size_calibration_v19']=dict(source_layout=row['output'],source_sha256=hashlib.sha256(payload).hexdigest(),
        catalog=str(CATALOG),fine_counts_preserved=True,stats=dict(stats),
        baseline_overlap_pairs=len(baseline),remaining_baseline_overlap_pairs=len(after&baseline),
        new_overlap_pairs=[list(p) for p in sorted(new)],support_footprint_failures=bad_support,physical_scale_failures=physical,
        new_floor_boundary_failures=sorted(outside),baseline_floor_boundary_failures=len(baseline_outside))
    path=OUT/'layouts'/row['scene_key']/'layout_3d_v19_size_calibrated.json';path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(doc,separators=(',',':'),ensure_ascii=False)+'\n')
    output=dict(row,output=str(path),source_v18_output=row['output'],version=19,
        size_changes=stats['initial_size_or_asset_changes'],excluded_replacements=stats['excluded_replacements'],
        qa_pass=not (new or bad_support or physical or outside),new_overlap_pairs=len(new),support_failures=len(bad_support),physical_failures=len(physical),boundary_failures=len(outside))
    return dict(row=output,counts=dict(counts_before),uids=dict(Counter(r['asset']['asset_id'] for r in rows.values())),stats=dict(stats))

def batch(rows):
    results=[]
    for row in rows:
        try:results.append(migrate(row))
        except Exception as error:
            import traceback
            results.append(dict(error=str(error),scene=row['scene_key'],traceback=traceback.format_exc()))
    return results

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--sample',action='store_true');parser.add_argument('--workers',type=int,default=16);parser.add_argument('--retry',action='store_true');args=parser.parse_args()
    initialize()
    rows=[json.loads(line) for line in MANIFEST.open() if line.strip()]
    if args.sample:rows=[r for r in rows if r['scene_key'] in {'12883','11646','97722','11072'}]
    if args.retry:
        bad={r['scene_key'] for r in map(json.loads,(OUT/'scene_manifest_v19.jsonl').open()) if not r['qa_pass']}
        if not (OUT/'switch_variant_v19_migrated.json').exists():
            chip='artiverse/switch/3dw/21cc8f0141ab8b5815857104a260dcac'
            previous=json.loads((OUT/'results_full.json').read_bytes())
            bad.update(r['row']['scene_key'] for r in previous if 'row' in r and chip in r['uids'])
        rows=[r for r in rows if r['scene_key'] in bad]
    OUT.mkdir(parents=True,exist_ok=True)
    results=[];start=time.time();chunk_size=1 if args.retry else 100
    chunks=[rows[i:i+chunk_size] for i in range(0,len(rows),chunk_size)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,initializer=initialize) as pool:
        for part in pool.map(batch,chunks):
            results.extend(part)
            summary=dict(processed=len(results),expected=len(rows),elapsed_seconds=round(time.time()-start),
                errors=sum('error' in r for r in results),qa_failed=sum(not r['row']['qa_pass'] for r in results if 'row' in r))
            (ROOT/('sample_progress_v19.json' if args.sample else 'migration_progress_v19.json')).write_text(json.dumps(summary,indent=2)+'\n')
            print(json.dumps(summary),flush=True)
    suffix='sample' if args.sample else ('retry' if args.retry else 'full')
    (OUT/f'results_{suffix}.json').write_text(json.dumps(results,separators=(',',':'))+'\n')
    if args.retry:
        previous=json.loads((OUT/'results_full.json').read_bytes())
        replacement={r['row']['scene_key']:r for r in results if 'row' in r}
        previous=[replacement.get(r['row']['scene_key'],r) if 'row' in r else r for r in previous]
        (OUT/'results_full.before_retry.json').write_bytes((OUT/'results_full.json').read_bytes())
        (OUT/'results_full.json').write_text(json.dumps(previous,separators=(',',':'))+'\n')
        results=previous
        (OUT/'switch_variant_v19_migrated.json').write_text(json.dumps(dict(migrated=True,catalog=str(CATALOG)))+'\n')
    if not args.sample:
        good=[r for r in results if 'row' in r]
        with (OUT/'scene_manifest_v19.jsonl').open('w') as stream:
            for r in sorted(good,key=lambda r:r['row']['source_ordinal']):stream.write(json.dumps(r['row'])+'\n')
        totals=defaultdict(Counter);uids=defaultdict(Counter);stats=Counter()
        for r in good:totals[r['row']['split']].update(r['counts']);uids[r['row']['split']].update(r['uids']);stats.update(r['stats'])
        report=dict(layouts=len(good),expected=100414,errors=[r for r in results if 'error' in r],qa_failed=sum(not r['row']['qa_pass'] for r in good),
                    fine_counts_by_split=dict(totals),uid_counts_by_split=dict(uids),stats=dict(stats))
        (OUT/'verification_v19.json').write_text(json.dumps(report,indent=2)+'\n')
    print('DONE '+suffix,flush=True)

if __name__=='__main__':main()
