import argparse
import concurrent.futures
import copy
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import migrate_layouts_v19 as m
from ase_balance_layouts_v4 import (asset_selection_usable, generated_record,
    room_polygons, box_in_polygon, wall_segments, ceiling_height, point_in_polygon)

ROOT = Path(__file__).resolve().parent / 'v20'
OUT = m.OUT.parent / '_layout_build_v20_indoor_semantics_walls'
CATALOG = m.PIPELINE / 'asset_catalog_indoor_semantics_v20.json'
BINS = {'pedal_bin', 'lidded_bin', 'wheelie_bin', 'dumpster'}
OUTDOOR = {'wheelie_bin', 'dumpster'}
DECOR = {'painting', 'picture_frame', 'wall_clock', 'wall_mirror', 'wall_decor'}
ASSETS = {}; POOLS = {}; REF = {}

def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n')
    tmp.replace(path)

def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    assert not CATALOG.exists(), 'Frozen v20 catalog already exists; do not overwrite.'
    source = m.PIPELINE / 'asset_catalog_size_calibrated_v19_release.json'
    catalog = json.loads(source.read_bytes())
    for asset in catalog['assets'].values():
        fine = asset.get('fine_category')
        if fine in OUTDOOR:
            asset['indoor_selection_eligible'] = False
            asset['allowed_room_contexts'] = ['outdoor', 'waste_collection_room']
            asset['semantic_context_policy_v20'] = 'retained_library_asset_not_selected_for_unlabeled_ASE_indoor'
        elif fine in BINS:
            asset['semantic_context_policy_v20'] = {
                'unknown_or_general_indoor_height_m': [.30, .40],
                'explicit_kitchen_height_m': [.45, .65],
                'unknown_default_height_m': .35,
                'scale': 'uniform; preserve model proportions',
            }
    catalog['version'] = 20
    catalog['semantic_layout_v20'] = dict(source=str(source),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        scope='ASE indoor bins and decorative wall additions; not a full room-function relabeling',
        outdoor_assets_preserved=True, label_schema_size=110,
        expected_indoor_active_classes=108, raw_occurrences_are_not_exactly_balanced=True)
    dump(CATALOG, catalog)
    dump(ROOT/'policy.json', dict(version=20, bin_height_m=[.30,.40],
        room_evidence='No trusted authored room-function labels; conservative general indoor policy.',
        outdoor_replacements={'wheelie_bin':'pedal_bin', 'dumpster':'lidded_bin'},
        bin_reference='IKEA HALLBAR 10 L 32.6 cm; reference range, not a recovered metric dimension',
        sources=['https://www.ikea.com/no/en/p/hallbar-bin-light-grey-80548637/',
                 'https://sulo.de/en/trash-can/'],
        wall_target='2 to 4 decorative wall instances per scene, ceil(area/35), max 3 additions',
        wall_safety='inside polygon, clear openings, no newly introduced OBB overlaps, attached to wall inner face',
        balance='separate train-only object sampler: uniform active fine class, uniform UID within fine class; not uniform whole-scene pixels'))

def initialize():
    global ASSETS, POOLS, REF
    m.initialize()
    payload = CATALOG.read_bytes()
    ASSETS = {u:a for u,a in json.loads(payload)['assets'].items() if asset_selection_usable(a)}
    POOLS = defaultdict(list)
    for u,a in ASSETS.items():
        POOLS[a['fine_category']].append(u)
    for p in POOLS.values(): p.sort()
    REF = dict(path=str(CATALOG), sha256=hashlib.sha256(payload).hexdigest())

def seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,parts)).encode()).digest()[:8], 'big')

def set_labels(record, asset):
    record['class'] = asset['semantic_category']
    record['fine_class'] = asset['fine_category']
    record['training_semantic'] = asset['fine_category']

def bin_candidate(record, scene, iid):
    fine = {'wheelie_bin':'pedal_bin', 'dumpster':'lidded_bin'}.get(record['fine_class'], record['fine_class'])
    current = record['asset']['asset_id']
    pool = sorted(POOLS[fine], key=lambda u:seed(scene, iid, u))
    if record['fine_class'] == fine: pool = [current] + [u for u in pool if u != current]
    for uid in pool:
        a = ASSETS[uid]; scale = .35/a['native_size'][2]
        scale = m.bounded(a, scale)
        h = a['native_size'][2]*scale
        if not .30-1e-6 <= h <= .40+1e-6: continue
        return a, scale
    raise ValueError('No physical indoor bin candidate: '+fine)

def replace_bin(doc, iid, scene, rooms):
    record = doc['instances'][iid]; old = copy.deepcopy(record)
    a, scale = bin_candidate(record, scene, iid)
    set_labels(record, a)
    yaw = old['resolved_obb']['yaw'] - (0 if a['native_size'][0] >= a['native_size'][1] else math.pi/2)
    m.update(record, a, scale, yaw=yaw, reason='v20_indoor_bin_semantic_size')
    record['provenance'] = dict(origin='generated', generator='semantic_layout_v20',
        source_v19_instance=iid, source_v19_asset=old['asset']['asset_id'],
        source_v19_fine=old['fine_class'], target_asset_uid=a['asset_uid'])
    record['semantic_size_v20'] = dict(source_fine=old['fine_class'],
        source_height_m=old['resolved_obb']['size'][2], target_height_m=record['resolved_obb']['size'][2],
        context='general_indoor_no_trusted_room_function', target_fine=a['fine_category'])
    children = [i for i,r in m.fixed(doc).items() if m.parent(r)==iid]
    for child in children:
        if not m.relocate(doc,child,set(),scene,rooms,3):
            raise ValueError('Cannot safely rehome supported child '+child)
    return old

def opening_boxes(doc):
    return [dict(center=r['center'], size=[r['extent'][0], max(.50,r['extent'][1]),r['extent'][2]],
                 yaw=r.get('yaw',0)) for r in doc['structure']
            if r.get('type') in {'door','window'} and r.get('extent')]

def add_wall(doc, scene, index, rooms):
    rows=m.fixed(doc); occupancy=[(r,m.bounds(r)) for r in rows.values()]
    occupied=Counter(str(rel['structure_id']) for r in rows.values() for rel in r.get('relations',[])
                     if rel.get('type')=='mounted_on' and 'structure_id' in rel)
    used={r['asset']['asset_id'] for r in rows.values()}
    fine_order=sorted(DECOR, key=lambda f:seed(scene,index,f))
    candidates=[]
    for fine in fine_order:
        eligible=[u for u in POOLS[fine] if u not in used and ASSETS[u]['placement_role']=='wall_mounted']
        eligible.sort(key=lambda u:seed(scene,index,u))
        candidates.extend(eligible[:3])
    walls={str(r['id']):r for r in doc['structure'] if r.get('type')=='wall'}
    segments=sorted(wall_segments(doc['structure']),key=lambda w:(occupied[str(w[2])],seed(scene,index,w[2])))
    openings=opening_boxes(doc)
    next_id=max([int(r.get('render_instance_id') or 0) for r in doc['instances'].values()]+[0])+1
    for uid in candidates:
        a=ASSETS[uid]; native=a['native_size']; h={'wall_clock':.35,'wall_mirror':.65}.get(a['fine_category'],.55)
        scale=m.bounded(a,min(h/native[2], .85/max(native[:2])))
        length_obj=max(native[:2])*scale; depth=min(native[:2])*scale; height=native[2]*scale
        if depth>.16 or length_obj>1.1 or height>.95:continue
        for p,q,wid in segments:
            length=math.dist(p,q)
            if length<length_obj+.25:continue
            tangent=math.atan2(q[1]-p[1],q[0]-p[0]); wall=walls[str(wid)]
            wall_top=wall['center'][2]+wall['extent'][2]/2
            for t in (.5,.28,.72,.15,.85):
                along=t*length
                if min(along,length-along)<length_obj/2+.10:continue
                point=[p[0]+t*(q[0]-p[0]),p[1]+t*(q[1]-p[1])]
                for sign in (1,-1):
                    normal=[-math.sin(tangent)*sign,math.cos(tangent)*sign]
                    depth_offset=wall['extent'][1]/2+depth/2+.008
                    xy=[point[k]+normal[k]*depth_offset for k in (0,1)]
                    if not any(point_in_polygon(xy,poly,0) for poly in rooms):continue
                    yaw=tangent-(0 if native[0]>=native[1] else math.pi/2)
                    front=a.get('front_yaw')
                    if front is None:front=-math.pi/2 if native[0]>=native[1] else 0
                    if math.cos(yaw+front)*normal[0]+math.sin(yaw+front)*normal[1]<0:yaw+=math.pi
                    for center_z in ((1.8,1.6) if a['fine_category']=='wall_clock' else (1.55,1.8,1.3)):
                        z=center_z-height/2
                        if z<.75 or z+height>wall_top-.12:continue
                        rel=[dict(type='mounted_on',structure_id=wid)]
                        probe=generated_record(uid,a,scale,xy+[z],yaw,rel,'wall_mounted',next_id)
                        set_labels(probe,a); bb=m.bounds(probe)
                        if not any(box_in_polygon(probe['resolved_obb'],poly) for poly in rooms):continue
                        if any(m.overlaps(probe,r,bb,rb) for r,rb in occupancy):continue
                        if any(m.overlaps(probe,{'resolved_obb':ob},bb,m.bounds({'resolved_obb':ob})) for ob in openings):continue
                        probe['wall_enrichment_v20']=dict(wall_id=wid,face_clearance_m=.008,
                            reason='fill_sparse_decorative_wall',wall_occupancy_before=occupied[str(wid)])
                        iid=f'v20:wall:{index}:{uid}'
                        doc['instances'][iid]=probe
                        return iid
    return None

def counts(doc):
    rows=m.fixed(doc)
    return dict(fine=dict(Counter(r['fine_class'] for r in rows.values())),
                uid=dict(Counter(r['asset']['asset_id'] for r in rows.values())))

def migrate(row):
    source=Path(row['output']); payload=source.read_bytes(); doc=json.loads(payload)
    original=m.fixed(doc); before=counts(doc); baseline=m.collisions(doc)
    rooms=room_polygons(doc['structure']); outside=m.outside_floor(doc,rooms)
    scene=row['scene_key']; changes=[]; affected=set()
    for iid in sorted(original):
        if original[iid]['fine_class'] not in BINS:continue
        old=replace_bin(doc,iid,scene,rooms); affected.add(iid)
        r=doc['instances'][iid]
        changes.append(dict(instance=iid,old_fine=old['fine_class'],new_fine=r['fine_class'],
            old_uid=old['asset']['asset_id'],new_uid=r['asset']['asset_id'],
            old_height=old['resolved_obb']['size'][2],new_height=r['resolved_obb']['size'][2]))
    for attempt in range(4):
        new=m.collisions(doc)-baseline
        bad=(m.outside_floor(doc,rooms)-outside)|{i for pair in new for i in pair if i in affected}
        if not bad:break
        for iid in sorted(bad):
            if m.relocate(doc,iid,baseline,scene,rooms,attempt):
                r=doc['instances'][iid]
                if r['fine_class'] in BINS:
                    a=ASSETS[r['asset']['asset_id']]
                    m.update(r,a,m.bounded(a,.35/a['native_size'][2]),reason='v20_relocation_keep_indoor_size')
    decor_before=sum(r['fine_class'] in DECOR and r.get('placement_role')=='wall_mounted' for r in m.fixed(doc).values())
    target=max(2,min(4,math.ceil(row['floor_area_m2']/35)))
    additions=[]
    for index in range(min(3,max(0,target-decor_before))):
        iid=add_wall(doc,scene,index,rooms)
        if iid is None:break
        additions.append(iid)
    rows=m.fixed(doc); new=m.collisions(doc)-baseline
    newoutside=m.outside_floor(doc,rooms)-outside
    errors=[]
    if new:errors.append(['new_overlaps',sorted(new)])
    if newoutside:errors.append(['new_boundary',sorted(newoutside)])
    for iid,r in rows.items():
        a=ASSETS[r['asset']['asset_id']]
        if r['fine_class'] in OUTDOOR:errors.append(['outdoor_bin',iid])
        if r['fine_class'] in BINS and not .30-1e-5<=r['resolved_obb']['size'][2]<=.40+1e-5:errors.append(['bin_size',iid])
        if iid in affected or iid in additions:
            if r['fine_class']!=a['fine_category'] or r.get('training_semantic')!=a['fine_category']:errors.append(['label',iid])
    assert len(rows)==len(original)+len(additions)
    doc['version']=20;doc['layout_policy']='indoor_semantic_bins_wall_enrichment_v20';doc['asset_catalog']=REF
    doc['semantic_layout_v20']=dict(source_layout=str(source),source_sha256=hashlib.sha256(payload).hexdigest(),
        changes=changes,added_wall_instances=additions,decor_before=decor_before,decor_target=target,
        decor_after=decor_before+len(additions),wall_target_met=decor_before+len(additions)>=target,
        baseline_overlap_pairs=len(baseline),new_overlap_pairs=sorted(new),
        baseline_floor_boundary_failures=len(outside),new_floor_boundary_failures=sorted(newoutside),errors=errors,
        previous_balance_metadata_is_historical=True)
    path=OUT/'layouts'/scene/'layout_3d_v20.json'
    if not errors:dump(path,doc)
    result=dict(row=dict(row,output=str(path),source_v19_output=str(source),version=20,
                        fixed_asset_instances=len(rows),wall_mounted_instances=sum(r.get('placement_role')=='wall_mounted' for r in rows.values()),
                        qa_pass=not errors),before=before,after=counts(doc),bin_changes=len(changes),
                added_walls=len(additions),decor_before=decor_before,decor_after=decor_before+len(additions),
                wall_target=target,errors=errors)
    return result

def batch(rows):
    result=[]
    for row in rows:
        try: result.append(migrate(row))
        except Exception as e:
            import traceback
            result.append(dict(scene=row['scene_key'],errors=[str(e)],traceback=traceback.format_exc()))
    return result

def run(sample=False, workers=32, retry=False):
    rows=[json.loads(l) for l in (m.OUT/'scene_manifest_v19.jsonl').open()]
    if sample:rows=[r for r in rows if r['scene_key'] in {'97722','12883','11646','11072'}]
    if retry:
        prior=json.loads((ROOT/'results_full.json').read_bytes())
        bad={r.get('scene',r.get('row',{}).get('scene_key')) for r in prior if r['errors']}
        rows=[r for r in rows if r['scene_key'] in bad]
    results=[];start=time.time();chunks=[rows[i:i+16] for i in range(0,len(rows),16)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
        for chunk in pool.map(batch,chunks):
            results.extend(chunk)
            progress=dict(processed=len(results),expected=len(rows),errors=sum(bool(r['errors']) for r in results),elapsed_s=round(time.time()-start))
            if len(results)%256==0 or len(results)==len(rows):dump(ROOT/'progress.json',progress); print(json.dumps(progress),flush=True)
    if retry:
        replace={r.get('scene',r.get('row',{}).get('scene_key')):r for r in results}
        results=[replace.get(r.get('scene',r.get('row',{}).get('scene_key')),r) for r in prior]
    dump(ROOT/('results_sample.json' if sample else 'results_full.json'),results)
    if not sample:
        OUT.mkdir(parents=True,exist_ok=True)
        with (OUT/'scene_manifest_v20.jsonl').open('w') as f:
            for r in results:
                if 'row' in r and not r['errors']:f.write(json.dumps(r['row'])+'\n')
    print('DONE',len(results),'failed',sum(bool(r['errors']) for r in results),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--sample',action='store_true');parser.add_argument('--retry',action='store_true');parser.add_argument('--workers',type=int,default=32)
    args=parser.parse_args()
    if args.prepare:prepare()
    else:run(args.sample,args.workers,args.retry)
