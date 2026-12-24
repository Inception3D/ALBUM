from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
NAS = Path('/home/share/public_nas/Dataset/3D_scene/ASE_Layouts_V21_Rebuild_20260906')
sys.path.insert(0, str(HERE))
import orjson
import ase_balance_layouts_v4 as b
import build_adaptive_fine110_full_v18 as a
import semantic_layout_v20 as v
from common import atomic_json

CATALOG = HERE/'inputs/asset_catalog_indoor_semantics_v20_release.json'
ASSETS = {}
CATDOC = {}
CATREF = {}


def initialize():
    global ASSETS, CATDOC, CATREF
    payload = CATALOG.read_bytes()
    CATDOC = orjson.loads(payload)
    ASSETS = {uid: asset for uid, asset in CATDOC['assets'].items() if b.asset_selection_usable(asset)}
    assert len(ASSETS) == 5371
    assert len({asset['fine_category'] for asset in ASSETS.values()}) == 108
    assert not any(asset['asset_source'] == 'lightwheel' for asset in ASSETS.values())
    v.CATALOG = CATALOG
    v.m.CATALOG = CATALOG
    v.initialize()
    CATREF = {'path': str(NAS/'_inputs'/CATALOG.name), 'sha256': hashlib.sha256(payload).hexdigest()}


def exact_publish(payload, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.read_bytes() != payload:
            raise RuntimeError('refusing to replace a different published file: '+str(destination))
        return
    fd, temporary = tempfile.mkstemp(prefix='.v21_publish_', dir=destination.parent)
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(payload)
            handle.flush()
        try:
            os.link(temporary, destination)
        except FileExistsError:
            if destination.read_bytes() != payload:
                raise RuntimeError('concurrent publication mismatch: '+str(destination))
    finally:
        os.unlink(temporary)


def backup_source(row):
    payload = Path(row['source_v2']).read_bytes()
    raw = Path(row['source_raw']).read_bytes()
    for filename, data in (('layout_3d_v2.json', payload), ('layout_3d.json', raw)):
        exact_publish(data, NAS/'_inputs/raw'/row['base_scene']/filename)
    return orjson.loads(payload), {'raw_sha256': hashlib.sha256(raw).hexdigest(),
                                 'v2_sha256': hashlib.sha256(payload).hexdigest()}


def wall_attachment_ok(doc, record):
    if record['placement_role'] != 'wall_mounted':
        return True
    relations = [r for r in record.get('relations', []) if r.get('type') == 'mounted_on']
    walls = {str(w['id']): w for w in doc['structure'] if w.get('type') == 'wall'}
    if not relations or str(relations[0].get('structure_id')) not in walls:
        return False
    wall = walls[str(relations[0]['structure_id'])]
    box = record['resolved_obb']
    center = box['center']; yaw = wall['yaw']
    dx = center[0]-wall['center'][0]; dy = center[1]-wall['center'][1]
    normal_span = (box['size'][0]*abs(math.sin(box['yaw']-yaw))+
                   box['size'][1]*abs(math.cos(box['yaw']-yaw)))/2
    gap = abs(-math.sin(yaw)*dx+math.cos(yaw)*dy)-wall['extent'][1]/2-normal_span
    along = abs(math.cos(yaw)*dx+math.sin(yaw)*dy)
    return -0.003 <= gap <= 0.04 and along <= wall['extent'][0]/2+0.02


def geometry_issues(doc):
    records = v.m.fixed(doc)
    rooms = b.room_polygons(doc['structure'])
    issues = []
    for pair in sorted(v.m.collisions(doc)):
        victim = min(pair, key=lambda iid: (
            0 if records[iid]['placement_role'] in ('supported_small','soft_surface','wall_mounted') else 1,
            math.prod(records[iid]['resolved_obb']['size']), iid))
        issues.append((victim, 'overlap'))
    issues.extend((iid, 'outside_floor') for iid in sorted(v.m.outside_floor(doc, rooms)))
    seen = set()
    for iid, record in sorted(records.items()):
        uid = record['asset']['asset_id']
        if uid in seen:
            issues.append((iid, 'duplicate_uid'))
        seen.add(uid)
        parent = v.m.parent(record)
        if not parent and record['placement_role'] in ('supported_small','soft_surface','attached_plumbing','desk_edge_attached'):
            issues.append((iid, 'missing_support'))
        if parent and (parent not in records or not v.m.support_fits(record, records[parent])):
            issues.append((iid, 'support'))
        if record['placement_role'] in ('floor_freestanding','floor_against_wall','floor_covering') and abs(record['render_pose']['bottom_center'][2]) > .01:
            issues.append((iid, 'floor_contact'))
        if not wall_attachment_ok(doc, record):
            issues.append((iid, 'wall_attachment'))
    return issues


def normalize_geometry(doc):
    records = v.m.fixed(doc)
    old = copy.deepcopy(records)
    for iid, record in records.items():
        asset = ASSETS[record['asset']['asset_id']]
        scale = record['render_pose']['scale_xyz'][0]
        if record['fine_class'] in v.BINS:
            scale = .35/asset['native_size'][2]
        bottom = list(record['render_pose']['bottom_center'])
        if record['placement_role'] in ('floor_freestanding','floor_against_wall','floor_covering'):
            bottom[2] = 0.0
        v.m.update(record, asset, scale, bottom=bottom, reason='v21_physical_size_normalization')
    for iid, record in records.items():
        parent = v.m.parent(record)
        if parent in records:
            v.m.support_update(record, old[iid], records[parent], old[parent])


def repair_geometry(doc):
    repairs = Counter()
    rooms = b.room_polygons(doc['structure'])
    attempted = Counter()
    for _ in range(192):
        issues = geometry_issues(doc)
        if not issues:
            return dict(repairs)
        iid, reason = issues[0]
        attempts = attempted[(iid, reason)]
        attempted[(iid, reason)] += 1
        succeeded = False
        if attempts < 4 and reason != 'duplicate_uid':
            succeeded = v.m.relocate(doc, iid, set(), doc['scene'], rooms, attempts)
        if succeeded:
            repairs['relocated_'+reason] += 1
            continue
        if attempts < 3 and reason != 'duplicate_uid':
            continue
        group = v.m.descendants(doc, iid)
        for child in sorted(group):
            a.clear_render_binding(doc['instances'][child], 'v21_unplaceable_'+reason)
        repairs['unbound_'+reason] += len(group)
    raise RuntimeError('geometry repair iteration budget exhausted')


def audit_document(doc):
    errors = []
    records = v.m.fixed(doc)
    if not records:
        errors.append('empty_scene')
    errors.extend([reason+':'+iid for iid, reason in geometry_issues(doc)])
    ids = sorted(r.get('render_instance_id') for r in records.values())
    if ids != list(range(1, len(records)+1)):
        errors.append('render_instance_ids')
    for iid, record in records.items():
        uid = record['asset']['asset_id']; asset = ASSETS[uid]
        fine = record['fine_class']; scale = record['render_pose']['scale_xyz']
        if fine != asset['fine_category'] or record.get('training_semantic') != fine:
            errors.append('semantic:'+iid)
        if record['class'] != asset['semantic_category'] or record['asset']['path'] != asset['canonical_path']:
            errors.append('asset_binding:'+iid)
        if fine in v.OUTDOOR or asset['asset_source'] == 'lightwheel':
            errors.append('excluded_asset:'+iid)
        if not all(math.isfinite(s) and s > 0 for s in scale) or max(scale)-min(scale) > 1e-7:
            errors.append('nonuniform_scale:'+iid)
        policy = asset['physical_size_policy']
        if not policy['scale_min']-2e-6 <= scale[0] <= policy['scale_max']+2e-6:
            errors.append('physical_scale:'+iid)
        expected = sorted([s*scale[0] for s in asset['native_size'][:2]], reverse=True)+[asset['native_size'][2]*scale[0]]
        if max(abs(x-y) for x,y in zip(expected,record['resolved_obb']['size'])) > 2e-5:
            errors.append('size_mismatch:'+iid)
        expected_yaw = record['render_pose']['yaw'] + (0 if asset['native_size'][0]>=asset['native_size'][1] else math.pi/2)
        yaw_delta = (record['resolved_obb']['yaw']-expected_yaw+math.pi/2)%math.pi-math.pi/2
        if abs(yaw_delta)>2e-6:
            errors.append('canonical_yaw:'+iid)
        if abs(record['asset']['uniform_scale']-scale[0]) > 1e-6:
            errors.append('scale_binding:'+iid)
        if fine in v.BINS and not .30-1e-5 <= expected[2] <= .40+1e-5:
            errors.append('bin_height:'+iid)
        bottom=record['render_pose']['bottom_center'];center=record['resolved_obb']['center']
        if max(abs(bottom[k]-center[k]) for k in (0,1)) > 2e-5 or abs(bottom[2]+expected[2]/2-center[2]) > 2e-5:
            errors.append('pivot:'+iid)
        bounds=v.m.bounds(record)
        if max(abs(bounds[k]-record['resolved_aabb_min'][k]) for k in range(3)) > 2e-5:
            errors.append('aabb_min:'+iid)
        if max(abs(bounds[k+3]-record['resolved_aabb_max'][k]) for k in range(3)) > 2e-5:
            errors.append('aabb_max:'+iid)
        if record['placement_role']=='wall_mounted':
            for opening in v.opening_boxes(doc):
                if v.m.overlaps(record,{'resolved_obb':opening},bounds,v.m.bounds({'resolved_obb':opening})):
                    errors.append('wall_opening_occlusion:'+iid)
                    break
    return errors


def build_scene(row, planner, selector, signature, output_root):
    original, source_hashes = backup_source(row)
    assert original['version'] == 2 and str(original['scene']) == row['base_scene']
    original['scene'] = row['scene_key']
    original['split'] = row['split']
    original['base_scene'] = row['base_scene']
    seeded, _, _ = b.assign_recovered_scene(original, selector, row['split'], Counter())
    target, wall_target, metrics = a.adaptive_target(original, json.loads((HERE/'policy.json').read_text())['adaptive_density'])
    planner_row = dict(row, output=row['source_v2'], adaptive_target=target, wall_target=wall_target,
                       adaptive_metrics=metrics, _prepared_doc=seeded, _return_doc=True)
    local_output = output_root/'layouts'/row['scene_key']/'layout_3d_v21.json'
    meta, detail = planner.process_scene(planner_row, local_output, signature)
    doc = detail.pop('doc')
    before_fine = Counter(r['fine_class'] for r in v.m.fixed(doc).values())
    before_uid = Counter(r['asset']['asset_id'] for r in v.m.fixed(doc).values())
    normalize_geometry(doc)
    repairs = Counter(repair_geometry(doc))
    rooms = b.room_polygons(doc['structure'])
    decor_target = max(2,min(4,math.ceil(metrics['floor_area_m2']/35)))
    added = []
    for index in range(8):
        decor = sum(r['fine_class'] in v.DECOR and r['placement_role']=='wall_mounted' for r in v.m.fixed(doc).values())
        if decor >= decor_target:
            break
        iid = v.add_wall(doc, row['scene_key'], index, rooms)
        if iid is None:
            break
        added.append(iid)
    repairs.update(repair_geometry(doc))
    final = v.m.fixed(doc)
    for render_id, (iid, record) in enumerate(sorted(final.items()), 1):
        record['render_instance_id'] = render_id
        record['training_semantic'] = record['fine_class']
    doc['version'] = 21
    doc['layout_policy'] = 'original_ase_rebuild_calibrated_indoor_walls_v21'
    doc['asset_catalog'] = CATREF
    doc['split'] = row['split']
    decor = sum(r['fine_class'] in v.DECOR and r['placement_role']=='wall_mounted' for r in final.values())
    doc['rebuild_v21'] = dict(source_scene=row['base_scene'], original_v2=row['source_v2'],
        original_raw=row['source_raw'], source_backup=str(NAS/'_inputs/raw'/row['base_scene']),
        **source_hashes, build_signature=signature, source_stage='original_obbs_no_generated_asset_bindings',
        wall_decor_target=decor_target, wall_decor_count=decor, added_wall_instances=added,
        repairs=dict(repairs), previous_variant_targets=row['previous_variant_targets'],
        previous_variant_targets_are_historical=True, copied_old_generated_layout=False)
    errors = audit_document(doc)
    if errors:
        raise RuntimeError('v21 validation: '+repr(errors[:20]))
    payload = orjson.dumps(doc, option=orjson.OPT_APPEND_NEWLINE)
    assert not audit_document(orjson.loads(payload))
    exact_publish(payload, local_output)
    nas_output = NAS/'layouts'/row['scene_key']/'layout_3d_v21.json'
    if output_root.name != 'pilot':
        exact_publish(payload, nas_output)
    after_fine = Counter(r['fine_class'] for r in final.values())
    after_uid = Counter(r['asset']['asset_id'] for r in final.values())
    if row['split'] == 'train':
        planner.fine_counts.subtract(before_fine); planner.fine_counts.update(after_fine)
        planner.uid_counts.subtract(before_uid); planner.uid_counts.update(after_uid)
    else:
        planner.val_fine_counts.subtract(before_fine); planner.val_fine_counts.update(after_fine)
    meta.update(output=str(local_output), nas_output=str(nas_output), version=21, qa_pass=True,
                fixed_asset_instances=len(final), wall_mounted_instances=sum(r['placement_role']=='wall_mounted' for r in final.values()),
                wall_decor_count=decor, wall_decor_target=decor_target, sha256=hashlib.sha256(payload).hexdigest(),
                raw_source_sha256=source_hashes['raw_sha256'], v2_source_sha256=source_hashes['v2_sha256'])
    return {'row':meta,'fine':dict(after_fine),'uid':dict(after_uid),'repairs':dict(repairs),'errors':[]}
