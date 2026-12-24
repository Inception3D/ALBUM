from __future__ import annotations
import concurrent.futures
import csv
import hashlib
import html
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

PIPELINE = Path(__file__).resolve().parent.parent / 'ase_helpers'
sys.path.insert(0, str(PIPELINE))
from ase_balance_layouts_v4 import asset_selection_usable

ROOT = Path(__file__).resolve().parent
CATALOG = PIPELINE/'asset_catalog_balanced_v4.json'
MANIFEST = Path('/home/share/public_nas/Dataset/3D_scene/Internscenes_dataset/ASE_InternScenes_UIDBalanced500_1500_Dense60_DirectPerspective150_v1/_layout_build_v18_adaptive_fine110/scene_manifest_adaptive_fine110_uidfloor110_v18.jsonl')

PROFILES = {}


def group(names, short, long, height):
    for name in names.split():
        assert name not in PROFILES, name
        PROFILES[name] = dict(short_xy=short, long_xy=long, height=height)


group('aerosol_can bottle spray_bottle soap_dispenser', [.025,.25], [.025,.35], [.08,.45])
group('armchair single_seat_sofa recliner_chair', [.35,1.15], [.40,1.60], [.40,1.55])
group('dining_chair', [.30,.85], [.32,1.0], [.55,1.35])
group('office_chair', [.40,.95], [.45,1.05], [.65,1.55])
group('bar_stool', [.25,.85], [.25,.90], [.40,1.40])
group('stool ottoman', [.25,1.50], [.25,1.80], [.20,.85])
group('bench storage_bench', [.25,.90], [.50,2.80], [.25,1.15])
group('bed', [.65,2.60], [1.4,3.2], [.25,2.60])
group('mattress', [.55,2.25], [1.2,2.40], [.04,.50])
group('blanket', [.15,2.8], [.25,3.2], [.005,.65])
group('pillow cushion', [.12,.90], [.20,1.90], [.02,.50])
group('armoire wardrobe', [.25,1.10], [.35,3.50], [.80,3.0])
group('bookcase shelf display_cabinet', [.15,.95], [.25,4.0], [.35,3.0])
group('cabinet', [.12,1.30], [.20,4.0], [.15,3.0])
group('chest_of_drawers dresser sideboard', [.20,.85], [.30,3.2], [.30,2.1])
group('nightstand', [.20,.85], [.25,1.15], [.25,.90])
group('tv_stand', [.20,.95], [.50,4.0], [.15,1.15])
group('coffee_table side_table', [.25,1.50], [.25,2.60], [.18,.90])
group('console_table', [.20,.80], [.50,2.80], [.50,1.15])
group('desk', [.35,1.80], [.60,3.20], [.50,2.30])
group('dining_table', [.45,1.80], [.70,4.0], [.55,1.15])
group('dishwasher washing_machine', [.35,.85], [.40,.95], [.45,1.15])
group('refrigerator', [.35,1.0], [.40,1.60], [.45,2.40])
group('oven', [.20,1.0], [.25,1.60], [.20,1.70])
group('microwave', [.20,.65], [.30,.90], [.15,.60])
group('toaster electric_kettle moka_pot', [.07,.35], [.10,.50], [.08,.45])
group('bucket', [.12,.55], [.15,.65], [.12,.70])
group('wheelie_bin', [.35,.85], [.40,1.05], [.65,1.25])
group('dumpster', [.40,1.90], [.65,3.0], [.45,1.80])
group('pedal_bin lidded_bin', [.10,.65], [.10,.75], [.15,.90])
group('electric_fan', [.10,.60], [.15,.85], [.15,1.85])
group('electric_clock tabletop_clock', [.015,.30], [.035,.55], [.02,.60])
group('floor_lamp', [.08,1.20], [.10,2.0], [.65,2.60])
group('table_lamp', [.035,.75], [.05,1.0], [.08,1.0])
group('wall_lamp', [.003,.90], [.015,1.30], [.03,1.50])
group('wall_clock wall_decor painting picture_frame wall_mirror', [.001,.40], [.08,3.5], [.08,3.5])
group('standing_mirror', [.05,1.10], [.20,1.90], [.70,2.60])
group('makeup_mirror', [.01,.45], [.08,.60], [.08,.75])
group('wall_cabinet', [.12,.90], [.20,2.30], [.15,2.10])
group('sink_cabinet', [.25,.95], [.30,2.30], [.35,1.35])
group('locker', [.20,.90], [.25,2.30], [.65,2.40])
group('storage_chest', [.20,.95], [.25,1.80], [.15,1.30])
group('safe', [.08,1.20], [.08,1.50], [.10,2.10])
group('storage_box tool_box jewelry_box', [.05,.70], [.08,1.0], [.03,.70])
group('tool_cabinet', [.08,1.10], [.20,2.50], [.10,2.30])
group('chaise_lounge', [.30,1.30], [1.0,2.80], [.15,1.10])
group('loveseat sofa sectional_sofa', [.45,3.50], [1.0,6.20], [.35,1.80])
group('hanging_chair', [.25,1.5], [.30,2.0], [.30,2.5])
group('swing', [.15,1.50], [.40,2.50], [.25,3.0])
group('game_table', [.50,2.30], [.80,4.0], [.55,1.15])
group('exercise_bike', [.30,.95], [.45,1.80], [.65,1.80])
group('treadmill exercise_equipment', [.20,1.80], [.20,3.0], [.20,2.40])
group('piano digital_piano', [.20,1.80], [.40,2.50], [.06,1.90])
group('drum', [.20,2.50], [.25,3.0], [.20,1.90])
group('guitar', [.05,.70], [.15,.95], [.40,1.60])
group('faucet', [.01,.50], [.04,.70], [.03,.70])
group('toilet', [.25,.80], [.35,1.20], [.25,1.30])
group('plant', [.10,2.30], [.15,2.70], [.20,3.0])
group('small_plant vase', [.04,.75], [.05,.90], [.05,1.0])
group('floor_mat rug', [.10,8.0], [.10,12.0], [.001,.20])
group('pet_bed', [.20,1.80], [.20,2.0], [.025,.70])
group('suitcase', [.08,.70], [.15,1.10], [.08,1.20])
group('door', [.015,.80], [.40,3.0], [1.20,3.20])
group('window', [.01,.70], [.20,4.0], [.20,3.20])
group('divider', [.01,1.0], [.35,4.0], [.70,3.20])
group('telescoping_ladder', [.03,.80], [.20,1.0], [.40,5.0])
group('audio_equipment speaker', [.025,.70], [.04,1.80], [.025,1.50])
group('record_player', [.15,.60], [.20,.80], [.035,.45])
group('headphones microphone', [.025,.40], [.05,.45], [.025,.60])
group('display', [.01,.65], [.18,1.70], [.10,1.20])
group('laptop', [.12,.50], [.18,.55], [.005,.45])
group('kitchen_pot', [.10,.50], [.12,.70], [.03,.40])
for names, lo, hi in [('cap_pen mechanical_pen',[.003,.003,.07],[.04,.05,.25]),
                      ('clasp_knife',[.002,.006,.045],[.035,.08,.35]),
                      ('remote',[.005,.015,.06],[.05,.10,.30]),
                      ('switch',[.002,.007,.007],[.12,.25,.30])]:
    for name in names.split():
        PROFILES[name] = dict(sorted_dims=list(zip(lo,hi)))


def dimensions(size, profile):
    if 'sorted_dims' in profile:
        return sorted(size), profile['sorted_dims'], ['short','middle','long']
    return [min(size[:2]),max(size[:2]),size[2]], [profile[k] for k in ['short_xy','long_xy','height']], ['short_xy','long_xy','height']


def inspect_size(fine, size):
    if len(size)!=3 or not all(math.isfinite(x) and x>0 for x in size):
        return dict(violations=['invalid_dimensions'], feasible_uniform_scale=None)
    vals, ranges, names = dimensions(size, PROFILES[fine])
    violations = [f'{name}:{v:.6g} not in [{lo},{hi}]' for v,(lo,hi),name in zip(vals,ranges,names) if not lo*(1-1e-5)<=v<=hi*(1+1e-5)]
    low = max(lo/v for v,(lo,hi) in zip(vals,ranges))
    high = min(hi/v for v,(lo,hi) in zip(vals,ranges))
    scale = min(max(1.0, low), high) if low<=high else None
    return dict(violations=violations, feasible_uniform_scale=scale, feasible_scale_interval=[low,high])


def main():
    payload = CATALOG.read_bytes()
    catalog = json.loads(payload)
    groups = defaultdict(list)
    rows = []
    for uid, asset in catalog['assets'].items():
        if asset.get('asset_source')=='lightwheel' or asset.get('status')!='accepted':
            continue
        fine = asset['fine_category'];assert fine in PROFILES, fine
        result = inspect_size(fine, asset['native_size'])
        quality = asset.get('quality', {})
        warnings = quality.get('warnings', [])
        if result['violations']:
            if result['feasible_uniform_scale'] is None:
                decision = 'review_shape_or_classification'
            elif 'selected_node_missing_or_fallback' in warnings or 'many_mesh_nodes' in warnings:
                decision = 'review_composite_before_scaling'
            elif fine in {'door','window','plant','blanket','mattress','pillow','cushion','wall_lamp','painting','picture_frame','wall_decor','floor_lamp','cabinet','desk','sofa','sectional_sofa','vase','table_lamp'}:
                decision = 'review_variant_or_composite'
            else:
                decision = 'uniform_scale_candidate_requires_reference_policy'
        else:
            decision = 'within_broad_review_profile'
        row = dict(asset_uid=uid, fine_category=fine, source=asset['asset_source'],
            training_usable=asset_selection_usable(asset), native_size=asset['native_size'],
            canonical_path=asset['canonical_path'], previews=asset.get('previews') or [],
            decision=decision, source_unit_factor=quality.get('source_unit_factor'),
            source_unit_rule=quality.get('unit_normalization_rule'), source_warnings=warnings, **result)
        rows.append(row);groups[fine].append(row)
    assert len(groups)==110
    outliers = [r for r in rows if r['violations']]
    stats = dict(accepted_non_simready_assets=len(rows), training_usable=sum(r['training_usable'] for r in rows),
        classes=len(groups), outliers=len(outliers), outliers_training_usable=sum(r['training_usable'] for r in outliers),
        decisions=dict(Counter(r['decision'] for r in rows)),
        outliers_by_fine=dict(sorted(Counter(r['fine_category'] for r in outliers).items())),
        catalog_sha256=hashlib.sha256(payload).hexdigest(),
        note='Broad indoor review profiles, not factual original dimensions. No model/catalog/layout changes performed.')
    (ROOT/'review_profiles.json').write_text(json.dumps(PROFILES,indent=2)+'\n')
    (ROOT/'asset_size_audit.json').write_text(json.dumps(dict(stats=stats,assets=rows),indent=2)+'\n')
    with (ROOT/'size_outliers.csv').open('w') as stream:
        writer = csv.DictWriter(stream,fieldnames=['asset_uid','fine_category','source','training_usable','native_size','decision','feasible_uniform_scale','violations','canonical_path'])
        writer.writeheader()
        for r in outliers:writer.writerow({k:r[k] for k in writer.fieldnames})
    cards = []
    for row in sorted(outliers,key=lambda r:(r['fine_category'],r['asset_uid'])):
        images = row['previews'][-1:]
        picture = ''.join('<img loading="lazy" src="'+html.escape(p,quote=True)+'">' for p in images)
        cards.append('<article>'+picture+'<h3>'+html.escape(row['fine_category'])+'</h3><p>'+html.escape(row['asset_uid'])+'</p><p>'+str(row['native_size'])+'</p><p>'+html.escape(row['decision'])+'</p></article>')
    (ROOT/'review_gallery.html').write_text('<!doctype html><meta charset="utf-8"><title>尺寸异常候选</title><style>body{background:#222;color:#eee;font:14px sans-serif}main{display:grid;grid-template-columns:repeat(5,1fr);gap:12px}article{padding:12px;background:#333;overflow-wrap:anywhere}img{width:100%}</style><h1>尺寸候选审查，尚未修改</h1><main>'+''.join(cards)+'</main>')
    print(json.dumps(stats,indent=2))


if __name__=='__main__':main()
