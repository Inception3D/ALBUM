import argparse
import glob
import json
from pathlib import Path

import numpy as np

import front_policy
from front_fix import BANK, compute_fix

W = Path('/home/huachen/projects/Instant3D-codebook/ASE_front_fix_20261027')
DIRS = ['-Y', '+X', '+Y', '-X']
TURN = {'-Y': 0.0, '+X': -90.0, '+Y': 180.0, '-X': 90.0}
NO_GEOMETRIC_FRONT = set('plant small_plant table_lamp floor_lamp vase bowl plate bucket'.split())
LONG_AXIS_EXTRA = {'chaise_lounge'}
LONG_X_CONVENTION = {'storage', 'desk', 'screen', 'keyboard'}


def load_jsonl(pattern):
    rows = {}
    for path in glob.glob(str(pattern)):
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                rows.setdefault(r['code'], r)
    return rows


def side_of(vec):
    a = np.degrees(np.arctan2(vec[1], vec[0]))
    return ['+X', '+Y', '-X', '-Y'][int(((a + 45) % 360) // 90)]


def rotate_side(side, deg):
    v = {'-Y': (0, -1), '+X': (1, 0), '+Y': (0, 1), '-X': (-1, 0)}[side]
    a = np.radians(deg)
    return side_of((np.cos(a) * v[0] - np.sin(a) * v[1], np.sin(a) * v[0] + np.cos(a) * v[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--release', type=Path, default=W / 'release')
    args = ap.parse_args()
    assets = json.loads((BANK / 'assets.json').read_text())
    geometry = load_jsonl(W / 'survey/geometry/*.jsonl')
    judge = load_jsonl(W / 'survey/judge/*.jsonl')
    judge_snap = load_jsonl(W / 'snap/judge/*.jsonl')
    snaps = {int(k): v for k, v in json.loads((W / 'snap/accepted.json').read_text())['accepted'].items()}
    manual_path = W / 'review/verdicts.json'
    manual = {int(k): v for k, v in json.loads(manual_path.read_text()).items()} if manual_path.exists() else {}
    handles = {int(k): v for k, v in json.loads((W / 'review/handle_dirs.json').read_text()).items()}
    table, pending = {}, []
    for a in assets:
        code, cat = a['code_id'], a['training_semantic']
        grp = 'long_axis' if cat in LONG_AXIS_EXTRA else front_policy.group(cat)
        snap = float(snaps.get(code, 0.0))
        g = geometry[code]
        if snap:
            fix = compute_fix(code, snap)
            span = fix['bounds_new'][1] - fix['bounds_new'][0]
            upper = fix['rotation'][:2, :2] @ np.asarray(g['upper_xy'])
        else:
            bounds = np.asarray(g['bounds'])
            span, upper = bounds[1] - bounds[0], np.asarray(g['upper_xy'])
        j = (judge_snap if snap else judge).get(code)
        pc = np.array([j['p_compare'][d] for d in DIRS]) if j else None
        entry = dict(category=cat, group=grp, snap_deg=snap, quarter_deg=0.0, source='unchanged')
        p_best = float(pc.max()) if pc is not None else 0.0
        best = DIRS[int(pc.argmax())] if pc is not None else None
        if pc is not None:
            entry['vlm'] = dict(best=best, p=round(p_best, 3))
        back = side_of(upper) if np.linalg.norm(upper) > 0.08 else None
        if code in manual:
            verdict = manual[code]
            entry.update(quarter_deg=TURN[verdict] if verdict in TURN else float(verdict), source='manual')
        elif grp in ('symmetric_long', 'long_axis', 'long_tool') or (grp == 'no_front' and cat not in NO_GEOMETRIC_FRONT):
            ratio = 1.10 if grp in ('no_front', 'long_tool') else 1.05
            lying = grp != 'long_tool' or span[2] < max(span[0], span[1])
            if lying and span[1] > span[0] * ratio:
                side = '+X' if pc is None or pc[1] >= pc[3] else '-X'
                entry.update(quarter_deg=TURN[side], source='long_axis_rule')
        elif grp == 'no_front' or cat == 'book':
            pass
        elif grp == 'handled':
            h = handles.get(code)
            if h and h[2] is not None:
                q = next(q for q in (0.0, 90.0, 180.0, -90.0) if rotate_side(h[2], q) == '+X')
                entry.update(quarter_deg=q, source='handle_rule' if q else 'unchanged', handle_side=h[2])
        elif grp in ('seat', 'bed') and back is not None:
            front = {'+Y': '-Y', '-Y': '+Y', '+X': '-X', '-X': '+X'}[back]
            entry.update(quarter_deg=TURN[front], source='backrest_rule' if front != '-Y' else 'unchanged',
                         backrest_side=back)
        elif pc is None:
            pending.append(dict(code=code, category=cat, reason='no VLM judgement', snap=snap))
        elif best != '-Y' and p_best >= 0.5:
            pending.append(dict(code=code, category=cat, reason=f'vlm proposes {best}', snap=snap,
                                p=pc.round(3).tolist()))
        elif grp in LONG_X_CONVENTION and span[1] > span[0] * 1.15:
            pending.append(dict(code=code, category=cat, reason='long-Y object', snap=snap, p=pc.round(3).tolist()))
        entry['yaw_deg'] = round(snap + entry['quarter_deg'], 4)
        table[code] = entry
    for code, entry in table.items():
        entry.setdefault('yaw_deg', round(entry['snap_deg'] + entry['quarter_deg'], 4))
        entry['yaw_deg'] = (entry['yaw_deg'] + 180.0) % 360.0 - 180.0
    pending_codes = {p['code'] for p in pending}
    for code in pending_codes:
        if table[code]['source'] != 'manual':
            table[code].update(quarter_deg=0.0, yaw_deg=table[code]['snap_deg'], source='pending_review')
    changed = {c: e for c, e in table.items() if abs(e['yaw_deg']) > 1e-9}
    args.release.mkdir(parents=True, exist_ok=True)
    out = dict(schema='ase_front_table_v1', convention='Z up, semantic front faces -Y; yaw about +Z applied to the old canonical asset',
               counts=dict(assets=len(table), changed=len(changed), pending=len(pending_codes)),
               assets={str(c): e for c, e in sorted(table.items())})
    (args.release / 'front_table.json').write_text(json.dumps(out, indent=1))
    (W / 'review').mkdir(exist_ok=True)
    (W / 'review/pending.json').write_text(json.dumps(pending, indent=1))
    from collections import Counter
    print('changed', len(changed), Counter(e['source'] for e in changed.values()))
    print('pending', len(pending_codes), Counter(p['reason'].split(' ')[0] + ' ' + p['reason'].split(' ')[-1] for p in pending).most_common(12))


if __name__ == '__main__':
    main()
