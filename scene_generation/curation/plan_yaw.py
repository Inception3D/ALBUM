import argparse
import glob
import json
from pathlib import Path

W = Path('/home/huachen/projects/Instant3D-codebook/ASE_front_fix_20261027')
BANK = Path('/home/huachen/projects/Instant3D-codebook/ASE_V26_DepthEXR_Random20K_20260908')
UNIFORM_FRAC = 1 / 180


def fold(deg):
    return (deg + 45.0) % 90.0 - 45.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=W / 'snap')
    ap.add_argument('--min-deg', type=float, default=2.0)
    args = ap.parse_args()
    names = {a['code_id']: a for a in json.loads((BANK / 'assets.json').read_text())}
    rows = {}
    for path in glob.glob(str(W / 'survey/geometry/*.jsonl')):
        for line in open(path):
            r = json.loads(line)
            rows[r['code']] = r
    candidates = []
    for code, r in sorted(rows.items()):
        if 'error' in r:
            continue
        r.setdefault('normal_peak_frac', 0.0)
        r.setdefault('normal_peak_deg', 0.0)
        peak_strong = r['normal_peak_frac'] >= 5 * UNIFORM_FRAC and r['normal_conc'] >= 0.2
        rect_strong = r['rect_ratio'] <= 0.95
        if not (peak_strong or rect_strong):
            continue
        angle = r['normal_peak_deg'] if peak_strong else r['rect_deg']
        if abs(angle) < args.min_deg:
            continue
        agree = abs(fold(r['normal_peak_deg'] - r['rect_deg'])) <= 4.0
        candidates.append(dict(code=code, category=names[code]['training_semantic'],
                               source=names[code]['asset_uid'].split('/')[0], angle=round(angle, 2),
                               peak=round(r['normal_peak_deg'], 2), rect=round(r['rect_deg'], 2),
                               rect_ratio=round(r['rect_ratio'], 3), peak_frac=round(r['normal_peak_frac'], 3),
                               conc=round(r['normal_conc'], 2), agree=agree))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'candidates.json').write_text(json.dumps(candidates, indent=1))
    (args.out / 'yaw_table.json').write_text(json.dumps({c['code']: -c['angle'] for c in candidates}, indent=1))
    items = [dict(code=c['code'], dirs=[str(W / 'survey/views'), str(args.out / 'views')],
                  text=f"{c['category']} ({c['source']})  corr {-c['angle']:+.1f}  peak {c['peak']:+.1f}/{c['peak_frac']:.3f}"
                       f"  rect {c['rect']:+.1f}/{c['rect_ratio']:.3f}{'' if c['agree'] else '  DISAGREE'}")
             for c in candidates]
    (args.out / 'review_items.json').write_text(json.dumps(items, indent=1))
    n_agree = sum(c['agree'] for c in candidates)
    print(f'{len(rows)} assets, {len(candidates)} candidates ({n_agree} agree, {len(candidates) - n_agree} disagree)')


if __name__ == '__main__':
    main()
