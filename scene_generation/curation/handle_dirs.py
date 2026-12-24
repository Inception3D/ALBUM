import json
from pathlib import Path

import numpy as np
import torch

BANK = Path('/home/huachen/projects/Instant3D-codebook/ASE_V26_DepthEXR_Random20K_20260908')
W = Path('/home/huachen/projects/Instant3D-codebook/ASE_front_fix_20261027')
CATEGORIES = ('cup', 'teapot', 'kitchen_pot')


def handle(points):
    z = points[:, 2].astype(np.float64)
    keep = z > z.min() + 0.25 * (z.max() - z.min())
    xy = points[keep, :2].astype(np.float64)
    d = xy - np.median(xy, 0)
    r = np.linalg.norm(d, axis=1)
    rmed = np.median(r)
    out = r > 1.25 * rmed
    if out.mean() < 0.015 or r.max() < 1.45 * rmed:
        return None, float(out.mean())
    u = d[out] / np.linalg.norm(d[out], axis=1, keepdims=True)
    if np.linalg.norm(u.mean(0)) < 0.85:
        return None, float(out.mean())
    v = d[out].mean(0)
    return float(np.degrees(np.arctan2(v[1], v[0]))), float(out.mean())


def main():
    names = {a['code_id']: a for a in json.loads((BANK / 'assets.json').read_text())}
    points = torch.load(BANK / 'artifacts/ase_meshpoints.pt', map_location='cpu', weights_only=False)['points'].numpy()
    rows = {}
    for code, a in names.items():
        if a['training_semantic'] in CATEGORIES:
            deg, frac = handle(points[code])
            side = None if deg is None else ['+X', '+Y', '-X', '-Y'][int(((deg + 45) % 360) // 90)]
            rows[str(code)] = [None if deg is None else round(deg, 1), round(frac, 3), side]
    (W / 'review/handle_dirs.json').write_text(json.dumps(rows, indent=0))
    print(len(rows), 'handled assets')


if __name__ == '__main__':
    main()
