from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import glob
import os
import os.path as osp
import sys
import time

import numpy as np


def _scene_dirs(root: str) -> list[tuple[str, str]]:
    out = []
    for lvl1 in sorted(glob.glob(osp.join(root, '*'))):
        if not osp.isdir(lvl1):
            continue
        if osp.isdir(osp.join(lvl1, 'clean_canonical_instances')):
            out.append((osp.basename(lvl1), lvl1))
            continue
        for lvl2 in sorted(glob.glob(osp.join(lvl1, '*'))):
            if osp.isdir(osp.join(lvl2, 'clean_canonical_instances')):
                out.append((f'{osp.basename(lvl1)}__{osp.basename(lvl2)}', lvl2))
    return out


def _read_one(args: tuple[str, str]) -> tuple[str, np.ndarray | None]:
    key, npz_path = args
    try:
        with np.load(npz_path) as z:
            mat = np.asarray(z['transform_matrix'], dtype=np.float32)
        if mat.shape != (4, 4):
            return key, None
        return key, mat
    except Exception:
        return key, None


def build_subset(root: str, out_dir: str, workers: int, overwrite: bool) -> None:
    subset = osp.basename(root.rstrip('/'))
    out_path = osp.join(out_dir, f'{subset}.npz')
    if osp.exists(out_path) and not overwrite:
        print(f'[{subset}] {out_path} exists; pass --overwrite to rebuild', flush=True)
        return
    t0 = time.time()
    scenes = _scene_dirs(root)
    jobs = []
    for scene_id, scene_dir in scenes:
        for npz_path in glob.glob(osp.join(scene_dir, 'clean_canonical_instances', '*.npz')):
            name = osp.splitext(osp.basename(npz_path))[0]
            jobs.append((f'{scene_id}/{name}', npz_path))
    keys, mats, failures = [], [], 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for key, mat in ex.map(_read_one, jobs, chunksize=64):
            if mat is None:
                failures += 1
                continue
            keys.append(key)
            mats.append(mat)
    os.makedirs(out_dir, exist_ok=True)
    tmp = out_path + '.tmp.npz'
    np.savez_compressed(
        tmp,
        keys=np.asarray(keys, dtype='U'),
        mats=np.stack(mats).astype(np.float32) if mats else np.zeros((0, 4, 4), np.float32),
    )
    os.replace(tmp, out_path)
    print(f'[{subset}] wrote {out_path}: {len(keys)} entries, {failures} failures, {time.time() - t0:.0f}s', flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--roots', nargs='+', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()
    for root in args.roots:
        build_subset(root, args.out_dir, args.workers, args.overwrite)


if __name__ == '__main__':
    sys.exit(main())
