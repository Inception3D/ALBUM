from __future__ import annotations

import argparse
import contextlib
from concurrent.futures import ThreadPoolExecutor
import glob
import os
import os.path as osp
import sys
import time

import cv2
import numpy as np


@contextlib.contextmanager
def _silence_stderr_fd():
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        saved = os.dup(2)
    except OSError:
        yield
        return
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        try:
            os.dup2(saved, 2)
        finally:
            os.close(devnull)
            os.close(saved)


def _scene_dirs(root: str) -> list[tuple[str, str, str]]:
    def is_scene_dir(path: str) -> bool:
        return osp.isdir(osp.join(path, 'clean_canonical_instances')) or osp.isfile(osp.join(path, 'id_to_obj.json'))

    out = []
    for lvl1 in sorted(glob.glob(osp.join(root, '*'))):
        if not osp.isdir(lvl1):
            continue
        if is_scene_dir(lvl1):
            scene_rel = osp.relpath(lvl1, root)
            out.append(('__'.join(scene_rel.split(os.sep)), scene_rel, lvl1))
            continue
        for lvl2 in sorted(glob.glob(osp.join(lvl1, '*'))):
            if osp.isdir(lvl2) and is_scene_dir(lvl2):
                scene_rel = osp.relpath(lvl2, root)
                out.append(('__'.join(scene_rel.split(os.sep)), scene_rel, lvl2))
    return out


def _extract_frame_number(path: str) -> int:
    stem = osp.splitext(osp.basename(path))[0]
    if stem.endswith('ID'):
        stem = stem[:-2]
    try:
        return int(stem.split('_')[1])
    except (IndexError, ValueError):
        return 0


def _visible_ids(mask: np.ndarray, edge_margin: int, min_pixels: int, edge_override_pixels: int = 0) -> list[int]:
    if mask.ndim == 3:
        mask = mask[..., 0]
    ids, counts = np.unique(mask, return_counts=True)
    if edge_margin > 0:
        h_margin = min(edge_margin, mask.shape[0])
        w_margin = min(edge_margin, mask.shape[1])
        edge_parts = [
            mask[:h_margin, :].reshape(-1),
            mask[-h_margin:, :].reshape(-1),
            mask[:, :w_margin].reshape(-1),
            mask[:, -w_margin:].reshape(-1),
        ]
        edge_ids = set(int(iid) for iid in np.unique(np.concatenate(edge_parts)).tolist())
    else:
        edge_ids = set()
    out = []
    for iid_raw, count in zip(ids.tolist(), counts.tolist()):
        iid = int(iid_raw)
        if iid == 0 or int(count) < min_pixels:
            continue
        if iid in edge_ids and not (0 < edge_override_pixels <= int(count)):
            continue
        out.append(iid)
    return sorted(out)


def _read_scene(args: tuple[str, str, str, int, int, int, int | None]):
    scene_id, scene_rel, scene_dir, edge_margin, min_pixels, edge_override_pixels, expected_frames = args
    mask_files = sorted(glob.glob(osp.join(scene_dir, 'r_*ID.png')), key=_extract_frame_number)
    mask_files = [f for f in mask_files if '_vis' not in osp.basename(f)]
    frame_ids, visible_per_frame = [], []
    failures = 0
    for mask_path in mask_files:
        frame_id = _extract_frame_number(mask_path)
        try:
            with _silence_stderr_fd():
                mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
            if mask is None:
                failures += 1
                continue
            if mask.dtype != np.uint16:
                mask = mask.astype(np.uint16)
            visible = _visible_ids(mask, edge_margin, min_pixels, edge_override_pixels)
        except Exception:
            failures += 1
            continue
        frame_ids.append(frame_id)
        visible_per_frame.append(visible)
    if expected_frames is not None and len(frame_ids) != expected_frames:
        return scene_id, scene_rel, [], [], failures + 1
    return scene_id, scene_rel, frame_ids, visible_per_frame, failures


def build_subset(
    root: str, out_dir: str, workers: int, overwrite: bool,
    edge_margin: int, min_pixels: int, edge_override_pixels: int,
    expected_frames: int | None,
) -> None:
    subset = osp.basename(root.rstrip('/'))
    out_path = osp.join(out_dir, f'{subset}.npz')
    if osp.exists(out_path) and not overwrite:
        print(f'[{subset}] {out_path} exists; pass --overwrite to rebuild', flush=True)
        return
    t0 = time.time()
    scenes = _scene_dirs(root)
    scene_keys, scene_rels, starts, counts = [], [], [], []
    frame_ids_all, visible_starts, visible_counts, visible_ids_all = [], [], [], []
    failures = 0
    jobs = [
        (scene_id, scene_rel, scene_dir, edge_margin, min_pixels, edge_override_pixels, expected_frames)
        for scene_id, scene_rel, scene_dir in scenes
    ]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for result in ex.map(_read_scene, jobs, chunksize=8):
            scene_id, scene_rel, frame_ids, visible_per_frame, n_fail = result
            failures += n_fail
            if frame_ids:
                scene_keys.append(scene_id)
                scene_rels.append(scene_rel)
                starts.append(len(frame_ids_all))
                counts.append(len(frame_ids))
                for frame_id, visible in zip(frame_ids, visible_per_frame):
                    frame_ids_all.append(int(frame_id))
                    visible_starts.append(len(visible_ids_all))
                    visible_counts.append(len(visible))
                    visible_ids_all.extend(int(iid) for iid in visible)
    os.makedirs(out_dir, exist_ok=True)
    tmp = out_path + '.tmp.npz'
    np.savez_compressed(
        tmp,
        version=np.asarray(1, dtype=np.int32),
        edge_margin=np.asarray(edge_margin, dtype=np.int32),
        min_pixels=np.asarray(min_pixels, dtype=np.int32),
        edge_override_pixels=np.asarray(edge_override_pixels, dtype=np.int32),
        scene_keys=np.asarray(scene_keys, dtype='U'),
        scene_rels=np.asarray(scene_rels, dtype='U'),
        starts=np.asarray(starts, dtype=np.int64),
        counts=np.asarray(counts, dtype=np.int64),
        frame_ids=np.asarray(frame_ids_all, dtype=np.int64),
        visible_starts=np.asarray(visible_starts, dtype=np.int64),
        visible_counts=np.asarray(visible_counts, dtype=np.int64),
        visible_ids=np.asarray(visible_ids_all, dtype=np.int32),
    )
    os.replace(tmp, out_path)
    print(f'[{subset}] wrote {out_path}: {len(scene_keys)} scenes, {len(frame_ids_all)} frames, {len(visible_ids_all)} visible refs, {failures} failures, {time.time() - t0:.0f}s', flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--roots', nargs='+', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--edge-margin', type=int, default=4)
    ap.add_argument('--min-pixels', type=int, default=200)
    ap.add_argument('--edge-override-pixels', type=int, default=1000)
    ap.add_argument('--expected-frames', type=int, default=None)
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()
    for root in args.roots:
        build_subset(
            root=root, out_dir=args.out_dir, workers=args.workers,
            overwrite=args.overwrite, edge_margin=args.edge_margin,
            min_pixels=args.min_pixels, edge_override_pixels=args.edge_override_pixels,
            expected_frames=args.expected_frames,
        )


if __name__ == '__main__':
    sys.exit(main())
