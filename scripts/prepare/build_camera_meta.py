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
    try:
        return int(stem.split('_')[1])
    except (IndexError, ValueError):
        return 0


def _read_image_hw(rgb_path: str) -> tuple[int, int] | None:
    with _silence_stderr_fd():
        img = cv2.imread(rgb_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    return int(img.shape[0]), int(img.shape[1])


def _read_scene(args: tuple[str, str, str, int | None]):
    scene_id, scene_rel, scene_dir, expected_frames = args
    rgb_files = sorted(glob.glob(osp.join(scene_dir, 'r_*.png')), key=_extract_frame_number)
    rgb_files = [f for f in rgb_files if 'ID' not in osp.basename(f) and '_vis' not in osp.basename(f)]
    if not rgb_files:
        return scene_id, scene_rel, [], [], [], [], 1
    hw = _read_image_hw(rgb_files[0])
    if hw is None:
        return scene_id, scene_rel, [], [], [], [], 1
    height, width = hw
    frame_ids, w2c_list, intr_list, hw_list = [], [], [], []
    failures = 0
    for rgb_path in rgb_files:
        frame_id = _extract_frame_number(rgb_path)
        camera_npz_path = f'{osp.splitext(rgb_path)[0]}.npz'
        try:
            with np.load(camera_npz_path) as z:
                c2w = np.asarray(z['transform_matrix'], dtype=np.float32)
                camera_angle_x = float(z['camera_angle_x'])
            if c2w.shape != (4, 4):
                failures += 1
                continue
            w2c = np.linalg.inv(c2w.astype(np.float64)).astype(np.float32)
            fx = width / (2.0 * np.tan(camera_angle_x / 2.0))
            fy = fx
            cx, cy = width / 2.0, height / 2.0
        except Exception:
            failures += 1
            continue
        frame_ids.append(frame_id)
        w2c_list.append(w2c)
        intr_list.append([fx, fy, cx, cy])
        hw_list.append([height, width])
    if expected_frames is not None and len(frame_ids) != expected_frames:
        return scene_id, scene_rel, [], [], [], [], failures + 1
    return scene_id, scene_rel, frame_ids, w2c_list, intr_list, hw_list, failures


def build_subset(root: str, out_dir: str, workers: int, overwrite: bool, expected_frames: int | None) -> None:
    subset = osp.basename(root.rstrip('/'))
    out_path = osp.join(out_dir, f'{subset}.npz')
    if osp.exists(out_path) and not overwrite:
        print(f'[{subset}] {out_path} exists; pass --overwrite to rebuild', flush=True)
        return
    t0 = time.time()
    scenes = _scene_dirs(root)
    scene_keys, scene_rels, starts, counts = [], [], [], []
    all_frame_ids, all_w2c, all_intrinsics, all_hw = [], [], [], []
    failures = 0
    jobs = [(*scene, expected_frames) for scene in scenes]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for result in ex.map(_read_scene, jobs, chunksize=16):
            scene_id, scene_rel, frame_ids, w2c_list, intr_list, hw_list, n_fail = result
            failures += n_fail
            if frame_ids:
                scene_keys.append(scene_id)
                scene_rels.append(scene_rel)
                starts.append(len(all_frame_ids))
                counts.append(len(frame_ids))
                all_frame_ids.extend(frame_ids)
                all_w2c.extend(w2c_list)
                all_intrinsics.extend(intr_list)
                all_hw.extend(hw_list)
    os.makedirs(out_dir, exist_ok=True)
    tmp = out_path + '.tmp.npz'
    np.savez_compressed(
        tmp,
        scene_keys=np.asarray(scene_keys, dtype='U'),
        scene_rels=np.asarray(scene_rels, dtype='U'),
        starts=np.asarray(starts, dtype=np.int64),
        counts=np.asarray(counts, dtype=np.int64),
        frame_ids=np.asarray(all_frame_ids, dtype=np.int64),
        w2c=np.stack(all_w2c).astype(np.float32) if all_w2c else np.zeros((0, 4, 4), dtype=np.float32),
        intrinsics=np.asarray(all_intrinsics, dtype=np.float32).reshape(-1, 4),
        image_hw=np.asarray(all_hw, dtype=np.int32).reshape(-1, 2),
    )
    os.replace(tmp, out_path)
    print(f'[{subset}] wrote {out_path}: {len(scene_keys)} scenes, {len(all_frame_ids)} frames, {failures} failures, {time.time() - t0:.0f}s', flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--roots', nargs='+', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--expected-frames', type=int, default=None)
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()
    for root in args.roots:
        build_subset(root, args.out_dir, args.workers, args.overwrite, args.expected_frames)


if __name__ == '__main__':
    sys.exit(main())
