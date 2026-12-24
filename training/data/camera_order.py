from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import sys
import zipfile

import numpy as np


CACHE_VERSION = 1
ORDER_RUNTIME = f"{sys.implementation.name}-{sys.version_info.major}.{sys.version_info.minor}-{sys.hash_info.width}"


def greedy_camera_order(frame_ids, w2c) -> list[int]:
    keys = sorted(int(k) for k in frame_ids)
    if len(keys) <= 2:
        return keys
    matrices = dict(zip((int(k) for k in frame_ids), w2c))
    centers = []
    for key in keys:
        matrix = matrices[key]
        if matrix is None:
            return keys
        matrix = np.asarray(matrix, dtype=np.float64)
        centers.append(-matrix[:3, :3].T @ matrix[:3, 3])
    centers = np.asarray(centers)
    positions = {key: i for i, key in enumerate(keys)}
    remaining = set(keys[1:])
    active = np.ones(len(keys), dtype=bool)
    active[0] = False
    order = [keys[0]]
    current = 0
    finite = np.isfinite(centers).all() and np.max(np.abs(centers)) < 1e150
    while remaining:
        if finite:
            distances = np.sum((centers - centers[current]) ** 2, axis=1)
            distances[~active] = np.inf
            best = int(np.argmin(distances))
            tied = np.flatnonzero(distances == distances[best])
            if len(tied) == 1:
                nxt = keys[best]
            else:
                nxt = min(remaining, key=lambda k: float(distances[positions[k]]))
        else:
            nxt = min(remaining, key=lambda k: float(np.sum(
                (centers[positions[k]] - centers[current]) ** 2
            )))
        order.append(nxt)
        remaining.discard(nxt)
        current = positions[nxt]
        active[current] = False
    return order


def camera_order_cache_path(metadata_path) -> Path:
    path = Path(metadata_path)
    return path.with_name(f"{path.stem}.camera_order.npz")


def camera_metadata_signature(metadata_path) -> str:
    members = ("scene_keys", "starts", "counts", "frame_ids", "w2c")
    with zipfile.ZipFile(metadata_path) as archive:
        values = [(name, archive.getinfo(f"{name}.npy").CRC,
                   archive.getinfo(f"{name}.npy").file_size) for name in members]
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


def load_camera_order_cache(metadata_path, frame_count: int):
    path = camera_order_cache_path(metadata_path)
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"].item()) != CACHE_VERSION:
                raise ValueError("unsupported camera-order cache version")
            if str(data["runtime"].item()) != ORDER_RUNTIME:
                raise ValueError("camera-order tie-breaking runtime changed")
            if str(data["source_signature"].item()) != camera_metadata_signature(metadata_path):
                raise ValueError("camera metadata changed; rebuild camera-order cache")
            order = data["ordered_frame_ids"]
        if order.shape != (frame_count,) or order.dtype.kind not in "iu":
            raise ValueError("invalid camera-order frame table")
        order.flags.writeable = False
        return order
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as error:
        logging.warning("Ignoring camera-order cache %s: %s", path, error)
        return None
