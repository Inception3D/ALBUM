from __future__ import annotations

import logging
import os.path as osp
import cv2
import numpy as np
from data.camera_order import load_camera_order_cache
from data.datasets.internscenes_io import _silence_stderr_fd
from data.datasets.scene_archive import imread, path_exists


class SceneMetadataMixin:

    def _init_metadata_caches(self, common_conf):

        self._inst_meta_idx = None
        self._inst_meta_mats = None
        self._inst_meta_names_by_scene = None
        _meta_dir = getattr(common_conf, "instance_meta_cache_dir", None)
        if _meta_dir:
            _meta_path = osp.join(
                str(_meta_dir), f"{osp.basename(str(self.ROOT).rstrip('/'))}.npz"
            )
            if not osp.exists(_meta_path):
                raise FileNotFoundError(
                    f"instance meta cache missing: {_meta_path} — run "
                    "scripts/prepare/build_instance_meta.py first"
                )
            with np.load(_meta_path) as _z:
                _meta_keys = _z["keys"]
                self._inst_meta_mats = np.ascontiguousarray(_z["mats"], dtype=np.float32)
            self._inst_meta_idx = {str(k): i for i, k in enumerate(_meta_keys)}
            names_by_scene = {}
            for key in self._inst_meta_idx:
                try:
                    scene_id, inst_name = key.rsplit("/", 1)
                except ValueError:
                    continue
                names_by_scene.setdefault(scene_id, []).append(inst_name)
            self._inst_meta_names_by_scene = {
                scene_id: sorted(names) for scene_id, names in names_by_scene.items()
            }
            logging.info(
                f"Instance meta cache: {len(self._inst_meta_idx)} entries from {_meta_path}"
            )

        self._camera_meta_idx = None
        self._camera_meta_scene_rels = None
        self._camera_meta_starts = None
        self._camera_meta_counts = None
        self._camera_meta_frame_ids = None
        self._camera_meta_w2c = None
        self._camera_meta_intrinsics = None
        self._camera_meta_hw = None
        self._precomputed_camera_order = None
        _camera_meta_dir = getattr(common_conf, "camera_meta_cache_dir", None)
        if _camera_meta_dir:
            _camera_meta_path = osp.join(
                str(_camera_meta_dir), f"{osp.basename(str(self.ROOT).rstrip('/'))}.npz"
            )
            if not osp.exists(_camera_meta_path):
                raise FileNotFoundError(
                    f"camera meta cache missing: {_camera_meta_path} - run "
                    "scripts/prepare/build_camera_meta.py first"
                )
            with np.load(_camera_meta_path) as _z:
                _scene_keys = _z["scene_keys"]
                self._camera_meta_scene_rels = np.asarray(_z["scene_rels"])
                self._camera_meta_starts = np.asarray(_z["starts"], dtype=np.int64)
                self._camera_meta_counts = np.asarray(_z["counts"], dtype=np.int64)
                self._camera_meta_frame_ids = np.asarray(_z["frame_ids"], dtype=np.int64)
                self._camera_meta_w2c = np.ascontiguousarray(_z["w2c"], dtype=np.float32)
                self._camera_meta_intrinsics = np.ascontiguousarray(
                    _z["intrinsics"], dtype=np.float32
                )
                self._camera_meta_hw = np.asarray(_z["image_hw"], dtype=np.int32)
            self._camera_meta_idx = {str(k): i for i, k in enumerate(_scene_keys)}
            self._precomputed_camera_order = load_camera_order_cache(
                _camera_meta_path, len(self._camera_meta_frame_ids)
            )
            if self._precomputed_camera_order is not None:
                logging.info(
                    "Precomputed camera order: %d scenes, %.1f MiB from %s",
                    len(self._camera_meta_idx),
                    self._precomputed_camera_order.nbytes / 1024 ** 2,
                    _camera_meta_path,
                )
            logging.info(
                "Camera meta cache: %d scenes, %d frames from %s",
                len(self._camera_meta_idx),
                len(self._camera_meta_frame_ids),
                _camera_meta_path,
            )

        self._mask_vis_idx = None
        self._mask_vis_starts = None
        self._mask_vis_counts = None
        self._mask_vis_frame_ids = None
        self._mask_vis_visible_starts = None
        self._mask_vis_visible_counts = None
        self._mask_vis_visible_ids = None
        self._mask_vis_edge_margin = None
        self._mask_vis_min_pixels = None
        self._mask_vis_edge_override = None
        self._mask_vis_empty = np.zeros((0,), dtype=np.int32)
        _mask_vis_dir = getattr(common_conf, "mask_visibility_cache_dir", None)
        if _mask_vis_dir:
            _mask_vis_path = osp.join(
                str(_mask_vis_dir), f"{osp.basename(str(self.ROOT).rstrip('/'))}.npz"
            )
            if not osp.exists(_mask_vis_path):
                raise FileNotFoundError(
                    f"mask visibility cache missing: {_mask_vis_path} - run "
                    "scripts/prepare/build_mask_visibility.py first"
                )
            with np.load(_mask_vis_path) as _z:
                _scene_keys = _z["scene_keys"]
                self._mask_vis_starts = np.asarray(_z["starts"], dtype=np.int64)
                self._mask_vis_counts = np.asarray(_z["counts"], dtype=np.int64)
                self._mask_vis_frame_ids = np.asarray(_z["frame_ids"], dtype=np.int64)
                self._mask_vis_visible_starts = np.asarray(_z["visible_starts"], dtype=np.int64)
                self._mask_vis_visible_counts = np.asarray(_z["visible_counts"], dtype=np.int64)
                self._mask_vis_visible_ids = np.asarray(_z["visible_ids"], dtype=np.int32)
                self._mask_vis_edge_margin = int(_z["edge_margin"].item())
                self._mask_vis_min_pixels = int(_z["min_pixels"].item())
                self._mask_vis_edge_override = (
                    int(_z["edge_override_pixels"].item())
                    if "edge_override_pixels" in _z
                    else 0
                )
            self._mask_vis_idx = {str(k): i for i, k in enumerate(_scene_keys)}
            logging.info(
                "Mask visibility cache: %d scenes, %d frames, %d visible refs " "from %s",
                len(self._mask_vis_idx),
                len(self._mask_vis_frame_ids),
                len(self._mask_vis_visible_ids),
                _mask_vis_path,
            )

    def _camera_meta_slice(self, scene: str):
        if self._camera_meta_idx is None:
            return None
        row = self._camera_meta_idx.get(scene)
        if row is None:
            return None
        start = int(self._camera_meta_starts[row])
        count = int(self._camera_meta_counts[row])
        return row, start, start + count

    def _camera_meta_scene_dir(self, scene: str, fallback: str = None) -> str:
        meta_slice = self._camera_meta_slice(scene)
        if meta_slice is None:
            return fallback
        row, _, _ = meta_slice
        return osp.join(self.ROOT, str(self._camera_meta_scene_rels[row]))

    def _frame_map_from_camera_meta(self, scene: str, scene_dir: str = None):
        meta_slice = self._camera_meta_slice(scene)
        if meta_slice is None:
            return None
        _, start, end = meta_slice
        if scene_dir is None:
            scene_dir = self._camera_meta_scene_dir(scene, self.scenes.get(scene))

        frame_ids = self._camera_meta_frame_ids[start:end]
        frame_map = {}
        for offset, frame_idx_raw in enumerate(frame_ids):
            frame_idx = int(frame_idx_raw)
            rgb_path = osp.join(scene_dir, f"r_{frame_idx}.png")
            intr = self._camera_meta_intrinsics[start + offset]
            frame_map[frame_idx] = {
                "rgb_path": rgb_path,
                "seg_path": rgb_path.replace(".png", "ID.png"),
                "scene": scene,
                "frame_name": f"r_{frame_idx}",
                "w2c": self._camera_meta_w2c[start + offset],
                "fx": float(intr[0]),
                "fy": float(intr[1]),
                "cx": float(intr[2]),
                "cy": float(intr[3]),
            }
        self.camera_order_cache[scene] = [int(x) for x in frame_ids.tolist()]
        return frame_map

    def _mask_visibility_slice(self, scene: str):
        if self._mask_vis_idx is None:
            return None
        row = self._mask_vis_idx.get(scene)
        if row is None:
            return None
        start = int(self._mask_vis_starts[row])
        count = int(self._mask_vis_counts[row])
        return row, start, start + count

    def _get_mask_visible_ids(
        self,
        scene: str,
        frame_idx: int,
        edge_margin: int,
        min_pixels: int,
        edge_override_pixels: int = 0,
    ):
        if (
            self._mask_vis_idx is None
            or int(edge_margin) != self._mask_vis_edge_margin
            or int(min_pixels) != self._mask_vis_min_pixels
            or int(edge_override_pixels) != self._mask_vis_edge_override
        ):
            return None
        vis_slice = self._mask_visibility_slice(scene)
        if vis_slice is None:
            return None
        _, start, end = vis_slice
        frame_ids = self._mask_vis_frame_ids[start:end]
        pos = int(np.searchsorted(frame_ids, int(frame_idx)))
        if pos >= len(frame_ids) or int(frame_ids[pos]) != int(frame_idx):
            return self._mask_vis_empty

        abs_pos = start + pos
        v_start = int(self._mask_vis_visible_starts[abs_pos])
        v_count = int(self._mask_vis_visible_counts[abs_pos])
        if v_count <= 0:
            return self._mask_vis_empty
        return self._mask_vis_visible_ids[v_start : v_start + v_count]

    def _load_seg_mask(self, scene: str, frame_idx: int):
        cache_key = (scene, frame_idx)
        if cache_key in self.seg_mask_cache:
            self.seg_mask_cache.move_to_end(cache_key)
            return self.seg_mask_cache[cache_key]

        frame_map = self._get_scene_frames(scene)
        record = frame_map.get(frame_idx)
        if record is None:
            self._seg_cache_put(cache_key, None)
            return None
        seg_path = record["seg_path"]
        archive = getattr(self, "_scene_archive", None)
        if not path_exists(archive, seg_path):
            self._seg_cache_put(cache_key, None)
            return None

        with _silence_stderr_fd():
            mask = imread(archive, seg_path, cv2.IMREAD_UNCHANGED)
        if mask is None:
            logging.warning(f"Failed to load seg mask: {seg_path}")
            self._seg_cache_put(cache_key, None)
            return None

        if mask.dtype != np.uint16:
            logging.warning(f"Seg mask {seg_path} is not uint16, converting...")
            mask = mask.astype(np.uint16)

        self._seg_cache_put(cache_key, mask)
        return mask

    def _seg_cache_put(self, key, value) -> None:
        previous = self.seg_mask_cache.pop(key, None)
        self._seg_cache_bytes -= 0 if previous is None else previous.nbytes
        self.seg_mask_cache[key] = value
        self._seg_cache_bytes += 0 if value is None else value.nbytes
        while (len(self.seg_mask_cache) > self._seg_cache_max
               or self._seg_cache_bytes > self._seg_cache_max_bytes):
            _, evicted = self.seg_mask_cache.popitem(last=False)
            self._seg_cache_bytes -= 0 if evicted is None else evicted.nbytes
