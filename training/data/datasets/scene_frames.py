from __future__ import annotations

import glob
import logging
import os.path as osp
from pathlib import Path
import cv2
import numpy as np
from data.camera_order import greedy_camera_order
from data.datasets.internscenes_geometry import (
    crop_image_and_intrinsic,
    resize_crop_and_intrinsic,
    resize_image_and_intrinsic,
)
from data.datasets.internscenes_io import _silence_stderr_fd
from data.datasets.scene_archive import imread
from album.utils.geometry import affine_inverse_np


class SceneFramesMixin:

    def _frame_cache_put(self, scene, frames):
        self.frame_cache[scene] = frames
        self.frame_cache.move_to_end(scene)
        while len(self.frame_cache) > self._frame_cache_max:
            evicted, _ = self.frame_cache.popitem(last=False)
            self.camera_order_cache.pop(evicted, None)
            getattr(self, "_cam_order_built", set()).discard(evicted)

    def _extract_frame_number(self, filename: str) -> int:
        try:
            return int(filename.split("_")[1].split(".")[0])
        except (IndexError, ValueError):
            return 0

    def _get_scene_frames(self, scene: str) -> dict[int, dict]:
        if scene in self.frame_cache:
            self.frame_cache.move_to_end(scene)
            return self.frame_cache[scene]

        scene_dir = self.scenes[scene]
        cached_frame_map = self._frame_map_from_camera_meta(scene, scene_dir)
        if cached_frame_map is not None:
            self._frame_cache_put(scene, cached_frame_map)
            return cached_frame_map

        rgb_files = sorted(
            glob.glob(osp.join(scene_dir, "r_*.png")),
            key=lambda x: self._extract_frame_number(Path(x).name),
        )
        rgb_files = [
            f for f in rgb_files if "ID" not in Path(f).name and "_vis" not in Path(f).name
        ]

        frame_map = {}
        scene_hw = None
        for rgb_path in rgb_files:
            frame_idx = self._extract_frame_number(Path(rgb_path).name)
            frame_name = Path(rgb_path).stem

            camera_npz_path = f"{osp.splitext(rgb_path)[0]}.npz"
            if osp.exists(camera_npz_path):
                try:
                    camera_data = np.load(camera_npz_path)
                    c2w_matrix = camera_data["transform_matrix"]
                    camera_angle_x = float(camera_data["camera_angle_x"])
                    w2c_matrix = affine_inverse_np(c2w_matrix[None])[0]
                except Exception as e:
                    logging.warning(f"Failed to load camera data from {camera_npz_path}: {e}")
                    w2c_matrix = None
                    camera_angle_x = None
            else:
                logging.warning(f"Missing camera npz: {camera_npz_path}")
                w2c_matrix = None
                camera_angle_x = None

            if w2c_matrix is not None and camera_angle_x is not None:
                if scene_hw is None:
                    with _silence_stderr_fd():
                        img_temp = cv2.imread(rgb_path, cv2.IMREAD_UNCHANGED)
                    if img_temp is not None:
                        scene_hw = img_temp.shape[:2]
                if scene_hw is not None:
                    h, w = scene_hw
                    fx = w / (2.0 * np.tan(camera_angle_x / 2.0))
                    fy = fx
                    cx = w / 2.0
                    cy = h / 2.0
                else:
                    fx, fy, cx, cy = None, None, None, None
            else:
                fx, fy, cx, cy = None, None, None, None

            frame_map[frame_idx] = {
                "rgb_path": rgb_path,
                "seg_path": rgb_path.replace(".png", "ID.png"),
                "scene": scene,
                "frame_name": frame_name,
                "w2c": w2c_matrix,
                "fx": fx,
                "fy": fy,
                "cx": cx,
                "cy": cy,
            }

        self._frame_cache_put(scene, frame_map)
        return frame_map

    def _get_camera_order(self, scene: str) -> list:
        precomputed = getattr(self, "_precomputed_camera_order", None)
        if precomputed is not None:
            meta_slice = self._camera_meta_slice(scene)
            if meta_slice is not None:
                _, start, end = meta_slice
                return precomputed[start:end].tolist()

        built = getattr(self, "_cam_order_built", None)
        if built is None:
            built = set()
            self._cam_order_built = built
        if scene in built:
            return self.camera_order_cache[scene]

        frame_map = self._get_scene_frames(scene)
        keys = sorted(frame_map.keys())
        order = list(keys)
        try:
            order = greedy_camera_order(keys, [frame_map[k].get("w2c") for k in keys])
        except Exception as e:
            logging.warning(f"camera-order build failed for {scene}: {e}; using filename order")
            order = list(keys)

        self.camera_order_cache[scene] = order
        built.add(scene)
        return order

    def get_crop_source_shape(self, aspect_ratio: float) -> np.ndarray:
        short_size = int(self.crop_source_size * aspect_ratio)
        short_size = short_size // self.patch_size * self.patch_size
        return np.array([short_size, self.crop_source_size])

    def process_one_image(
        self,
        image,
        extri_opencv,
        intri_opencv,
        original_size,
        target_image_shape,
        track=None,
        filepath=None,
        safe_bound=4,
        fov_crop_box=None,
    ):
        image = np.copy(image)
        extri_opencv = np.copy(extri_opencv)
        intri_opencv = np.copy(intri_opencv)
        if track is not None:
            track = np.copy(track)

        if fov_crop_box is not None:
            image, intri_opencv, track = resize_crop_and_intrinsic(
                image, intri_opencv, target_image_shape, fov_crop_box, track=track,
            )
            return image, extri_opencv, intri_opencv, track

        original_size = np.array(image.shape[:2])
        target_shape = target_image_shape

        image, intri_opencv, track = resize_image_and_intrinsic(
            image,
            intri_opencv,
            target_shape,
            original_size,
            track=track,
            safe_bound=safe_bound,
        )

        image, intri_opencv, track = crop_image_and_intrinsic(
            image,
            intri_opencv,
            target_shape,
            track=track,
            filepath=filepath,
            strict=True,
        )

        return image, extri_opencv, intri_opencv, track

    def _process_frame(
        self,
        scene: str,
        frame_idx: int,
        ref_frame_idx: int,
        ref_mask,
        chosen_ids,
        anchor_frame_idx,
        target_shape,
        prompt_point_anchor,
        masks_per_inst,
        crop_source_shape=None,
    ):
        frame_map = self._get_scene_frames(scene)
        record = frame_map.get(frame_idx)
        if record is None:
            logging.warning(f"Frame {frame_idx} not found in scene {scene}")
            print(f"[DEBUG] _process_frame: frame {frame_idx} not found in scene {scene}")
            return None
        rgb_path = record["rgb_path"]

        image = self._load_rgb_image(rgb_path)
        if image is None:
            print(f"[DEBUG] _process_frame: _load_rgb_image failed for {rgb_path}")
            return None
        original_size = np.array(image.shape[:2])

        intri = np.array(
            [
                [record["fx"], 0, record["cx"]],
                [0, record["fy"], record["cy"]],
                [0, 0, 1],
            ],
            dtype=np.float32,
        )
        extri = np.array(record["w2c"], dtype=np.float32)

        track = self._build_reference_points(original_size).copy()
        is_anchor = frame_idx == anchor_frame_idx
        prompt_track_idx = None
        if is_anchor and prompt_point_anchor is not None:
            track = np.concatenate([track, prompt_point_anchor[None]], axis=0)
            prompt_track_idx = len(track) - 1

        seg = ref_mask if (frame_idx == ref_frame_idx) else self._load_seg_mask(scene, frame_idx)
        if seg is None:
            return None
        fov_crop_box = None
        fov_crop_aug = getattr(self, "fov_crop_aug", None)
        if fov_crop_aug is not None:
            fov_crop_box = fov_crop_aug.sample_crop(
                seg, chosen_ids, target_shape,
                prompt_point=prompt_point_anchor if is_anchor else None,
            )

        (
            image_proc,
            extri_proc,
            intri_proc,
            track_proc,
        ) = self.process_one_image(
            image,
            extri,
            intri,
            original_size,
            target_shape,
            track=track,
            filepath=rgb_path,
            fov_crop_box=fov_crop_box,
        )

        crop_source_image = None
        crop_source_track = None
        if is_anchor and crop_source_shape is not None:
            crop_source_image, _, _, crop_source_track = self.process_one_image(
                image,
                extri,
                intri,
                original_size,
                crop_source_shape,
                track=track,
                filepath=rgb_path,
                fov_crop_box=fov_crop_box,
            )

        if track_proc is None:
            track_proc = np.zeros_like(track)
        prompt_out = (
            track_proc[prompt_track_idx] if (is_anchor and prompt_track_idx is not None) else None
        )

        src_pts = track[:3].astype(np.float32)
        dst_pts = track_proc[:3].astype(np.float32)
        for iid in chosen_ids:
            warped = self._warp_mask_with_points(
                seg == iid, src_pts, dst_pts, image_proc.shape[:2]
            )
            masks_per_inst[iid].append(warped)

        return {
            "image": image_proc,
            "w2c": extri_proc,
            "intrinsics": intri_proc,
            "original_size": original_size,
            "prompt_point": prompt_out,
            "track_proc": track_proc[:3],
            "crop_source_image": crop_source_image,
            "crop_source_track": (
                crop_source_track[:3] if crop_source_track is not None else None
            ),
        }

    def _load_rgb_image(self, rgb_path):
        img = imread(getattr(self, "_scene_archive", None), rgb_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            logging.warning(f"Cannot load image: {rgb_path}")
            return None
        n_ch = img.shape[2] if img.ndim == 3 else 1
        if n_ch == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        if n_ch == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    def _get_frame_key(self, filename: str) -> str:
        return Path(filename).stem

    def _build_reference_points(self, original_size):
        h, w = original_size
        return np.array(
            [
                [0.0, 0.0],
                [float(w - 1), 0.0],
                [0.0, float(h - 1)],
            ],
            dtype=np.float32,
        )

    def _warp_mask_with_points(self, mask, src_pts, dst_pts, output_shape):
        h, w = output_shape
        mask_uint8 = mask.astype(np.uint8) * 255
        affine = cv2.getAffineTransform(src_pts, dst_pts)
        warped = cv2.warpAffine(
            mask_uint8,
            affine,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        return warped.astype(bool)
