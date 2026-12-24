from __future__ import annotations

import os
import os.path as osp
import random
import zlib
import cv2
import numpy as np
import torch


class SceneSamplingMixin:

    def _select_frame_indices(self, scene, img_per_seq):
        order = self._get_camera_order(scene)
        n = len(order)
        if img_per_seq >= n:
            return order[:]

        multiplier = 3
        window_size = min(n, img_per_seq * multiplier)
        max_start = n - window_size
        window_start = random.randint(0, max_start)

        window_indices = list(range(window_start, window_start + window_size))
        selected = random.sample(window_indices, img_per_seq)
        return [order[i] for i in sorted(selected)]

    @staticmethod
    def _instance_touches_edge(mask, iid, margin: int = 4) -> bool:
        inst_mask = mask == iid
        if not inst_mask.any():
            return True
        if (
            inst_mask[:margin].any()
            or inst_mask[-margin:].any()
            or inst_mask[:, :margin].any()
            or inst_mask[:, -margin:].any()
        ):
            return True
        return False

    def _choose_instances(
        self,
        ref_mask,
        scene,
        edge_margin: int = None,
        min_pixels: int = None,
        frame_idx: int = None,
        num_instances: int = None,
        required_instance_id: int = None,
    ):
        if edge_margin is None:
            edge_margin = self.instance_edge_margin
        if min_pixels is None:
            min_pixels = self.instance_min_pixels
        edge_override = self.instance_edge_override_pixels
        all_ids = list(set(np.unique(ref_mask).tolist()) - {0})
        if frame_idx is not None:
            cached_visible_ids = self._get_mask_visible_ids(
                scene=scene,
                frame_idx=frame_idx,
                edge_margin=edge_margin,
                min_pixels=min_pixels,
                edge_override_pixels=edge_override,
            )
            if cached_visible_ids is not None:
                cached_visible_ids = {int(iid) for iid in cached_visible_ids.tolist()}
                all_ids = [iid for iid in all_ids if int(iid) in cached_visible_ids]

        id_to_obj = self.id_to_obj_cache.get(scene, {})
        obj_to_id = {v: k for k, v in id_to_obj.items()}
        available = set(self.available_instances_cache.get(scene, []))

        candidates = []
        allowed_code_ids = getattr(self, "allowed_code_ids", None)
        for iid in all_ids:
            name = obj_to_id.get(iid)
            if not name or name not in available:
                continue
            if allowed_code_ids is not None:
                code_id = self._code_id_for_name(scene, name)
                if code_id is None or code_id not in allowed_code_ids:
                    continue
            inst_mask = ref_mask == iid
            n_px = int(inst_mask.sum())
            if n_px < min_pixels:
                continue
            if self._instance_touches_edge(ref_mask, iid, margin=edge_margin) and not (
                edge_override > 0 and n_px >= edge_override
            ):
                continue
            candidates.append((iid, name))

        count = self.num_instances_per_scene if num_instances is None else int(num_instances)
        if required_instance_id is not None:
            required = [pair for pair in candidates if pair[0] == required_instance_id]
            if not required:
                return [], []
            others = [pair for pair in candidates if pair[0] != required_instance_id]
            candidates = required + random.sample(others, min(len(others), count - 1))
            random.shuffle(candidates)
        elif len(candidates) > count:
            candidates = random.sample(candidates, count)
        if not candidates:
            return [], []
        valid_ids = [iid for iid, _ in candidates]
        valid_names = [name for _, name in candidates]
        return valid_ids, valid_names

    def _pick_views_for_instances(
        self,
        scene,
        ref_frame_idx,
        chosen_ids,
        img_per_seq,
        edge_margin: int = None,
        min_pixels: int = None,
        search_window_mult: int = None,
        min_visible_instances: int = None,
    ):
        if edge_margin is None:
            edge_margin = self.instance_edge_margin
        if min_pixels is None:
            min_pixels = self.instance_min_pixels
        edge_override = self.instance_edge_override_pixels
        if search_window_mult is None:
            search_window_mult = self.support_view_search_window_mult
        if min_visible_instances is None:
            min_visible_instances = self.support_view_min_visible_instances
        min_visible_instances = max(
            1,
            min(int(min_visible_instances), len(chosen_ids)),
        )

        if getattr(self, "support_view_sampling", "local_window") in ("wide_covisible", "random_covisible"):
            from .wide_views import select_wide_covisible_views
            return select_wide_covisible_views(
                self, scene, ref_frame_idx, chosen_ids, img_per_seq,
                edge_margin, min_pixels, min_visible_instances)

        order = self._get_camera_order(scene)
        n = len(order)
        if img_per_seq > n:
            return None
        if ref_frame_idx not in order:
            return self._select_frame_indices(scene, img_per_seq)

        ref_pos = order.index(ref_frame_idx)
        win_size = min(n, img_per_seq * search_window_mult)
        win_start = max(0, ref_pos - win_size // 2)
        win_start = min(win_start, n - win_size)
        win_end = win_start + win_size

        valid = []
        chosen_arr = np.asarray(chosen_ids, dtype=np.int32)
        for pos in range(win_start, win_end):
            fidx = order[pos]
            if fidx == ref_frame_idx:
                continue
            visible_ids = self._get_mask_visible_ids(
                scene=scene,
                frame_idx=fidx,
                edge_margin=edge_margin,
                min_pixels=min_pixels,
                edge_override_pixels=edge_override,
            )
            if visible_ids is not None:
                visible_count = int(np.isin(chosen_arr, visible_ids).sum())
                if visible_count >= min_visible_instances:
                    valid.append((pos, fidx))
                continue

            mask = self._load_seg_mask(scene, fidx)
            if mask is None:
                continue
            visible_count = 0
            for iid in chosen_ids:
                inst = mask == iid
                n_px = int(inst.sum())
                if n_px < min_pixels:
                    continue
                if self._instance_touches_edge(mask, iid, margin=edge_margin) and not (
                    edge_override > 0 and n_px >= edge_override
                ):
                    continue
                visible_count += 1
            if visible_count >= min_visible_instances:
                valid.append((pos, fidx))

        need = img_per_seq - 1
        if len(valid) < need:
            return None

        valid.sort(key=lambda x: x[0])
        m = len(valid)
        if m == need:
            extras = [f for _, f in valid]
        else:
            extras = []
            for j in range(need):
                lo = (j * m) // need
                hi = max(((j + 1) * m) // need, lo + 1)
                extras.append(valid[random.randrange(lo, hi)][1])
            extras = list(dict.fromkeys(extras))
            if len(extras) < need:
                pool = [f for _, f in valid if f not in extras]
                random.shuffle(pool)
                extras += pool[: need - len(extras)]

        return [ref_frame_idx] + sorted(extras)

    def _anchor_is_valid(self, masks_per_inst, chosen_ids, prompt_point):
        if not chosen_ids:
            return False

        mask_ok = all(
            bool((inst_masks := masks_per_inst.get(iid, [])) and np.any(inst_masks[0]))
            for iid in chosen_ids
        )
        prompt_ok = prompt_point is not None and np.all(prompt_point > 0)
        return mask_ok and prompt_ok

    def _sparse_point_rng(self, scene, ref_frame_idx, iid):
        subset = osp.basename(str(self.ROOT).rstrip("/"))
        if self.split != "train":
            key = f"{subset}/{scene}/{ref_frame_idx}/{iid}".encode()
            return np.random.default_rng(zlib.crc32(key))

        worker = torch.utils.data.get_worker_info()
        worker_id = worker.id if worker is not None else -1
        seed = torch.initial_seed()
        rank = int(os.environ.get("RANK", "0"))
        owner = (os.getpid(), worker_id, rank, seed)
        if (
            self._train_sparse_point_rng is None
            or getattr(self, "_train_sparse_point_rng_owner", None) != owner
        ):
            self._train_sparse_point_rng = np.random.default_rng(
                np.random.SeedSequence([
                    seed, rank, worker_id + 1, zlib.crc32(subset.encode()),
                    zlib.crc32(b"sparse_prompt"),
                ])
            )
            self._train_sparse_point_rng_owner = owner
        return self._train_sparse_point_rng

    def _sample_prompt_point(
        self,
        mask: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray | None:
        if self.prompt_point_mode == "center":
            return self._sample_center_point_from_mask(
                mask,
                rng,
                self.prompt_point_center_fraction,
            )
        return self._sample_uniform_point_from_mask(mask, rng)

    @staticmethod
    def _sample_uniform_point_from_mask(
        mask: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray | None:
        valid_yx = np.argwhere(np.asarray(mask, dtype=bool))
        if valid_yx.shape[0] == 0:
            return None
        y, x = valid_yx[int(rng.integers(valid_yx.shape[0]))]
        return np.asarray([float(x), float(y)], dtype=np.float32)

    @staticmethod
    def _sample_center_point_from_mask(
        mask: np.ndarray,
        rng: np.random.Generator,
        center_fraction: float,
    ) -> np.ndarray | None:
        binary = np.asarray(mask, dtype=bool)
        if not binary.any():
            return None
        padded = np.pad(binary.astype(np.uint8), 1)
        distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
        threshold = float(distance.max()) * float(center_fraction)
        ys, xs = np.nonzero(distance >= max(threshold, np.finfo(np.float32).tiny))
        if ys.shape[0] == 0:
            return SceneSamplingMixin._sample_uniform_point_from_mask(mask, rng)
        pick = int(rng.integers(ys.shape[0]))
        return np.asarray([float(xs[pick]), float(ys[pick])], dtype=np.float32)

    def _sample_point_from_mask(self, mask: np.ndarray) -> np.ndarray:
        valid_coords = np.argwhere(mask)
        if len(valid_coords) == 0:
            return None

        mask_uint8 = mask.astype(np.uint8)
        dist_transform = cv2.distanceTransform(mask_uint8, cv2.DIST_L2, 5)

        distances = dist_transform[valid_coords[:, 0], valid_coords[:, 1]]

        MAX_DIST = 1e6
        distances = np.clip(distances, 0, MAX_DIST)
        weights = np.power(distances, 2.0).astype(np.float64, copy=False)

        weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
        weights = np.clip(weights, 0.0, None)

        weight_sum = float(weights.sum())
        if weight_sum > 0.0 and np.isfinite(weight_sum):
            weights = weights / weight_sum
        else:
            weights = np.full(len(valid_coords), 1.0 / len(valid_coords), dtype=np.float64)

        chosen_idx = np.random.choice(len(valid_coords), p=weights)
        chosen = valid_coords[chosen_idx]
        return np.array([float(chosen[1]), float(chosen[0])], dtype=np.float32)
