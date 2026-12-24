from __future__ import annotations

import os.path as osp
import random
import cv2
import numpy as np


class SceneSampleMixin:

    def get_data(
        self,
        seq_index: int = None,
        img_per_seq: int = None,
        seq_name: str = None,
        ids: list = None,
        aspect_ratio: float = 1.0,
        hard_occurrence: dict | None = None,
        _retry_depth: int = 0,
        num_instances: int | None = None,
        preserve_scene: bool = False,
    ) -> dict:
        if preserve_scene and (self.inside_random or hard_occurrence is not None):
            raise ValueError('Scene-preserving reads cannot use random scene/asset routing')
        k = self.num_instances_per_scene if num_instances is None else int(num_instances)
        if k < 1:
            raise ValueError('Instance count must be positive')
        MAX_RETRY_DEPTH = 50
        if _retry_depth >= MAX_RETRY_DEPTH:
            raise RuntimeError(
                f"InternScenesDataset.get_data exhausted {MAX_RETRY_DEPTH} retries "
                f"(last seq_index={seq_index}, inside_random={self.inside_random}). "
                f"Likely cause: too-strict instance filter vs preprocessed scene set."
            )

        def retry(tag=""):
            if preserve_scene:
                from data.variable_instances import SceneSampleRetry
                raise SceneSampleRetry(tag)
            new_hard_occurrence = hard_occurrence
            new_seq_index = seq_index
            if hard_occurrence is not None:
                if num_instances is not None:
                    from data.variable_instances import instance_count_index
                    eligible = np.flatnonzero(instance_count_index(self).occurrence_capacities() >= k)
                    new_hard_occurrence = self.hard_query_occurrences[int(random.choice(eligible))]
                else:
                    new_hard_occurrence = self.sample_hard_query_occurrence()
                new_seq_index = self.sequence_index_by_name[str(new_hard_occurrence["scene"])]
            elif not self.inside_random:
                new_seq_index = random.randint(0, self.sequence_list_len - 1)
            return self.get_data(
                seq_index=new_seq_index,
                img_per_seq=img_per_seq,
                seq_name=seq_name,
                ids=ids,
                aspect_ratio=aspect_ratio,
                hard_occurrence=new_hard_occurrence,
                _retry_depth=_retry_depth + 1,
                num_instances=num_instances,
            )

        if hard_occurrence is not None:
            hard_scene = str(hard_occurrence["scene"])
            if hard_scene not in self.sequence_index_by_name:
                return retry("hard occurrence scene is outside this split")
            seq_index = self.sequence_index_by_name[hard_scene]
        elif self.inside_random:
            seq_index = random.randint(0, self.sequence_list_len - 1)
        if seq_index is None:
            raise NotImplementedError("seq_index is required.")
        if num_instances is not None and hard_occurrence is None:
            from data.variable_instances import instance_count_index
            seq_index, variable_ref = instance_count_index(self).choose_reference(
                seq_index, k, preserve_scene=preserve_scene)
        scene = self.sequence_list[seq_index]

        if hard_occurrence is None:
            if num_instances is not None:
                ref_frame_idx = variable_ref
            else:
                seed_frames = self._select_frame_indices(scene, 1)
                ref_frame_idx = seed_frames[0]
        else:
            ref_frame_idx = int(hard_occurrence["ref_frame"])

        ref_mask = self._load_seg_mask(scene, ref_frame_idx)
        if ref_mask is None:
            return retry("ref mask missing")
        if hard_occurrence is None:
            chosen_ids, chosen_names = self._choose_instances(
                ref_mask,
                scene,
                frame_idx=ref_frame_idx,
                num_instances=num_instances,
            )
        elif num_instances is not None:
            target = int(hard_occurrence['target_code'])
            required = next((int(iid) for iid, name in zip(
                hard_occurrence['instance_ids'], hard_occurrence['instance_names'])
                if self._code_id_for_name(scene, str(name)) == target), None)
            if required is None:
                return retry('asset-balanced target missing')
            chosen_ids, chosen_names = self._choose_instances(
                ref_mask, scene, frame_idx=ref_frame_idx, num_instances=k,
                required_instance_id=required)
        else:
            chosen_ids = [int(iid) for iid in hard_occurrence["instance_ids"]]
            chosen_names = [str(name) for name in hard_occurrence["instance_names"]]
            paired = list(zip(chosen_ids, chosen_names))
            random.shuffle(paired)
            chosen_ids = [iid for iid, _ in paired]
            chosen_names = [name for _, name in paired]
        if not chosen_names or (num_instances is not None and len(chosen_ids) < k):
            return retry("no valid instances")

        if img_per_seq > 1:
            frame_indices = self._pick_views_for_instances(
                scene,
                ref_frame_idx,
                chosen_ids,
                img_per_seq,
            )
            if frame_indices is None:
                return retry("not enough strict-pass supporting views")
        else:
            frame_indices = [ref_frame_idx]

        anchor_inst_mask = ref_mask == chosen_ids[0]
        prompt_point_anchor = (
            self._sample_point_from_mask(anchor_inst_mask) if np.any(anchor_inst_mask) else None
        )

        target_shape = self.get_target_shape(aspect_ratio)
        crop_source_shape = (
            self.get_crop_source_shape(aspect_ratio)
            if self.crop_source_size is not None
            else None
        )
        masks_per_inst = {iid: [] for iid in chosen_ids}
        frames = []

        for frame_idx in frame_indices:
            frame = self._process_frame(
                scene=scene,
                frame_idx=frame_idx,
                ref_frame_idx=ref_frame_idx,
                ref_mask=ref_mask,
                chosen_ids=chosen_ids,
                anchor_frame_idx=frame_indices[0],
                target_shape=target_shape,
                prompt_point_anchor=prompt_point_anchor,
                masks_per_inst=masks_per_inst,
                crop_source_shape=crop_source_shape,
            )
            if frame is None:
                return retry("frame is None")
            frames.append(frame)

        if not self._anchor_is_valid(masks_per_inst, chosen_ids, frames[0]["prompt_point"]):
            return retry("anchor invalid")

        if getattr(self, "support_view_sampling", "local_window") in ("wide_covisible", "random_covisible"):
            if any(sum(bool(np.asarray(mask).any()) for mask in masks) < 2
                   for masks in masks_per_inst.values()):
                return retry("target lost its support view after image preprocessing")

        scene_objs_dir = osp.join(self.scenes[scene], "clean_canonical_instances")

        inst_data = self._load_instance_data(
            chosen_ids=chosen_ids,
            chosen_names=chosen_names,
            masks_per_inst=masks_per_inst,
            scene_objs_dir=scene_objs_dir,
            ref_w2c=frames[0]["w2c"],
        )
        if inst_data is None or len(inst_data["layouts"]) < k:
            return retry("inst_data insufficient")

        prompt_points = []
        for iid, inst_masks in zip(inst_data["ids"][:k], inst_data["masks"][:k]):
            point = self._sample_prompt_point(
                inst_masks[0],
                self._sparse_point_rng(scene, ref_frame_idx, iid),
            )
            if point is None:
                return retry("empty warped anchor mask for sparse prompt")
            prompt_points.append(point)

        names_list = inst_data["names"][:k]
        out = {
            "seq_name": f"{scene}",
            "ids": np.array(frame_indices),
            "frame_num": len(frames),
            "images": [f["image"] for f in frames],
            "layout": np.stack(inst_data["layouts"][:k]),
            "instance_masks": np.stack(inst_data["masks"][:k]),
            "original_sizes": [f["original_size"] for f in frames],
            "prompt_point": frames[0]["prompt_point"],
            "prompt_points": np.stack(prompt_points).astype(np.float32),
            "instance_id": np.array(inst_data["ids"][:k], dtype=np.int32),
            "instance_name": np.array(names_list),
        }
        if getattr(self, 'return_camera_targets', False):
            flip = np.diag([1., -1., -1., 1.]).astype(np.float32)
            out['camera_w2c'] = np.stack([flip @ f['w2c'] for f in frames]).astype(np.float32)
            out['camera_intrinsics'] = np.stack([f['intrinsics'] for f in frames]).astype(np.float32)
        if crop_source_shape is not None:
            anchor = frames[0]
            if anchor["crop_source_image"] is None:
                return retry("crop source missing on the anchor frame")
            transform = cv2.getAffineTransform(
                np.ascontiguousarray(anchor["track_proc"], dtype=np.float32),
                np.ascontiguousarray(anchor["crop_source_track"], dtype=np.float32),
            ).astype(np.float32)
            out["crop_source_image"] = anchor["crop_source_image"]
            source_h, source_w = anchor["crop_source_image"].shape[:2]
            view_h, view_w = out["images"][0].shape[:2]
            out["crop_source_scale"] = np.asarray([
                transform[0, 0] * view_w / source_w,
                transform[1, 1] * view_h / source_h,
            ], dtype=np.float32)
            out["crop_source_points"] = (
                out["prompt_points"] @ transform[:, :2].T + transform[:, 2]
            ).astype(np.float32)

        if self.codebook_name_to_id is not None:
            ids = []
            for name in names_list:
                code_id = self._code_id_for_name(scene, name)
                if code_id is None:
                    return retry(f"instance '{scene}/{name}' not in codebook")
                ids.append(code_id)
            out["gt_id"] = np.array(ids, dtype=np.int64)
            if self.reference_candidates_enabled:
                from data.reference_candidates import (
                    sample_scene_candidates,
                    scene_asset_ids,
                )
                excluded = self.reference_unseen_ids if self.split == "train" else ()
                hard_ids = ()
                if self.reference_hard_neighbors is not None:
                    hard_ids = self.reference_hard_neighbors[ids].reshape(-1)
                    hard_ids = hard_ids[hard_ids >= 0]
                elif self.reference_categories is not None:
                    target_categories = self.reference_categories[ids]
                    hard_ids = np.flatnonzero(np.isin(
                        self.reference_categories, target_categories[target_categories >= 0]
                    ))
                candidates = sample_scene_candidates(
                    scene_asset_ids(self, scene),
                    ids,
                    n_codes=self.codebook_n_codes,
                    candidate_count=self.reference_candidate_count,
                    excluded_ids=excluded,
                    hard_negative_ids=hard_ids,
                    hard_negative_fraction=self.reference_hard_negative_fraction,
                    include_scene_assets=self.reference_candidate_scope == "scene",
                )
                local = {int(code): index for index, code in enumerate(candidates)}
                out["candidate_ids"] = candidates
                out["target_candidate_index"] = np.asarray(
                    [local[code] for code in ids],
                    dtype=np.int64,
                )
                out["target_unseen_asset"] = np.asarray(
                    [code in self.reference_unseen_ids for code in ids]
                )
        return out
