from __future__ import annotations

import logging
import os.path as osp
import random
from pathlib import Path
import numpy as np
import torch
from album.utils.selectable_code_filter import (
    load_selectable_bank_payload as _load_selectable_bank_payload,
    hierarchy_leaf_to_category as _hierarchy_leaf_to_category,
    selectable_category_code_mask as _selectable_category_code_mask,
    selectable_category_train_scene_counts as _selectable_category_train_scene_counts,
    selectable_train_scene_counts as _selectable_train_scene_counts,
)

_LAYOUT_WORLD_FIXES = {
    "identity": np.eye(4, dtype=np.float64),
    "Rx+90": np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64),
    "Rx-90": np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64),
}


class SceneAssetsMixin:

    def _expected_selectable_bank_filters(self) -> dict[str, int]:
        return {
            "instance_min_pixels": self.instance_min_pixels,
            "instance_edge_margin": self.instance_edge_margin,
            "instance_edge_override_pixels": self.instance_edge_override_pixels,
            "num_instances_per_scene": self.num_instances_per_scene,
            "support_view_search_window_mult": self.support_view_search_window_mult,
            "support_view_min_visible_instances": self.support_view_min_visible_instances,
        }

    def _selectable_bank_payload(self) -> dict:
        if not self.selectable_bank_path:
            raise ValueError(
                "selectable_bank_path is required when selectable-code filtering "
                "or hard-query sampling is enabled"
            )
        bank_path = str(Path(str(self.selectable_bank_path)).expanduser().absolute())
        payload = _load_selectable_bank_payload(bank_path)
        expected_filters = self._expected_selectable_bank_filters()
        actual_filters = payload.get("filters", {})
        mismatched = {
            key: (actual_filters.get(key), value)
            for key, value in expected_filters.items()
            if int(actual_filters.get(key, -1)) != int(value)
        }
        if mismatched:
            raise ValueError(
                "Selectable bank filters do not match the loader: "
                f"{mismatched}"
            )
        return payload

    def _load_code_scene_allowlist(self) -> None:
        minimum = self.min_train_selectable_scenes_per_code
        if minimum <= 0:
            return
        if self.codebook_name_to_id is None:
            raise ValueError(
                "codebook_path is required when min_train_selectable_scenes_per_code > 0"
            )
        self._selectable_bank_payload()
        bank_path = str(Path(str(self.selectable_bank_path)).expanduser().absolute())
        if self.selectable_filter_level == "category":
            hierarchy_path = str(
                Path(str(self.selectable_hierarchy_path)).expanduser().absolute()
            )
            allowed_mask = _selectable_category_code_mask(
                bank_path,
                hierarchy_path,
                min_train_scenes=minimum,
                n_codes=self.codebook_n_codes,
            )
            self.allowed_code_ids = frozenset(
                allowed_mask.nonzero(as_tuple=False).flatten().tolist()
            )
            category_counts = _selectable_category_train_scene_counts(
                bank_path,
                hierarchy_path,
            )
            leaf_to_category = _hierarchy_leaf_to_category(hierarchy_path)
            active_categories = torch.unique(
                leaf_to_category[allowed_mask]
            ).numel()
            logging.info(
                "Selectable-category filter: keep_categories=%d/%d keep_codes=%d/%d "
                "min_train_scenes=%d",
                active_categories,
                len(category_counts),
                len(self.allowed_code_ids),
                self.codebook_n_codes,
                minimum,
            )
        else:
            scene_counts = _selectable_train_scene_counts(bank_path)
            self.allowed_code_ids = frozenset(
                code_id for code_id, count in scene_counts.items() if count >= minimum
            )
            single_scene_codes = sum(count == 1 for count in scene_counts.values())
            unseen_codes = max(self.codebook_n_codes - len(scene_counts), 0)
            logging.info(
                "Selectable-code filter: keep=%d/%d min_train_scenes=%d "
                "single_scene_removed=%d no_selectable_train_scene=%d",
                len(self.allowed_code_ids),
                self.codebook_n_codes,
                minimum,
                single_scene_codes,
                unseen_codes,
            )

    def _load_selectable_query_bank(self) -> None:
        if (
            self.split != "train"
            or not (self.asset_balanced_probability > 0.0 or (
                self.inside_random and self.hard_query_probability > 0.0
            ))
        ):
            return
        bank_path = Path(str(self.selectable_bank_path))
        payload = self._selectable_bank_payload()
        subset = osp.basename(str(self.ROOT).rstrip("/"))
        subset_payload = payload.get("subsets", {}).get(subset)
        if subset_payload is None:
            raise KeyError(f"Selectable bank has no subset {subset!r}: {bank_path}")
        allowed_scenes = set(self.sequence_list)
        self.hard_query_occurrences = [
            occurrence
            for occurrence in subset_payload.get("occurrences", [])
            if str(occurrence["scene"]) in allowed_scenes
            and (
                self.allowed_code_ids is None
                or all(
                    int(code_id) in self.allowed_code_ids
                    for code_id in occurrence.get("code_ids", [])
                )
            )
        ]
        if not self.hard_query_occurrences:
            raise ValueError(
                f"Selectable bank has no train occurrences for subset {subset!r}"
            )
        logging.info(
            "Selectable query bank: subset=%s occurrences=%d legacy_probability=%.2f asset_balanced_probability=%.2f",
            subset,
            len(self.hard_query_occurrences),
            self.hard_query_probability,
            self.asset_balanced_probability,
        )

    def sample_hard_query_occurrence(self) -> dict:
        if not self.hard_query_occurrences:
            raise RuntimeError("No selectable hard-query occurrences are loaded")
        return random.choice(self.hard_query_occurrences)

    def _code_id_for_name(self, scene: str, name: str) -> int | None:
        if self.codebook_name_to_id is None:
            return None
        subset = osp.basename(self.ROOT.rstrip("/"))
        scene_slash = scene.replace("__", "/")
        candidates = (
            f"{scene}/{name}",
            f"{subset}/{scene}/{name}",
            f"{subset}/{scene_slash}/{name}",
        )
        key = next((key for key in candidates if key in self.codebook_name_to_id), None)
        return None if key is None else int(self.codebook_name_to_id[key])

    def _load_instance_data(
        self,
        chosen_ids,
        chosen_names,
        masks_per_inst,
        scene_objs_dir,
        ref_w2c,
    ):
        layouts = []
        ids, names, masks_stacked = [], [], []

        scene_id = None
        if self._inst_meta_idx is not None:
            scene_dir = osp.dirname(scene_objs_dir.rstrip("/"))
            scene_id = osp.relpath(scene_dir, self.ROOT).replace("/", "__")

        for iid, name in zip(chosen_ids, chosen_names):
            if self._inst_meta_idx is not None:
                meta_i = self._inst_meta_idx.get(f"{scene_id}/{name}")
                if meta_i is None:
                    logging.warning(f"Instance meta cache miss for '{scene_id}/{name}', skipping.")
                    continue
                can_to_world = np.asarray(self._inst_meta_mats[meta_i], dtype=np.float64)
            else:
                instance_path = osp.join(scene_objs_dir, f"{name}.npz")
                if not osp.exists(instance_path):
                    logging.warning(f"{instance_path}")
                    logging.warning(f"Missing data for instance '{name}', skipping.")
                    continue
                with np.load(instance_path) as instance_data:
                    can_to_world = np.asarray(
                        instance_data["transform_matrix"],
                        dtype=np.float64,
                    )
            w2c_conv = np.asarray(ref_w2c, dtype=np.float64)
            if w2c_conv.shape == (3, 4):
                w2c_conv = np.vstack([w2c_conv, [0.0, 0.0, 0.0, 1.0]])
            can_to_cam0 = w2c_conv @ self._layout_fix_T @ can_to_world

            scale, rot6d, center = self._decompose_transform_matrix(can_to_cam0)
            layout = np.concatenate([center, np.atleast_1d(np.mean(scale)), rot6d])

            inst_masks = masks_per_inst.get(iid, [])
            if not inst_masks:
                continue

            layouts.append(layout)
            ids.append(iid)
            names.append(name)
            masks_stacked.append(np.stack(inst_masks, axis=0))

        if not layouts:
            return None
        return {
            "layouts": layouts,
            "ids": ids,
            "names": names,
            "masks": masks_stacked,
        }

    @staticmethod
    def _decompose_transform_matrix(transform_matrix: np.ndarray):
        mat = np.asarray(transform_matrix, dtype=np.float64)
        if mat.shape != (4, 4):
            raise ValueError(f"transform_matrix shape must be (4, 4), got {mat.shape}")

        center = mat[:3, 3].copy()
        linear = mat[:3, :3]

        scale = np.linalg.norm(linear, axis=0)
        safe_scale = np.where(scale > 1e-12, scale, 1.0)
        rotation = linear / safe_scale[None, :]

        u, _, vh = np.linalg.svd(rotation)
        rotation = u @ vh
        if np.linalg.det(rotation) < 0:
            u[:, -1] *= -1
            rotation = u @ vh

        rotation_6d = np.concatenate([rotation[:, 0], rotation[:, 1]], axis=0)

        return (
            scale.astype(np.float32),
            rotation_6d.astype(np.float32),
            center.astype(np.float32),
        )
