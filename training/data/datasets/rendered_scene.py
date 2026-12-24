from __future__ import annotations

import logging
import os.path as osp
from collections import OrderedDict

import numpy as np
import torch

from data.base_dataset import BaseDataset
from album.utils.selectable_code_filter import hierarchy_leaf_to_category as _hierarchy_leaf_to_category

from .scene_archive import open_scene_archive
from .scene_assets import SceneAssetsMixin, _LAYOUT_WORLD_FIXES
from .scene_index import SceneIndexMixin
from .scene_metadata import SceneMetadataMixin
from .internscenes_geometry import get_fov_crop_augmentation
from .scene_frames import SceneFramesMixin
from .scene_sampling import SceneSamplingMixin
from .scene_sample import SceneSampleMixin


class RenderedSceneDataset(
    SceneSampleMixin,
    SceneSamplingMixin,
    SceneFramesMixin,
    SceneAssetsMixin,
    SceneIndexMixin,
    SceneMetadataMixin,
    BaseDataset,
):

    dataset_name = "Rendered scene"

    def __init__(
        self,
        common_conf,
        split: str = "train",
        root: str = None,
        min_num_images: int = 3,
        train_ratio: float = 0.9,
        split_seed: int = 42,
        split_cache_file: str = None,
        scan_skip_file: str = None,
        codebook_path: str = None,
        **kwargs,
    ):
        super().__init__(common_conf=common_conf)

        augs = getattr(common_conf, "augs", None)
        self.fov_crop_aug = get_fov_crop_augmentation(
            augs.get("fov_crop") if augs is not None else None, split,
        )
        self.inside_random = common_conf.inside_random
        self.prompt_point_mode = str(
            getattr(common_conf, "prompt_point_mode", "uniform") or "uniform"
        )
        if self.prompt_point_mode not in ("uniform", "center"):
            raise ValueError(
                "prompt_point_mode must be 'uniform' or 'center', "
                f"got {self.prompt_point_mode!r}"
            )
        self.prompt_point_center_fraction = float(
            getattr(common_conf, "prompt_point_center_fraction", 0.7)
        )
        if not 0.0 < self.prompt_point_center_fraction <= 1.0:
            raise ValueError("prompt_point_center_fraction must lie in (0, 1]")
        crop_source_size = getattr(common_conf, "crop_source_size", None)
        self.crop_source_size = int(crop_source_size) if crop_source_size else None
        if self.crop_source_size is not None:
            if self.crop_source_size % self.patch_size != 0:
                raise ValueError(
                    "crop_source_size must be a multiple of patch_size, got "
                    f"{self.crop_source_size} with patch_size={self.patch_size}"
                )
            if self.crop_source_size <= self.img_size:
                raise ValueError(
                    "crop_source_size must exceed img_size to add real pixels, "
                    f"got {self.crop_source_size} <= {self.img_size}"
                )
        self.selectable_bank_path = getattr(common_conf, "selectable_bank_path", None)
        self.min_train_selectable_scenes_per_code = int(
            getattr(common_conf, "min_train_selectable_scenes_per_code", 0) or 0
        )
        if self.min_train_selectable_scenes_per_code < 0:
            raise ValueError(
                "min_train_selectable_scenes_per_code must be non-negative"
            )
        self.selectable_filter_level = str(
            getattr(common_conf, "selectable_filter_level", "code") or "code"
        )
        if self.selectable_filter_level not in ("code", "category"):
            raise ValueError(
                "selectable_filter_level must be 'code' or 'category', got "
                f"{self.selectable_filter_level!r}"
            )
        self.selectable_hierarchy_path = getattr(
            common_conf,
            "selectable_hierarchy_path",
            None,
        )
        if (
            self.min_train_selectable_scenes_per_code > 0
            and self.selectable_filter_level == "category"
            and not self.selectable_hierarchy_path
        ):
            raise ValueError(
                "selectable_hierarchy_path is required for category-level filtering"
            )
        self.allowed_code_ids: frozenset[int] | None = None
        self.hard_query_probability = float(
            getattr(common_conf, "hard_query_probability", 0.0) or 0.0
        )
        if not 0.0 <= self.hard_query_probability <= 1.0:
            raise ValueError("hard_query_probability must lie in [0, 1]")
        self.hard_query_occurrences = []
        self.asset_balanced_probability = float(
            getattr(common_conf, "asset_balanced_probability", 0.0) or 0.0
        ) if split == "train" else 0.0
        if not 0.0 <= self.asset_balanced_probability <= 1.0:
            raise ValueError("asset_balanced_probability must lie in [0, 1]")
        self._train_sparse_point_rng = None
        self._train_sparse_point_rng_owner = None
        self.num_instances_per_scene = getattr(common_conf, "num_instances_per_scene", 2)
        self.support_view_sampling = str(getattr(common_conf, "support_view_sampling", "local_window"))
        if self.support_view_sampling not in ("local_window", "wide_covisible", "random_covisible"):
            raise ValueError("Unknown support_view_sampling policy")
        self.support_view_search_window_mult = int(
            getattr(common_conf, "support_view_search_window_mult", 3)
        )
        self.support_view_min_visible_instances = int(
            getattr(
                common_conf,
                "support_view_min_visible_instances",
                self.num_instances_per_scene,
            )
        )
        self.instance_min_pixels = int(getattr(common_conf, "instance_min_pixels", 200))
        self.instance_edge_margin = int(getattr(common_conf, "instance_edge_margin", 4))
        self.instance_edge_override_pixels = int(
            getattr(common_conf, "instance_edge_override_pixels", 0)
        )
        self.layout_world_fix = str(getattr(common_conf, "layout_world_fix", "identity"))
        if self.layout_world_fix not in _LAYOUT_WORLD_FIXES:
            raise ValueError(
                f"layout_world_fix must be one of {sorted(_LAYOUT_WORLD_FIXES)}, "
                f"got {self.layout_world_fix!r}"
            )
        self._layout_fix_T = _LAYOUT_WORLD_FIXES[self.layout_world_fix]
        self.ROOT = root
        self._init_metadata_caches(common_conf)
        self.split = split
        if self.split != "train" or not self.inside_random:
            self.hard_query_probability = 0.0
        self.train_ratio = train_ratio
        self.split_seed = split_seed
        self.split_cache_file = split_cache_file
        self.scan_skip_file = self._resolve_scan_skip_file(scan_skip_file)
        self._scene_split_map = None
        self.min_num_images = min_num_images
        self.return_camera_targets = bool(getattr(common_conf, 'return_camera_targets', False))

        self.codebook_name_to_id = None
        self.codebook_n_codes = 0
        if codebook_path:
            payload = torch.load(codebook_path, map_location="cpu", weights_only=False)
            self.codebook_name_to_id = payload["name_to_id"]
            self.codebook_n_codes = len(payload["names"])
            logging.info(f"Loaded codebook from {codebook_path}: {self.codebook_n_codes} codes")
        self._load_code_scene_allowlist()

        self._scene_id_map_cache = None
        scene_id_map_cache_path = kwargs.get("scene_id_map_cache_path") or getattr(common_conf, "scene_id_map_cache_path", None)
        if scene_id_map_cache_path:
            payload = torch.load(scene_id_map_cache_path, map_location="cpu", weights_only=False)
            if payload.get("version") != 1 or osp.abspath(payload["dataset_root"]) != osp.abspath(self.ROOT):
                raise ValueError(f"Scene ID-map cache does not match dataset root: {scene_id_map_cache_path}")
            self._scene_id_map_cache = payload["scenes"]

        self.frame_cache = OrderedDict()
        self._frame_cache_max = int(getattr(common_conf, "frame_cache_max_scenes", 128))
        if self._frame_cache_max < 1:
            raise ValueError("frame_cache_max_scenes must be positive")
        self.scenes = {}
        self.scene_frame_counts = {}
        self.seg_mask_cache = OrderedDict()
        self._seg_cache_max = 4000
        self._seg_cache_max_bytes = int(
            float(getattr(common_conf, "seg_cache_max_mb", 64)) * 1024 ** 2
        )
        if self._seg_cache_max_bytes < 0:
            raise ValueError("seg_cache_max_mb must be nonnegative")
        self._seg_cache_bytes = 0
        self.id_to_obj_cache = {}
        self.camera_order_cache = {}
        self.available_instances_cache = {}
        self._missing_id_to_obj_scenes = set()

        self._scene_archive = None
        scene_archive_index = kwargs.get("scene_archive_index") or getattr(
            common_conf, "scene_archive_index", None
        )
        if scene_archive_index:
            missing = [name for name, cache in (
                ("camera_meta_cache_dir", self._camera_meta_idx),
                ("instance_meta_cache_dir", self._inst_meta_idx),
                ("scene_id_map_cache_path", self._scene_id_map_cache),
            ) if cache is None]
            if missing:
                raise ValueError(f"scene_archive_index requires {', '.join(missing)}")
            self._scene_archive = open_scene_archive(scene_archive_index)
            logging.info("%s frames served from scene archive %s",
                         self.dataset_name, self._scene_archive.index_dir)

        logging.info("%s root: %s", self.dataset_name, self.ROOT)
        self._load_dataset()
        self.sequence_list = self._apply_split(list(self.scenes))
        self.reference_candidates_enabled = bool(
            getattr(common_conf, "reference_candidates", False)
        )
        self.reference_candidate_count = int(
            getattr(common_conf, "reference_candidate_count", 200)
        )
        self.reference_candidate_scope = str(
            getattr(common_conf, "reference_candidate_scope", "scene")
        )
        if self.reference_candidate_scope not in ("scene", "targets"):
            raise ValueError("reference_candidate_scope must be 'scene' or 'targets'")
        if self.reference_candidates_enabled and not (
            1 <= self.reference_candidate_count <= self.codebook_n_codes
        ):
            raise ValueError(
                "reference_candidate_count must be positive and no larger than "
                f"the {self.codebook_n_codes}-row codebook"
            )
        self.reference_unseen_ids = frozenset()
        self.reference_hard_negative_fraction = float(
            getattr(common_conf, "reference_hard_negative_fraction", 0.0)
        ) if split == "train" else 0.0
        if not 0.0 <= self.reference_hard_negative_fraction <= 1.0:
            raise ValueError("reference_hard_negative_fraction must lie in [0, 1]")
        self.reference_categories = None
        self.reference_hard_neighbors = None
        if self.reference_hard_negative_fraction:
            if not self.selectable_hierarchy_path:
                raise ValueError("Hard negative sampling requires selectable_hierarchy_path")
            self.reference_categories = _hierarchy_leaf_to_category(
                str(self.selectable_hierarchy_path)
            ).numpy()
            if len(self.reference_categories) != self.codebook_n_codes:
                raise ValueError("Hard-negative categories do not align with codebook rows")
            neighbors_path = getattr(common_conf, "reference_hard_neighbors_path", None)
            if neighbors_path:
                neighbors = torch.load(neighbors_path, map_location="cpu", weights_only=False)
                if neighbors.get("schema_version") != "reference_hard_neighbors_v1":
                    raise ValueError("Unsupported hard-neighbor index schema")
                self.reference_hard_neighbors = np.asarray(neighbors["neighbors"])
                if (self.reference_hard_neighbors.ndim != 2
                        or len(self.reference_hard_neighbors) != self.codebook_n_codes
                        or np.any(self.reference_hard_neighbors < -1)
                        or np.any(self.reference_hard_neighbors >= self.codebook_n_codes)):
                    raise ValueError("Hard-neighbor rows do not align with codebook")
        reference_split = getattr(common_conf, "reference_asset_split_path", None)
        if reference_split:
            from data.reference_candidates import apply_asset_split
            apply_asset_split(self, reference_split)
        logging.debug(
            "Loaded %d %s scenes; first scenes=%s",
            len(self.sequence_list),
            self.dataset_name,
            self.sequence_list[:10],
        )
        self.sequence_list_len = len(self.sequence_list)
        self.sequence_index_by_name = {
            scene_name: index for index, scene_name in enumerate(self.sequence_list)
        }
        self.dataset_len = self.sequence_list_len
        self._load_selectable_query_bank()

        logging.info("%s split: sequences=%d", self.split, self.sequence_list_len)

    def __len__(self):
        return self.dataset_len

    def _scene_directories(self):
        raise NotImplementedError("The dataset reader must define its scene directories")
