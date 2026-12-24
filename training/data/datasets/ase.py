from __future__ import annotations

import os.path as osp

from .rendered_scene import RenderedSceneDataset


class ASEDataset(RenderedSceneDataset):

    dataset_name = "ASE"

    def __init__(
        self, common_conf, split="train", ASE_DIR=None,
        min_num_images=3, train_ratio=0.9, split_seed=42,
        split_cache_file=None, scan_skip_file=None, codebook_path=None,
        INTERNSCENES_DIR=None, **kwargs,
    ):
        if ASE_DIR is not None and INTERNSCENES_DIR is not None:
            if osp.abspath(str(ASE_DIR)) != osp.abspath(str(INTERNSCENES_DIR)):
                raise ValueError("ASE_DIR and legacy INTERNSCENES_DIR disagree")
        root = ASE_DIR if ASE_DIR is not None else INTERNSCENES_DIR
        super().__init__(
            common_conf=common_conf, split=split, root=root,
            min_num_images=min_num_images, train_ratio=train_ratio, split_seed=split_seed,
            split_cache_file=split_cache_file, scan_skip_file=scan_skip_file,
            codebook_path=codebook_path, **kwargs,
        )

    def _scene_directories(self):
        return self._first_level_scene_directories()
