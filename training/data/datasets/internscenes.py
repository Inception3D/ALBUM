from __future__ import annotations

import glob
import os.path as osp

from .rendered_scene import RenderedSceneDataset


class InternScenesDataset(RenderedSceneDataset):

    dataset_name = "InternScenes"

    def __init__(
        self, common_conf, split="train", INTERNSCENES_DIR=None,
        min_num_images=3, train_ratio=0.9, split_seed=42,
        split_cache_file=None, scan_skip_file=None, codebook_path=None, **kwargs,
    ):
        super().__init__(
            common_conf=common_conf, split=split, root=INTERNSCENES_DIR,
            min_num_images=min_num_images, train_ratio=train_ratio, split_seed=split_seed,
            split_cache_file=split_cache_file, scan_skip_file=scan_skip_file,
            codebook_path=codebook_path, **kwargs,
        )

    def _scene_directories(self):
        directories = self._first_level_scene_directories()
        root_lower = self.ROOT.lower()
        if "matterport" in root_lower or "arkit" in root_lower:
            return [
                scene
                for group in directories
                for scene in sorted(
                    d for d in glob.glob(osp.join(group, "*")) if osp.isdir(d)
                )
            ]
        return directories
