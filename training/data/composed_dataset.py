from __future__ import annotations

import bisect
import logging
import random
from collections.abc import Sequence
from typing import Any
import numpy as np
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import ConcatDataset, Dataset

from .augmentation import augment_scene_and_crop, get_background_augmentation, get_image_augmentation
from .datasets.factory import instantiate_scene_dataset

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


class ComposedDataset(Dataset):

    def __init__(self, dataset_configs: Sequence[Any], common_config: Any, **_: Any) -> None:
        datasets = [
            instantiate_scene_dataset(dataset_config, common_conf=common_config)
            for dataset_config in dataset_configs
        ]
        self.base_dataset = TupleConcatDataset(
            datasets,
            inside_random=bool(common_config.inside_random),
        )
        self.fixed_num_images = int(common_config.fix_img_num)
        self.fixed_aspect_ratio = float(common_config.fix_aspect_ratio)
        self.split = dataset_configs[0].split
        self.require_multi_view = bool(getattr(common_config, "require_multi_view", False))

        augs = getattr(common_config, "augs", None)
        self.image_aug = None
        if augs is not None:
            self.image_aug = get_image_augmentation(
                color_jitter=augs.get("color_jitter", None),
                gray_scale=bool(augs.get("gray_scale", False)),
                gau_blur=bool(augs.get("gau_blur", False)),
            )
            self.background_aug = get_background_augmentation(augs.get("background", None))
        else:
            self.background_aug = None
        if self.split != "train":
            self.image_aug = None
            self.background_aug = None
            logging.info("Image augmentations disabled for %s split", self.split)
        elif self.background_aug is not None:
            logging.info(
                "Background-only augmentation enabled for train: "
                "union(instance_masks) is kept unchanged and its per-view inverse is augmented"
            )

        self.crop_source_size = getattr(common_config, "crop_source_size", None)
        if self.crop_source_size and bool(self.background_aug):
            raise ValueError(
                "crop_source_size cannot be combined with background "
                "augmentation: the high-resolution crop source would not "
                "receive the same transform as the scene views"
            )

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: tuple[int, int, float]) -> dict[str, Any]:
        if not isinstance(index, tuple) or len(index) not in (3, 4):
            raise ValueError("ComposedDataset expects (sample, views, aspect_ratio[, instances])")

        sample_index, num_images, aspect_ratio = index[:3]
        if self.fixed_num_images > 0:
            num_images = self.fixed_num_images
            aspect_ratio = self.fixed_aspect_ratio
        index = (sample_index, num_images, aspect_ratio, *index[3:])
        batch = self._fetch_with_retry(index)

        sample = self.prepare_sample(batch)
        if len(index) == 4:
            sample["requested_instance_count"] = torch.tensor(index[3], dtype=torch.long)
        return sample

    def prepare_sample(self, batch: dict[str, Any]) -> dict[str, Any]:

        images = torch.from_numpy(np.stack(batch["images"]).astype(np.float32)).contiguous()
        images = images.permute(0, 3, 1, 2).to(torch.get_default_dtype()).div(255)
        instance_masks = torch.from_numpy(
            np.asarray(batch["instance_masks"], dtype=np.bool_)
        )
        if self.require_multi_view and images.shape[0] < 2:
            raise RuntimeError(
                f"Multi-view training requires at least two views, got {images.shape[0]}"
            )
        if self.fixed_num_images > 0 and images.shape[0] != self.fixed_num_images:
            raise RuntimeError(
                f"Expected {self.fixed_num_images} views, got {images.shape[0]}"
            )
        if instance_masks.ndim != 4 or instance_masks.shape[1] != images.shape[0]:
            raise RuntimeError(
                "Per-view instance masks are not aligned with images: "
                f"images={tuple(images.shape)}, masks={tuple(instance_masks.shape)}"
            )
        crop_source = None
        if "crop_source_image" in batch:
            crop_source = torch.as_tensor(
                np.asarray(batch["crop_source_image"], dtype=np.float32)
            ).permute(2, 0, 1).to(torch.get_default_dtype()).div(255)
        if self.split == "train" and self.image_aug is not None:
            images, crop_source = augment_scene_and_crop(self.image_aug, images, crop_source)
        if self.split == "train" and self.background_aug is not None:
            images = self.background_aug(images, instance_masks)
        images = TF.normalize(images, mean=_IMAGENET_MEAN, std=_IMAGENET_STD)

        instance_names = batch["instance_name"]
        if isinstance(instance_names, np.ndarray):
            instance_names = instance_names.tolist()

        crop_source_points = None
        if crop_source is not None:
            crop_source = TF.normalize(crop_source, mean=_IMAGENET_MEAN, std=_IMAGENET_STD)
            crop_source_points = torch.as_tensor(
                np.asarray(batch["crop_source_points"], dtype=np.float32)
            )

        out = {
            "seq_name": str(batch["seq_name"]),
            "ids": torch.from_numpy(batch["ids"]),
            "images": images,
            "instance_masks": instance_masks,
            "prompt_points": torch.as_tensor(
                np.asarray(batch["prompt_points"], dtype=np.float32)
            ),
            "instance_id": torch.as_tensor(batch["instance_id"], dtype=torch.long),
            "instance_name": [str(name) for name in instance_names],
            "gt_id": torch.as_tensor(batch["gt_id"], dtype=torch.long),
            "layout": torch.as_tensor(batch["layout"]),
        }
        if crop_source is not None:
            out["crop_source_image"] = crop_source
            out["crop_source_points"] = crop_source_points
            out["crop_source_scale"] = torch.as_tensor(batch["crop_source_scale"], dtype=torch.float32)
        for key in ("candidate_ids", "target_candidate_index", "target_unseen_asset",
                    "camera_w2c", "camera_intrinsics"):
            if key in batch:
                out[key] = torch.as_tensor(batch[key])
        return out

    def _fetch_with_retry(self, index: tuple[int, int, float]) -> dict[str, Any]:
        for attempt in range(1, 6):
            try:
                return self.base_dataset[index]
            except RuntimeError as exc:
                if attempt == 5:
                    raise
                logging.warning(
                    "ComposedDataset[%s] failed (%d/5): %s; resampling",
                    index,
                    attempt,
                    exc,
                )
                index = (
                    random.randint(0, max(len(self.base_dataset) - 1, 0)),
                    index[1],
                    index[2],
                    *index[3:],
                )
        raise AssertionError("unreachable")


class TupleConcatDataset(ConcatDataset):

    def __init__(self, datasets: Sequence[Dataset], *, inside_random: bool) -> None:
        super().__init__(datasets)
        self.inside_random = inside_random
        probabilities = {
            float(getattr(dataset, "hard_query_probability", 0.0) or 0.0)
            for dataset in datasets
        }
        if len(probabilities) != 1:
            raise ValueError(
                "All composed subsets must use the same hard_query_probability"
            )
        self.hard_query_probability = probabilities.pop()
        balanced_probabilities = {
            float(getattr(dataset, "asset_balanced_probability", 0.0))
            for dataset in datasets
        }
        if len(balanced_probabilities) != 1:
            raise ValueError("All subsets must use the same asset_balanced_probability")
        self.asset_balanced_probability = balanced_probabilities.pop()
        if self.asset_balanced_probability and self.hard_query_probability:
            raise ValueError("Choose either asset-balanced or legacy hard-query sampling")
        self._hard_routes_by_code: dict[int, list[tuple[int, int]]] = {}
        code_scenes: dict[int, set[tuple[int, str]]] = {}
        for dataset_index, dataset in enumerate(datasets):
            for occurrence_index, occurrence in enumerate(
                getattr(dataset, "hard_query_occurrences", [])
            ):
                code_id = int(occurrence["target_code"])
                self._hard_routes_by_code.setdefault(code_id, []).append(
                    (dataset_index, occurrence_index)
                )
                code_scenes.setdefault(code_id, set()).add(
                    (dataset_index, str(occurrence["scene"]))
                )
        self._hard_codes = sorted(self._hard_routes_by_code)
        weights = [
            1.0 / np.sqrt(float(len(code_scenes[code_id])))
            for code_id in self._hard_codes
        ]
        self._hard_cumulative_weights = np.cumsum(weights, dtype=np.float64)
        self._variable_hard_routes = {}
        if (self.hard_query_probability > 0.0 or self.asset_balanced_probability > 0.0) and not self._hard_codes:
            raise ValueError(
                "Asset-balanced/hard-query sampling enabled but no selectable occurrences were loaded"
            )

    def _sample_hard_route(self) -> tuple[int, dict]:
        draw = random.random() * float(self._hard_cumulative_weights[-1])
        code_pos = bisect.bisect_left(self._hard_cumulative_weights, draw)
        code_id = self._hard_codes[min(code_pos, len(self._hard_codes) - 1)]
        dataset_index, occurrence_index = random.choice(
            self._hard_routes_by_code[code_id]
        )
        dataset = self.datasets[dataset_index]
        return dataset_index, dataset.hard_query_occurrences[occurrence_index]

    def __getitem__(self, index: tuple[int, int, float]):
        if not isinstance(index, tuple) or len(index) not in (3, 4):
            raise ValueError("TupleConcatDataset expects (sample, views, aspect_ratio[, instances])")

        sample_index, num_images, aspect_ratio = index[:3]
        count = int(index[3]) if len(index) == 4 else None
        if count is not None and count < 1:
            raise ValueError('Instance count must be positive')
        extra = {} if count is None else {'num_instances': count}
        if self.asset_balanced_probability and random.random() < self.asset_balanced_probability:
            routes = self._hard_routes_by_code
            if count is not None:
                from .variable_instances import instance_count_index
                if count not in self._variable_hard_routes:
                    capacities = [instance_count_index(ds).occurrence_capacities() for ds in self.datasets]
                    self._variable_hard_routes[count] = {
                        code: valid for code, candidates in routes.items()
                        if (valid := [(ds, occ) for ds, occ in candidates if capacities[ds][occ] >= count])
                    }
                routes = self._variable_hard_routes[count]
            if not routes:
                raise RuntimeError(f'No asset-balanced occurrence can supply {count} instances')
            code_id = random.choice(list(routes))
            dataset_index, occurrence_index = random.choice(routes[code_id])
            dataset = self.datasets[dataset_index]
            return dataset.get_data(
                seq_index=0, img_per_seq=num_images, aspect_ratio=aspect_ratio,
                hard_occurrence=dataset.hard_query_occurrences[occurrence_index],
                **extra,
            )
        if (
            self.inside_random
            and self.hard_query_probability > 0.0
            and random.random() < self.hard_query_probability
        ):
            dataset_index, occurrence = self._sample_hard_route()
            dataset = self.datasets[dataset_index]
            return dataset.get_data(
                seq_index=0,
                img_per_seq=num_images,
                aspect_ratio=aspect_ratio,
                hard_occurrence=occurrence,
                **extra,
            )
        if self.inside_random:
            sample_index = random.randint(0, self.cumulative_sizes[-1] - 1)
        if sample_index < 0:
            if -sample_index > len(self):
                raise ValueError("absolute index exceeds dataset length")
            sample_index += len(self)

        dataset_index = bisect.bisect_right(self.cumulative_sizes, sample_index)
        previous_size = self.cumulative_sizes[dataset_index - 1] if dataset_index else 0
        local_index = sample_index - previous_size
        return self.datasets[dataset_index][(local_index, num_images, aspect_ratio, *index[3:])]
