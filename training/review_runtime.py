from __future__ import annotations

from collections.abc import Iterator, Mapping, MutableMapping
from pathlib import Path
from typing import Any
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from data.reference_candidates import candidate_collate
from train_utils.general import copy_data_to_device

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def load_config(config_name: str):
    if Path(config_name).is_file():
        from omegaconf import OmegaConf
        return OmegaConf.load(config_name)
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(config_name=config_name)


def load_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    checkpoint = torch.load(
        str(checkpoint_path),
        map_location="cpu",
        mmap=True,
        weights_only=False,
    )
    state = checkpoint.get("model", checkpoint)
    head=getattr(model,'instance_latent_decoder',None)
    if getattr(head,'layout_query_protocol','legacy_match_v1')=='canonical_rgb_xyz_direction_vit3_v1':
        from album.model.canonical64_protocol import COORDINATES
        if checkpoint.get('layout_query_protocol')!=head.layout_query_protocol or checkpoint.get('layout_coordinate_protocol')!=COORDINATES:
            raise ValueError('Checkpoint query/coordinate protocol is incompatible with normalized layout inference')
    state = {key.removeprefix("module."): value for key, value in state.items()}
    incompatible = model.load_state_dict(state, strict=strict)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "Checkpoint is not review-model compatible: "
            f"missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    return checkpoint


def build_model(
    config,
    checkpoint_path: str | Path,
    device: torch.device,
) -> torch.nn.Module:
    from album.model.forward_policy import disable_forward_memory_saving
    disable_forward_memory_saving(config.model.config)
    model = instantiate(config.model, _recursive_=False)
    load_checkpoint(model, checkpoint_path, strict=True)
    return model.to(device).eval()


def build_loss(config) -> torch.nn.Module:
    return instantiate(config.loss, _recursive_=False)


def build_split_dataset(config, split: str):
    if split not in ("train", "val"):
        raise ValueError(f"split must be train or val, got {split!r}")
    split_config = config.data[split]
    if split_config.get("_target_") == "data.mixed_libraries.FrozenPanelLoader":
        from data.mixed_libraries import FrozenPanelDataset
        return FrozenPanelDataset(split_config.panel), None
    dataset = instantiate(
        split_config.dataset,
        common_config=split_config.common_config,
        _recursive_=False,
    )
    return dataset, split_config.common_config


def iter_samples(
    dataset,
    common_config,
    *,
    start_index: int = 0,
    limit: int | None = None,
) -> Iterator[tuple[int, Mapping[str, Any]]]:
    total = len(dataset)
    stop = total if limit is None else min(total, start_index + limit)
    n_views = int(common_config.fix_img_num) if common_config is not None else None
    aspect_ratio = float(common_config.fix_aspect_ratio) if common_config is not None else None
    for index in range(start_index, stop):
        sample = dataset[index if common_config is None else (index, n_views, aspect_ratio)]
        yield index, candidate_collate([sample])


def move_batch(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return copy_data_to_device(dict(batch), device, non_blocking=False)


def forward_batch(
    model: torch.nn.Module,
    batch: Mapping[str, Any],
    *,
    teacher_force_shape: bool,
) -> dict[str, torch.Tensor]:
    head=getattr(model,'instance_latent_decoder',None)
    if getattr(head,'layout_query_protocol','legacy_match_v1')=='canonical_rgb_xyz_direction_vit3_v1':
        from album.model.canonical_layout import prepare_runtime_references
        if teacher_force_shape:raise ValueError('Canonical layout uses predicted IDs in every phase')
        if not isinstance(batch,MutableMapping):raise TypeError('Canonical evaluation needs a mutable batch for converted GT')
        prepare_runtime_references(model,batch)
    return model(
        x=batch["images"],
        **({'layout_references':batch['layout_references']} if 'layout_references' in batch else {}),
        **{key:batch[key] for key in ('reference_patch_features','reference_tail_images') if key in batch},
        gt_id=batch.get("gt_id") if teacher_force_shape else None,
        prompt_points=batch.get("prompt_points"),
        **({"prompt_views": batch["prompt_views"]}
           if batch.get("prompt_views") is not None else {}),
        **({"candidate_ids": batch["candidate_ids"]}
           if "candidate_ids" in batch else {}),
        **({"reference_features": batch["reference_features"]} if "reference_features" in batch else {}),
        **({"reference_images": batch["reference_images"]} if "reference_images" in batch else {}),
        **({"reference_image_indices": batch["reference_image_indices"]}
           if "reference_image_indices" in batch else {}),
        **({"reference_directions": batch["reference_directions"]}
           if "reference_directions" in batch else {}),
        **({"bank_ids": batch["bank_ids"]} if "bank_ids" in batch else {}),
        **{key: batch[key] for key in ("crop_source_image", "crop_source_points", "crop_source_scale") if key in batch},
    )


def scalar_values(values: Mapping[str, Any]) -> dict[str, float]:
    return {
        key: float(value.detach().cpu())
        for key, value in values.items()
        if torch.is_tensor(value) and value.numel() == 1
    }
