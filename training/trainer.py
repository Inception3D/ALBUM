import os
import shutil

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["MKL_THREADING_LAYER"] = "GNU"
os.environ["HYDRA_FULL_ERROR"] = "1"
os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "1"

import gc
import json
import logging
import math
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import wandb
from hydra.utils import instantiate
from iopath.common.file_io import g_pathmgr

try:
    from safetensors.torch import load_file as load_safetensors_file
except ImportError:
    load_safetensors_file = None

from train_utils.checkpoint import DDPCheckpointSaver
from train_utils.distributed import get_machine_local_and_dist_rank
from train_utils.freeze import freeze_modules
from train_utils.general import (
    AverageMeter,
    DurationMeter,
    ProgressMeter,
    copy_data_to_device,
    get_resume_checkpoint,
    is_dist_avail_and_initialized,
    model_summary,
    safe_makedirs,
    set_seeds,
)
from train_utils.logging import setup_logging
from train_utils.optimizer import construct_optimizers
from train_utils.staged_training import LayoutTrainingStage, validate_staged_optimizer
from train_utils.real_scene_validation import restore_layout_best, run_real_validation
from losses.layout import get_codebook_point_bank, rot6d_to_rotmat


_SEG_VIS_COLORS = np.array(
    [
        [0, 0, 0],
        [0, 0, 255],
        [0, 255, 0],
        [255, 0, 0],
        [0, 255, 255],
        [255, 255, 0],
        [255, 0, 255],
        [128, 0, 0],
        [0, 128, 0],
        [0, 0, 128],
        [128, 128, 0],
        [128, 0, 128],
        [0, 128, 128],
        [64, 0, 0],
        [0, 64, 0],
        [0, 0, 64],
    ],
    dtype=np.uint8,
)

_ASSET_EVAL_GROUPS = ("seen", "unseen")
_ASSET_EVAL_SPECS = {
    "acc_classification": ("classification_correct_sum", "classification_count"),
    "loss_layout": ("layout_loss_sum", "layout_count"),
    "loss_layout_meshl1": ("layout_meshl1_sum", "layout_count"),
}


def _asset_eval_keys() -> list[str]:
    return sorted(
        {
            f"asset_eval_{group}_{suffix}"
            for group in _ASSET_EVAL_GROUPS
            for spec in _ASSET_EVAL_SPECS.values()
            for suffix in spec
        }
    )


def _asset_eval_summary(totals: Mapping[str, float]) -> dict[str, float]:
    summary = {}
    for group in _ASSET_EVAL_GROUPS:
        for metric, (numerator_suffix, count_suffix) in _ASSET_EVAL_SPECS.items():
            numerator = float(totals.get(f"asset_eval_{group}_{numerator_suffix}", 0.0))
            count = float(totals.get(f"asset_eval_{group}_{count_suffix}", 0.0))
            if count > 0:
                summary[f"{metric}_{group}"] = numerator / count
    return summary


def backbone_grad_enabled_for_progress(progress: float, freeze_fraction: float) -> bool:
    if not 0.0 <= freeze_fraction < 1.0:
        raise ValueError(f"backbone_freeze_fraction must be in [0, 1), got {freeze_fraction}")
    return float(progress) >= float(freeze_fraction)


def next_train_data_iter_from_progress(
    where: float,
    max_epochs: int,
    epoch: int,
    limit_train_batches: int,
    train_steps: int,
) -> int:
    if train_steps <= 0:
        return 0
    completed_position = (float(where) * max_epochs - epoch) * limit_train_batches
    next_data_iter = int(round(completed_position)) + 1
    return min(max(next_data_iter, 0), limit_train_batches)


def resume_epoch_and_data_iter_from_progress(
    where: float,
    max_epochs: int,
    epoch: int,
    limit_train_batches: int,
    train_steps: int,
) -> tuple[int, int]:
    data_iter = next_train_data_iter_from_progress(
        where,
        max_epochs,
        epoch,
        limit_train_batches,
        train_steps,
    )
    if data_iter >= limit_train_batches:
        return epoch + 1, 0
    return epoch, data_iter


def _prepare_binary_masks(mask_tensor: torch.Tensor) -> torch.Tensor | None:
    if mask_tensor.dim() == 5 and mask_tensor.shape[-1] == 1:
        mask_tensor = mask_tensor.squeeze(-1)
    if mask_tensor.dim() == 3:
        mask_tensor = mask_tensor.unsqueeze(1)
    if mask_tensor.dim() != 4:
        return None
    mask_tensor = mask_tensor.detach()
    if mask_tensor.dtype.is_floating_point:
        mask_tensor = (mask_tensor > 0.5).long()
    else:
        mask_tensor = mask_tensor.long()
    return mask_tensor


def _match_mask_views(mask_tensor: torch.Tensor, target_views: int) -> torch.Tensor | None:
    if mask_tensor.dim() < 2:
        return None
    current_views = mask_tensor.shape[1]
    if current_views == target_views:
        return mask_tensor
    if current_views == 1 and target_views > 1:
        return mask_tensor.expand(-1, target_views, -1, -1)
    if current_views > target_views:
        return mask_tensor[:, :target_views]
    return None


def _resize_masks_to_images(masks: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
    target_hw = images.shape[-2:]
    if masks.shape[-2:] == target_hw:
        return masks
    batch_size, views = masks.shape[:2]
    mask_tensor = masks.float().view(
        batch_size * views,
        1,
        masks.shape[-2],
        masks.shape[-1],
    )
    resized = F.interpolate(mask_tensor, size=target_hw, mode="nearest")
    return resized.view(batch_size, views, *target_hw).long()


def _mask_to_bgr(mask: np.ndarray) -> np.ndarray:
    palette = _SEG_VIS_COLORS
    max_class = int(mask.max()) if mask.size > 0 else 0
    if max_class >= palette.shape[0]:
        repeats = int(np.ceil((max_class + 1) / palette.shape[0]))
        palette = np.tile(palette, (repeats, 1))
    return palette[mask]


def visualize_segmentation(
    batch_per_image: int,
    seg_tensor: torch.Tensor | None,
    images: torch.Tensor | None = None,
    *,
    binary_masks: bool = False,
    compare_tensor: torch.Tensor | None = None,
    compare_is_binary: bool = True,
) -> np.ndarray | None:
    if seg_tensor is None or images is None:
        return None
    if not torch.is_tensor(seg_tensor) or not torch.is_tensor(images):
        return None
    if seg_tensor.numel() == 0 or images.numel() == 0:
        return None
    if images.dim() == 4:
        images = images.unsqueeze(1)
    if images.dim() != 5 or not binary_masks:
        return None

    masks = _prepare_binary_masks(seg_tensor)
    if masks is None or masks.shape[0] != images.shape[0]:
        return None
    masks = _match_mask_views(masks, images.shape[1])
    if masks is None:
        return None
    masks = _resize_masks_to_images(masks, images)

    compare_masks = None
    if compare_tensor is not None and compare_is_binary:
        compare_masks = _prepare_binary_masks(compare_tensor)
        if compare_masks is not None:
            if compare_masks.shape[0] != images.shape[0]:
                compare_masks = None
            else:
                compare_masks = _match_mask_views(compare_masks, masks.shape[1])
                if compare_masks is not None:
                    compare_masks = _resize_masks_to_images(compare_masks, images)

    img_np = images.detach().float().clamp(0, 1).cpu().permute(0, 1, 3, 4, 2).numpy()
    mask_np = masks.detach().long().cpu().numpy()
    comparison_np = (
        compare_masks.detach().long().cpu().numpy()
        if torch.is_tensor(compare_masks)
        else None
    )
    blended = []
    for batch_idx in range(mask_np.shape[0]):
        tiles = []
        for view_idx in range(min(mask_np.shape[1], img_np.shape[1])):
            base_rgb = (img_np[batch_idx, view_idx] * 255).astype(np.uint8)
            overlays = []
            if comparison_np is not None and view_idx < comparison_np.shape[1]:
                gt_color = _mask_to_bgr(comparison_np[batch_idx, view_idx])[..., ::-1]
                gt_overlay = cv2.addWeighted(base_rgb, 0.6, gt_color, 0.4, 0.0)
                cv2.putText(
                    gt_overlay,
                    "GT",
                    (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                overlays.append(gt_overlay)
            color_rgb = _mask_to_bgr(mask_np[batch_idx, view_idx])[..., ::-1]
            overlay = cv2.addWeighted(base_rgb, 0.6, color_rgb, 0.4, 0.0)
            if comparison_np is not None:
                cv2.putText(
                    overlay,
                    "Pred",
                    (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 215, 255),
                    2,
                    cv2.LINE_AA,
                )
            overlays.append(overlay)
            tiles.append(np.concatenate(overlays, axis=0) if len(overlays) > 1 else overlay)
        if tiles:
            blended.append(np.concatenate(tiles, axis=1) if len(tiles) > 1 else tiles[0])
    if not blended:
        return None
    return np.concatenate(blended[:batch_per_image])


class Trainer:

    EPSILON = 1e-8

    def __init__(
        self,
        *,
        data: Dict[str, Any],
        model: Dict[str, Any],
        logging: Dict[str, Any],
        checkpoint: Dict[str, Any],
        max_epochs: int,
        mode: str = "train",
        device: str = "cuda",
        seed_value: int = 123,
        val_epoch_freq: int = 1,
        val_step_freq: int = 0,
        val_on_start: bool = False,
        val_on_start_data_epoch: Optional[int] = None,
        distributed: Dict[str, bool] = None,
        cuda: Dict[str, bool] = None,
        limit_train_batches: Optional[int] = None,
        limit_val_batches: Optional[int] = None,
        max_train_steps: Optional[int] = None,
        gradient_accumulation_steps: int = 1,
        layout_train_conditioning: str = "gt",
        real_validation: Optional[Dict[str, Any]] = None,
        reference_appearance_mixture: Optional[Dict[str, Any]] = None,
        optim: Optional[Dict[str, Any]] = None,
        loss: Optional[Dict[str, Any]] = None,
        env_variables: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        self._setup_env_variables(env_variables)
        self._setup_timers()

        self.data_conf = data
        from album.model.forward_policy import disable_forward_memory_saving
        disable_forward_memory_saving(model.config)
        self.model_conf = model
        self.loss_conf = loss
        if not float(loss.get("layout", {}).get("weight", 1.0)) > 0:
            raise ValueError("Layout loss weight must be positive")
        if not model.config.get("enable_layout", True):
            raise ValueError("Full layout forward must remain enabled")
        self.logging_conf = logging
        self.checkpoint_conf = checkpoint
        self.real_validation_conf = real_validation
        self.reference_appearance_mixture_conf = reference_appearance_mixture
        self.optim_conf = optim
        if layout_train_conditioning not in ("gt", "predicted"):
            raise ValueError("layout_train_conditioning must be 'gt' or 'predicted'")
        self.layout_train_conditioning = layout_train_conditioning

        self.max_epochs = max_epochs
        self.mode = mode
        self.val_epoch_freq = val_epoch_freq
        self.val_step_freq = max(int(val_step_freq or 0), 0)
        self.val_on_start = bool(val_on_start)
        self.val_on_start_data_epoch = (
            None if val_on_start_data_epoch is None else int(val_on_start_data_epoch)
        )
        self._last_val_train_step = None
        self.limit_train_batches = limit_train_batches
        self.limit_val_batches = limit_val_batches
        self.max_train_steps = (
            None if max_train_steps is None else int(max_train_steps)
        )
        if self.max_train_steps is not None and self.max_train_steps <= 0:
            raise ValueError("max_train_steps must be positive when configured")
        self.layout_training_stage = LayoutTrainingStage.from_config(
            (optim or {}).get("staged_training"), self.max_train_steps,
        )
        self._last_layout_grad_enabled = None
        if self.layout_training_stage is not None:
            if model.config.get("layout_conditioning_mode") != "click_match":
                raise ValueError("Staged layout is supported only for the clean click_match head")
            if not distributed.find_unused_parameters:
                raise ValueError("Staged layout requires DDP find_unused_parameters=True")
        self.gradient_accumulation_steps = int(gradient_accumulation_steps)
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be positive")
        self.seed_value = seed_value

        self.where = 0.0
        self._resume_where = None
        self.backbone_freeze_fraction = float(
            getattr(self.optim_conf, "backbone_freeze_fraction", 0.0) or 0.0
        )
        backbone_grad_enabled_for_progress(0.0, self.backbone_freeze_fraction)
        self._last_backbone_grad_enabled = None

        self._setup_device(device)
        self._setup_torch_dist_and_backend(cuda, distributed)

        safe_makedirs(self.logging_conf.log_dir)
        setup_logging(
            __name__,
            output_dir=self.logging_conf.log_dir,
            rank=self.rank,
            log_level_primary=self.logging_conf.log_level_primary,
            log_level_secondary=self.logging_conf.log_level_secondary,
            all_ranks=self.logging_conf.all_ranks,
        )
        set_seeds(seed_value, self.max_epochs, self.distributed_rank)
        self._backup_core_code_once()

        assert (
            is_dist_avail_and_initialized()
        ), "Torch distributed needs to be initialized before calling the trainer."

        self._setup_components()
        self._setup_dataloaders()

        self.model.to(self.device)
        self.time_elapsed_meter = DurationMeter("Time Elapsed", self.device, ":.4f")

        if self.mode != "val":
            self.optims = construct_optimizers(self.model, self.optim_conf)
            if self.layout_training_stage is not None:
                validate_staged_optimizer(self.model, self.optims, self.layout_training_stage)

        if self.checkpoint_conf.resume_checkpoint_path is not None:
            self._load_resuming_checkpoint(self.checkpoint_conf.resume_checkpoint_path)
        else:
            ckpt_path = get_resume_checkpoint(self.checkpoint_conf.save_dir)
            if ckpt_path is not None:
                self._load_resuming_checkpoint(ckpt_path)

        self._setup_ddp_distributed_training(distributed, device)

        dist.barrier()

    def _set_backbone_grad_for_progress(self, progress: float) -> None:
        enabled = backbone_grad_enabled_for_progress(
            progress,
            self.backbone_freeze_fraction,
        )
        model = (
            self.model.module
            if isinstance(self.model, nn.parallel.DistributedDataParallel)
            else self.model
        )
        setter = getattr(model, "set_backbone_grad_enabled", None)
        if setter is None:
            raise AttributeError("Training model must implement set_backbone_grad_enabled(enabled)")
        setter(enabled)
        enabled = bool(getattr(model, 'backbone_grad_enabled', enabled))
        if enabled != self._last_backbone_grad_enabled:
            logging.info(
                "DA3 backbone gradients %s at training progress %.6f (freeze_fraction=%.6f)",
                "enabled" if enabled else "disabled",
                progress,
                self.backbone_freeze_fraction,
            )
            self._last_backbone_grad_enabled = enabled

    def _set_layout_training_stage(self) -> None:
        stage = getattr(self, "layout_training_stage", None)
        if stage is None:
            return
        step = int(self.steps["train"])
        enabled = stage.layout_enabled(step)
        model = self.model.module if isinstance(self.model, nn.parallel.DistributedDataParallel) else self.model
        model.instance_latent_decoder.layout_grad_enabled = enabled
        if enabled != self._last_layout_grad_enabled:
            logging.info(
                "Training stage=%s at completed_steps=%d; layout gradients=%s, effective layout weight=%g",
                "joint" if enabled else "classification_only", step, enabled,
                float(self.loss_conf.layout.weight) if enabled else 0.0,
            )
            self._last_layout_grad_enabled = enabled

    def _layout_conditioning_ids(self, batch, phase):
        if phase == "train" and getattr(self, "layout_train_conditioning", "gt") == "gt":
            return batch.get("gt_id")
        return None

    def _compute_loss(self, predictions, batch, phase):
        stage = getattr(self, "layout_training_stage", None)
        if stage is not None and phase == "train":
            return self.loss(predictions, batch, layout_weight_scale=float(stage.layout_enabled(self.steps["train"])))
        return self.loss(predictions, batch)

    def _optimizer_scheduler_progress(self):
        step_span = getattr(getattr(self, 'optim_conf', None), 'scheduler_step_span', None)
        if step_span is not None:
            if float(step_span) <= 0:
                raise ValueError('scheduler_step_span must be positive')
            return min(max(int(self.steps['train']) - 1, 0) / float(step_span), 1.0)
        stage = getattr(self, "layout_training_stage", None)
        if stage is not None:
            return min(max(int(self.steps["train"]) - 1, 0) / stage.total_steps, 1.0)
        return self.where

    def _setup_timers(self):
        self.start_time = time.time()
        self.ckpt_time_elapsed = 0

    def _backup_core_code_once(self) -> None:
        if self.distributed_rank != 0:
            return
        if not bool(getattr(self.checkpoint_conf, "save_code_snapshot", False)):
            return

        repo_root = Path(__file__).resolve().parents[1]
        checkpoint_dir = Path(str(self.checkpoint_conf.save_dir))
        experiment_dir = checkpoint_dir.parent
        snapshot_dir_conf = getattr(self.checkpoint_conf, "code_snapshot_dir", None)
        if snapshot_dir_conf:
            snapshot_dir = Path(str(snapshot_dir_conf))
            if not snapshot_dir.is_absolute():
                snapshot_dir = experiment_dir / snapshot_dir
        else:
            snapshot_dir = experiment_dir / "code_snapshot"

        if snapshot_dir.exists():
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            snapshot_dir = snapshot_dir.with_name(f"{snapshot_dir.name}_{timestamp}")
            logging.info(
                f"Code snapshot already exists; writing a new snapshot to {snapshot_dir}."
            )

        ignore_dirs = {
            "__pycache__",
            ".git",
            ".mypy_cache",
            ".pytest_cache",
            ".ruff_cache",
            "logs",
            "wandb",
            "codebooks",
            "subset100",
        }
        ignore_suffixes = {
            ".bak",
            ".ckpt",
            ".log",
            ".pid",
            ".pt",
            ".pth",
            ".pyc",
            ".pyo",
            ".safetensors",
        }

        def ignore_core_outputs(dir_path: str, names: list[str]) -> set[str]:
            ignored = set()
            for name in names:
                path = Path(dir_path) / name
                if name in ignore_dirs or name.startswith(".nfs"):
                    ignored.add(name)
                elif path.is_file() and path.suffix in ignore_suffixes:
                    ignored.add(name)
            return ignored

        safe_makedirs(str(snapshot_dir))
        for dirname in ("training", "src"):
            src_dir = repo_root / dirname
            if src_dir.exists():
                shutil.copytree(
                    src_dir,
                    snapshot_dir / dirname,
                    ignore=ignore_core_outputs,
                    symlinks=True,
                )
        for filename in ("pyproject.toml", "README.md"):
            src_file = repo_root / filename
            if src_file.exists():
                shutil.copy2(src_file, snapshot_dir / filename)

        manifest = {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
            "repo_root": str(repo_root),
            "checkpoint_dir": str(checkpoint_dir),
            "snapshot_dir": str(snapshot_dir),
        }
        with open(snapshot_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)
        logging.info(f"Backed up core code snapshot to {snapshot_dir}.")

    def _setup_env_variables(self, env_variables_conf: Optional[Dict[str, Any]]) -> None:
        if env_variables_conf:
            for variable_name, value in env_variables_conf.items():
                os.environ[variable_name] = value
        logging.info(f"Environment:\n{json.dumps(dict(os.environ), sort_keys=True, indent=2)}")

    def _setup_torch_dist_and_backend(self, cuda_conf: Dict, distributed_conf: Dict) -> None:
        if torch.cuda.is_available():
            torch.backends.cudnn.deterministic = cuda_conf.cudnn_deterministic
            torch.backends.cudnn.benchmark = cuda_conf.cudnn_benchmark
            torch.backends.cuda.matmul.allow_tf32 = cuda_conf.allow_tf32
            torch.backends.cudnn.allow_tf32 = cuda_conf.allow_tf32

        dist.init_process_group(
            backend=distributed_conf.backend,
            timeout=timedelta(minutes=distributed_conf.timeout_mins),
        )
        self.rank = dist.get_rank()

    def _load_resuming_checkpoint(self, ckpt_path: str):
        logging.info(f"Resuming training from {ckpt_path} (rank {self.rank})")

        _, ext = os.path.splitext(ckpt_path)
        ext = ext.lower()

        if ext == ".safetensors":
            if load_safetensors_file is None:
                raise RuntimeError(
                    "Cannot resume from a .safetensors file because safetensors is not installed."
                )
            checkpoint = {"model": load_safetensors_file(ckpt_path)}
            if self.rank == 0:
                logging.warning(
                    "Loaded model weights from safetensors only; optimizer and "
                    "scaler state are unavailable."
                )
        else:
            with g_pathmgr.open(ckpt_path, "rb") as f:
                checkpoint = torch.load(f, map_location="cpu")

        model_state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
        checkpoint_model_keys = list(model_state_dict.keys())

        if all(key.startswith("model.") for key in checkpoint_model_keys):
            model_state_dict = {
                key[len("model.") :]: value for key, value in model_state_dict.items()
            }
            checkpoint_model_keys = list(model_state_dict.keys())
            if self.rank == 0:
                logging.info("Stripped 'model.' prefix from checkpoint state dict keys.")

        own_state = self.model.state_dict()
        dropped_shape_mismatch = []
        for key in list(model_state_dict.keys()):
            if key in own_state and model_state_dict[key].shape != own_state[key].shape:
                dropped_shape_mismatch.append(
                    f"{key} ckpt={tuple(model_state_dict[key].shape)} "
                    f"model={tuple(own_state[key].shape)}"
                )
                del model_state_dict[key]
        if dropped_shape_mismatch and self.rank == 0:
            logging.info(
                f"Dropped {len(dropped_shape_mismatch)} shape-mismatched keys from "
                f"checkpoint (will be re-initialized): {dropped_shape_mismatch}"
            )

        missing, unexpected = self.model.load_state_dict(
            model_state_dict, strict=self.checkpoint_conf.strict
        )
        if self.rank == 0:
            logging.info(
                "Model state loaded. Missing keys: %s. Unexpected keys: %s.",
                missing or "None",
                unexpected or "None",
            )

        if getattr(self.checkpoint_conf, "resume_model_only", False):
            if self.rank == 0:
                logging.info(
                    "resume_model_only=True: loaded model weights only; "
                    "skipping optimizer/scaler/progress state."
                )
            return

        stage = getattr(self, "layout_training_stage", None)
        expected_stage = None if stage is None else stage.checkpoint_state()
        if checkpoint.get("staged_training") != expected_stage:
            raise ValueError("Checkpoint and configured training stages differ; cannot silently change a resume")
        expected_query=getattr(getattr(self,'model_conf',None),'config',{}).get('layout_query_protocol','legacy_match_v1')
        if checkpoint.get('layout_query_protocol','legacy_match_v1')!=expected_query:
            raise ValueError('Checkpoint layout query protocol differs; use fresh pretrained initialization')
        if expected_query=='canonical_rgb_xyz_direction_vit3_v1':
            from album.model.canonical64_protocol import COORDINATES
            if checkpoint.get('layout_coordinate_protocol')!=COORDINATES:
                raise ValueError('Checkpoint normalized layout coordinate protocol differs')
            active=self.data_conf.train.dataset.get('active_banks')
            ckpt_active=checkpoint.get('canonical_active_banks')
            if active is not None and ckpt_active is not None and ckpt_active!=list(active):
                raise ValueError('Checkpoint library stage differs; explicitly map the stage boundary')
            expected_asset=self.model_conf.config.get('canonical_layout_asset_conditioning','predicted_v1')
            if checkpoint.get('layout_asset_conditioning_protocol','predicted_v1')!=expected_asset:
                raise ValueError('Checkpoint layout asset conditioning protocol differs; explicitly migrate metadata')
        if checkpoint.get("layout_train_conditioning", "gt") != getattr(self, "layout_train_conditioning", "gt"):
            raise ValueError("Checkpoint and configured layout conditioning differ; start a new experiment instead")

        if "optimizer" in checkpoint and getattr(self, "optims", None):
            logging.info(f"Loading optimizer state dict (rank {self.rank})")
            optimizer_state = checkpoint["optimizer"]

            if isinstance(optimizer_state, list):
                if len(optimizer_state) != len(self.optims):
                    raise ValueError(
                        f"Mismatch between checkpoint optimizers ({len(optimizer_state)}) "
                        f"and configured optimizers ({len(self.optims)})."
                    )
                for optim_wrapper, state in zip(self.optims, optimizer_state):
                    optim_wrapper.optimizer.load_state_dict(state)
            else:
                if len(self.optims) != 1:
                    raise ValueError(
                        "Checkpoint contains a single optimizer state, but "
                        f"{len(self.optims)} optimizers are configured."
                    )
                self.optims[0].optimizer.load_state_dict(optimizer_state)

        if "scheduler" in checkpoint and getattr(self, "optims", None):
            self._load_scheduler_state(checkpoint["scheduler"])

        if "epoch" in checkpoint:
            self.epoch = checkpoint["epoch"]
        elif "prev_epoch" in checkpoint:
            self.epoch = int(checkpoint["prev_epoch"])
        self.steps = checkpoint["steps"] if "steps" in checkpoint else {"train": 0, "val": 0}
        if "where" in checkpoint:
            self.where = float(checkpoint["where"])
            self._resume_where = self.where
            if self.limit_train_batches is not None:
                resume_epoch, resume_data_iter = resume_epoch_and_data_iter_from_progress(
                    self._resume_where,
                    self.max_epochs,
                    int(self.epoch),
                    int(self.limit_train_batches),
                    int(self.steps.get("train", 0)),
                )
                if resume_epoch != self.epoch:
                    logging.info(
                        "Checkpoint completed epoch %d; resuming at epoch %d batch 0",
                        self.epoch,
                        resume_epoch,
                    )
                    self.epoch = resume_epoch
                    self._resume_where = None
        self.ckpt_time_elapsed = checkpoint.get("time_elapsed", 0)
        self.best_val_acc = float(checkpoint.get("best_val_acc", self.best_val_acc))
        self.best_val_layout_score = restore_layout_best(
            checkpoint, str(self.checkpoint_conf.get("best_layout_metric", "loss_layout"))
        )
        self.best_real_layout = checkpoint.get("best_real_layout")

        if self.optim_conf.amp.enabled and "scaler" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler"])

    def _scheduler_state_dict(self) -> list[Any]:
        states: list[Any] = []
        for optim_wrapper in getattr(self, "optims", []) or []:
            schedulers = getattr(optim_wrapper, "schedulers", None)
            if schedulers is None:
                states.append(None)
                continue

            wrapper_state = []
            for sched_map in schedulers:
                sched_map_state = {}
                for option, scheduler in sched_map.items():
                    state_dict = getattr(scheduler, "state_dict", None)
                    if state_dict is not None:
                        sched_map_state[option] = state_dict()
                wrapper_state.append(sched_map_state)
            states.append(wrapper_state)
        return states

    def _load_scheduler_state(self, scheduler_state: Any) -> None:
        if not getattr(self, "optims", None):
            return

        if not isinstance(scheduler_state, list):
            if len(self.optims) != 1:
                logging.warning(
                    "Checkpoint has a single scheduler state, but multiple optimizers "
                    "are configured."
                )
                return
            scheduler_state = [scheduler_state]

        if len(scheduler_state) != len(self.optims):
            logging.warning(
                "Skipping scheduler state load: checkpoint has %s entries but config "
                "has %s optimizers.",
                len(scheduler_state),
                len(self.optims),
            )
            return

        for optim_wrapper, wrapper_state in zip(self.optims, scheduler_state):
            schedulers = getattr(optim_wrapper, "schedulers", None)
            if schedulers is None or wrapper_state is None:
                continue
            if len(wrapper_state) != len(schedulers):
                logging.warning(
                    "Skipping one optimizer scheduler state: checkpoint has %s param "
                    "groups but config has %s.",
                    len(wrapper_state),
                    len(schedulers),
                )
                continue
            for sched_map, sched_map_state in zip(schedulers, wrapper_state):
                if not isinstance(sched_map_state, Mapping):
                    continue
                for option, scheduler in sched_map.items():
                    state = sched_map_state.get(option)
                    load_state_dict = getattr(scheduler, "load_state_dict", None)
                    if state is not None and load_state_dict is not None:
                        load_state_dict(state)

    def _setup_device(self, device: str):
        self.local_rank, self.distributed_rank = get_machine_local_and_dist_rank()
        if device == "cuda":
            self.device = torch.device("cuda", self.local_rank)
            torch.cuda.set_device(self.local_rank)
        elif device == "cpu":
            self.device = torch.device("cpu")
        else:
            raise ValueError(f"Unsupported device: {device}")

    def _setup_components(self):
        logging.info("Setting up components: Model, Loss, Logger, etc.")
        self.epoch = 0
        self.steps = {"train": 0, "val": 0}
        self.best_val_acc = -1.0
        self.best_val_layout_score = float("inf")
        self.best_real_layout = None

        self.wandb_writer = instantiate(self.logging_conf.wandb_writer, _recursive_=False)
        self.model = instantiate(self.model_conf, _recursive_=False)
        self.loss = instantiate(self.loss_conf, _recursive_=False)
        self.gradient_clipper = instantiate(self.optim_conf.gradient_clip)
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.optim_conf.amp.enabled,
        )

        if getattr(self.optim_conf, "frozen_module_names", None):
            logging.info(
                "[Start] Freezing modules %s on rank %s",
                self.optim_conf.frozen_module_names,
                self.distributed_rank,
            )
            self.model = freeze_modules(
                self.model,
                patterns=self.optim_conf.frozen_module_names,
            )
            logging.info(
                "[Done] Freezing modules %s on rank %s",
                self.optim_conf.frozen_module_names,
                self.distributed_rank,
            )

        if self.rank == 0:
            model_summary_path = os.path.join(self.logging_conf.log_dir, "model.txt")
            model_summary(self.model, log_file=model_summary_path)
            logging.info(f"Model summary saved to {model_summary_path}")

        logging.info("Successfully initialized training components.")

    def _setup_dataloaders(self):
        self.train_dataset = None
        self.val_dataset = None

        if self.mode in ["train", "val"]:
            self.val_dataset = instantiate(self.data_conf.get("val", None), _recursive_=False)
            if self.val_dataset is not None:
                self.val_dataset.seed = self.seed_value

        if self.mode in ["train"]:
            self.train_dataset = instantiate(self.data_conf.train, _recursive_=False)
            self.train_dataset.seed = self.seed_value

    def _setup_ddp_distributed_training(self, distributed_conf: Dict, device: str):
        assert isinstance(self.model, torch.nn.Module)

        ddp_options = dict(
            find_unused_parameters=distributed_conf.find_unused_parameters,
            gradient_as_bucket_view=distributed_conf.gradient_as_bucket_view,
            bucket_cap_mb=distributed_conf.bucket_cap_mb,
            broadcast_buffers=distributed_conf.broadcast_buffers,
        )

        self.model = nn.parallel.DistributedDataParallel(
            self.model,
            device_ids=[self.local_rank] if device == "cuda" else [],
            **ddp_options,
        )

    def save_checkpoint(self, epoch: int, checkpoint_names: Optional[List[str]] = None):
        checkpoint_folder = self.checkpoint_conf.save_dir
        safe_makedirs(checkpoint_folder)
        if checkpoint_names is None:
            save_latest = bool(getattr(self.checkpoint_conf, "save_latest", True))
            checkpoint_names = ["checkpoint"] if save_latest else []
            if (
                self.checkpoint_conf.save_freq > 0
                and int(epoch) % self.checkpoint_conf.save_freq == 0
                and (int(epoch) > 0 or self.checkpoint_conf.save_freq == 1)
            ):
                checkpoint_names.append(f"checkpoint_{int(epoch)}")
            if not checkpoint_names:
                return

        checkpoint_content = {
            "prev_epoch": epoch,
            "steps": self.steps,
            "time_elapsed": self.time_elapsed_meter.val,
            "best_val_acc": self.best_val_acc,
            "best_val_layout_score": self.best_val_layout_score,
            "best_val_layout_metric": str(self.checkpoint_conf.get("best_layout_metric", "loss_layout")),
            "best_real_layout": self.best_real_layout,
            "where": self.where,
            "layout_train_conditioning": getattr(self, "layout_train_conditioning", "gt"),
        }
        checkpoint_content['layout_query_protocol']=getattr(getattr(self,'model_conf',None),'config',{}).get('layout_query_protocol','legacy_match_v1')
        if checkpoint_content['layout_query_protocol']=='canonical_rgb_xyz_direction_vit3_v1':
            from album.model.canonical64_protocol import COORDINATES
            checkpoint_content['layout_coordinate_protocol']=COORDINATES
            checkpoint_content['layout_asset_conditioning_protocol']=self.model_conf.config.get('canonical_layout_asset_conditioning','predicted_v1')
            active=self.data_conf.train.dataset.get('active_banks')
            if active is not None:checkpoint_content['canonical_active_banks']=list(active)
        stage = getattr(self, "layout_training_stage", None)
        if stage is not None:
            checkpoint_content["staged_training"] = stage.checkpoint_state()

        if getattr(self, "optims", None):
            checkpoint_content["optimizer"] = [
                optim.optimizer.state_dict() for optim in self.optims
            ]
            checkpoint_content["scheduler"] = self._scheduler_state_dict()
            if len(self.optims) == 1:
                checkpoint_content["optimizer"] = checkpoint_content["optimizer"][0]
        if self.optim_conf.amp.enabled:
            checkpoint_content["scaler"] = self.scaler.state_dict()

        saver = DDPCheckpointSaver(
            checkpoint_folder,
            checkpoint_names=checkpoint_names,
            rank=self.distributed_rank,
            epoch=epoch,
        )

        model = self.model
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            model = model.module

        saver.save_checkpoint(
            model=model,
            ema_models=None,
            skip_saving_parameters=[],
            **checkpoint_content,
        )

    def _save_validation_checkpoint(self, train_step: int) -> None:
        if not bool(getattr(self.checkpoint_conf, "save_val_checkpoints", False)):
            return

        prefix = str(getattr(self.checkpoint_conf, "val_checkpoint_prefix", "val_step"))
        ckpt_name = f"{prefix}_{int(train_step):08d}"
        self.save_checkpoint(self.epoch, checkpoint_names=[ckpt_name])
        self._prune_validation_checkpoints(prefix)

    def _prune_validation_checkpoints(self, prefix: str) -> None:
        if self.rank != 0:
            return
        keep_last = int(getattr(self.checkpoint_conf, "val_checkpoint_keep_last", 5))
        if keep_last <= 0:
            return

        checkpoint_dir = Path(str(self.checkpoint_conf.save_dir))
        checkpoints = []
        for path in checkpoint_dir.glob(f"{prefix}_*.pt"):
            step_text = path.stem[len(prefix) + 1 :]
            try:
                step = int(step_text)
            except ValueError:
                step = -1
            checkpoints.append((step, path.stat().st_mtime, path))

        checkpoints.sort(key=lambda item: (item[0], item[1], item[2].name))
        for _, _, path in checkpoints[:-keep_last]:
            try:
                path.unlink()
                backup = path.with_suffix(path.suffix + ".bak")
                if backup.exists():
                    backup.unlink()
                shutil.rmtree(self._checkpoint_assets_dir(path.stem), ignore_errors=True)
                logging.info("Pruned old validation checkpoint %s", path)
            except OSError as exc:
                logging.warning("Failed to prune old validation checkpoint %s: %s", path, exc)

    def _get_scalar_log_keys(self, phase: str) -> List[str]:
        if self.logging_conf.scalar_keys_to_log:
            return self.logging_conf.scalar_keys_to_log[phase].keys_to_log
        return []

    def _batch_iterator(self, loader):
        iterator = iter(loader)
        model = self.model.module if hasattr(self.model, "module") else self.model
        head = getattr(model, "instance_latent_decoder", None)
        bank = getattr(head, "reference_bank", None)
        if bank is None:
            return iterator
        cache_path = getattr(model, 'reference_patch_cache', None)
        if cache_path:
            if getattr(self, '_frozen_reference_bank', None) is None:
                from album.model.frozen_reference_cache import FrozenReferencePatchBank
                self._frozen_reference_bank = FrozenReferencePatchBank(
                    bank, cache_path, model.reference_encoder,
                    amp_dtype=self.optim_conf.amp.amp_dtype if self.optim_conf.amp.enabled else 'float32',
                    allow_tf32=torch.backends.cuda.matmul.allow_tf32)
                logging.info('Frozen reference patch cache validated: %s', cache_path)
            bank = self._frozen_reference_bank
        mixture = getattr(self, 'reference_appearance_mixture_conf', None)
        if mixture and mixture.get('enabled', True) and model.training:
            if not cache_path:
                raise ValueError('Reference appearance mixing requires a frozen DINO patch cache')
            if getattr(self, '_mixed_reference_bank', None) is None:
                from album.model.bank_routing import ReferenceBankRouter
                from album.model.frozen_reference_cache import FrozenReferencePatchBank
                from album.model.mixed_reference_cache import MixedFrozenReferencePatchBank
                original = next(iter(bank.banks.values()))
                white_source = ReferenceBankRouter(dict(mixture['white_bank_paths']),
                    image_input=True, views=bank.views, spatial_grid=original.spatial_grid)
                white = FrozenReferencePatchBank(white_source, mixture['white_patch_cache'],
                    model.reference_encoder,
                    amp_dtype=self.optim_conf.amp.amp_dtype if self.optim_conf.amp.enabled else 'float32',
                    allow_tf32=torch.backends.cuda.matmul.allow_tf32)
                self._mixed_reference_bank = MixedFrozenReferencePatchBank(bank, white,
                    white_probability=float(mixture.get('white_probability', 0.5)),
                    audit_path=Path(self.logging_conf.log_dir) / f'reference_mix_rank{self.distributed_rank}.json')
                logging.info('Reference appearance mixing: white probability=%s per scene/candidate; '
                    'three views share appearance; evaluation=RGB; cache=%s',
                    self._mixed_reference_bank.white_probability, mixture['white_patch_cache'])
            bank = self._mixed_reference_bank
        from data.reference_prefetch import ReferencePrefetchIterator
        dtype = (
            getattr(torch, self.optim_conf.amp.amp_dtype)
            if self.optim_conf.amp.enabled else torch.float32
        )
        lookahead = int(getattr(self.data_conf.train, 'reference_prefetch_batches', 1)) if model.training else 1
        logging.info(
            "Reference CPU prefetch: lookahead=%d, host buffers=%d; variants=%d, views=%s, mode=%s",
            lookahead, lookahead + 1, bank.variants, getattr(bank, "views", None) or "single",
            "train-random" if model.training else "eval-canonical",
        )
        layout_cache=None
        if getattr(head,'layout_query_protocol','legacy_match_v1')=='canonical_rgb_xyz_direction_vit3_v1':
            from album.model.canonical_layout import CanonicalLayoutCache
            layout_cache=CanonicalLayoutCache(head.canonical_layout_cache)
            layout_cache.validate_reference_bank(head.reference_bank)
        return ReferencePrefetchIterator(
            iterator, bank, device=self.device, dtype=dtype, training=model.training, lookahead=lookahead, layout_cache=layout_cache,
            direction_bank=head.reference_bank if layout_cache is not None else None,
            layout_asset_conditioning=getattr(head,'canonical_layout_asset_conditioning','predicted_v1'),
        )

    def _shutdown_dataloader_iterator(self, loader_iter) -> None:
        shutdown_workers = getattr(loader_iter, "_shutdown_workers", None)
        if shutdown_workers is None:
            return
        try:
            shutdown_workers()
        except Exception as exc:
            logging.warning(f"Failed to shutdown dataloader workers cleanly: {exc}")

    def _shutdown_dataloader(self, dataloader) -> None:
        iterator = getattr(dataloader, "_iterator", None)
        if iterator is not None:
            self._shutdown_dataloader_iterator(iterator)
            try:
                dataloader._iterator = None
            except Exception:
                pass

    def run(self):
        assert self.mode in ["train", "val"], f"Invalid mode: {self.mode}"
        if self.mode == "train":
            self.run_train()
            if self._last_val_train_step != int(self.steps.get("train", 0)):
                self.run_val()
        elif self.mode == "val":
            self.run_val()
        else:
            raise ValueError(f"Invalid mode: {self.mode}")

    def run_train(self):
        if self.val_on_start and self.val_dataset is not None:
            self.run_val(data_epoch=self.val_on_start_data_epoch)

        while self.epoch < self.max_epochs:
            set_seeds(self.seed_value + self.epoch * 100, self.max_epochs, self.distributed_rank)

            data_epoch = int(self.epoch)
            if not getattr(self.train_dataset, "synchronize_epoch_across_ranks", False):
                data_epoch += self.distributed_rank
            dataloader = self.train_dataset.get_loader(epoch=data_epoch)
            try:
                epoch_completed = self.train_epoch(dataloader)
                self.save_checkpoint(self.epoch)
            finally:
                self._shutdown_dataloader(dataloader)
                del dataloader
            if not epoch_completed:
                logging.info(
                    "Stopped training at configured max_train_steps=%d",
                    self.max_train_steps,
                )
                return
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            if (
                self.val_dataset is not None
                and self.val_epoch_freq > 0
                and self.epoch % self.val_epoch_freq == 0
                and self.epoch < self.max_epochs - 1
            ):
                self.run_val()

            self.epoch += 1

        self.epoch -= 1

    def run_val(self, data_epoch: Optional[int] = None):
        if not self.val_dataset:
            logging.info("No validation dataset configured. Skipping validation.")
            return

        if data_epoch is None:
            data_epoch = self.epoch
        dataloader = self.val_dataset.get_loader(
            epoch=int(data_epoch + self.distributed_rank)
        )
        try:
            self.val_epoch(dataloader)
            self._last_val_train_step = int(self.steps.get("train", 0))
        finally:
            self._shutdown_dataloader(dataloader)
            del dataloader
        run_real_validation(self)
        self._save_validation_checkpoint(int(self.steps.get("train", 0)))
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    @torch.no_grad()
    def val_epoch(self, val_loader):
        batch_time = AverageMeter("Batch Time", self.device, ":.4f")
        data_time = AverageMeter("Data Time", self.device, ":.4f")
        mem = AverageMeter("Mem (GB)", self.device, ":.4f")
        phase = "val"

        loss_names = self._get_scalar_log_keys(phase)
        loss_names = [f"Loss/{phase}_{name}" for name in loss_names]
        loss_meters = {name: AverageMeter(name, self.device, ":.4f") for name in loss_names}
        asset_eval_keys = _asset_eval_keys()
        asset_eval_totals = {key: 0.0 for key in asset_eval_keys}

        progress = ProgressMeter(
            num_batches=len(val_loader),
            meters=[
                batch_time,
                data_time,
                mem,
                self.time_elapsed_meter,
                *loss_meters.values(),
            ],
            real_meters={},
            prefix="Val Epoch: [{}]".format(self.epoch),
        )

        self.model.eval()
        eval_model = (
            self.model.module
            if isinstance(self.model, nn.parallel.DistributedDataParallel)
            else self.model
        )
        end = time.time()

        iters_per_epoch = len(val_loader)
        limit_val_batches = (
            iters_per_epoch if self.limit_val_batches is None else self.limit_val_batches
        )

        self._val_pass_idx = getattr(self, "_val_pass_idx", -1) + 1
        n_viz = 1
        n_batches = max(1, limit_val_batches)
        base = (self._val_pass_idx * n_viz) % n_batches
        self._viz_slots = {
            (base + offset) % n_batches: offset
            for offset in range(min(n_viz, n_batches))
        }
        self._viz_step = int(self.steps.get("train", 0))

        loader_iter = self._batch_iterator(val_loader)
        try:
            for data_iter in range(limit_val_batches):
                try:
                    batch = next(loader_iter)
                except StopIteration:
                    break
                self._cur_data_iter = data_iter
                data_time.update(time.time() - end)
                batch = copy_data_to_device(batch, self.device, non_blocking=True)

                amp_type = self.optim_conf.amp.amp_dtype
                assert amp_type in ["bfloat16", "float16"], f"Invalid Amp type: {amp_type}"
                if amp_type == "bfloat16":
                    amp_type = torch.bfloat16
                else:
                    amp_type = torch.float16

                with torch.no_grad():
                    with torch.cuda.amp.autocast(
                        enabled=self.optim_conf.amp.enabled,
                        dtype=amp_type,
                    ):
                        loss_dict = self._step(batch, eval_model, phase, loss_meters)
                for key in asset_eval_keys:
                    value = loss_dict.get(key)
                    if value is not None:
                        asset_eval_totals[key] += float(
                            value.detach().item() if torch.is_tensor(value) else value
                        )

                batch_time.update(time.time() - end)
                end = time.time()

                self.time_elapsed_meter.update(
                    time.time() - self.start_time + self.ckpt_time_elapsed
                )

                if torch.cuda.is_available():
                    mem.update(torch.cuda.max_memory_allocated() // 1e9)

                if data_iter % self.logging_conf.log_freq == 0:
                    progress.display(data_iter)
        finally:
            self._shutdown_dataloader_iterator(loader_iter)

        keys_to_log = self._get_scalar_log_keys(phase)
        train_step = int(self.steps.get("train", 0))
        is_distributed = dist.is_available() and dist.is_initialized()

        val_summary = {}
        for key in keys_to_log:
            meter_key = f"Loss/{phase}_{key}"
            meter = loss_meters.get(meter_key)
            if meter is None:
                continue

            local_sum = float(meter.sum)
            local_count = int(meter.count)

            if is_distributed:
                stats = torch.tensor(
                    [local_sum, local_count], dtype=torch.float64, device=self.device
                )
                dist.all_reduce(stats, op=dist.ReduceOp.SUM)
                total_sum = stats[0].item()
                total_count = int(stats[1].item())
            else:
                total_sum = local_sum
                total_count = local_count

            if total_count <= 0:
                continue

            global_avg = total_sum / total_count
            val_summary[f"{phase}/{key}"] = global_avg

        asset_stats = torch.tensor(
            [asset_eval_totals[key] for key in asset_eval_keys],
            dtype=torch.float64,
            device=self.device,
        )
        if is_distributed:
            dist.all_reduce(asset_stats, op=dist.ReduceOp.SUM)
        global_asset_totals = {
            key: asset_stats[index].item()
            for index, key in enumerate(asset_eval_keys)
        }
        val_summary.update(
            {
                f"{phase}/{key}": value
                for key, value in _asset_eval_summary(global_asset_totals).items()
            }
        )

        best_classification_metric = getattr(
            self.checkpoint_conf,
            "best_classification_metric",
            "acc_classification_hier",
        )
        val_acc = val_summary.get(f"{phase}/{best_classification_metric}")
        if val_acc is not None and val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
            self.save_checkpoint(self.epoch, checkpoint_names=["best_val"])
            if self.rank == 0:
                logging.info(
                    f"New best {phase}/{best_classification_metric}={val_acc:.4f} "
                    f"(epoch {self.epoch}, train step {self.steps.get('train')}) "
                    f"-> saved best_val.pt"
                )

        best_layout_metric = getattr(
            self.checkpoint_conf,
            "best_layout_metric",
            "loss_layout_meshl1",
        )
        val_layout_score = val_summary.get(f"{phase}/{best_layout_metric}")
        stage = getattr(self, "layout_training_stage", None)
        layout_has_trained = stage is None or int(self.steps.get("train", 0)) > stage.classification_steps
        if val_layout_score is not None and layout_has_trained:
            if val_layout_score < self.best_val_layout_score:
                self.best_val_layout_score = val_layout_score
                self.save_checkpoint(self.epoch, checkpoint_names=["best_layout"])
                if self.rank == 0:
                    logging.info(
                        f"New best {phase}/{best_layout_metric}={val_layout_score:.4f} "
                        f"(epoch {self.epoch}, train step {self.steps.get('train')}) "
                        f"-> saved best_layout.pt"
                    )
            elif self.rank == 0:
                logging.info(
                    f"Current {phase}/{best_layout_metric}={val_layout_score:.4f} "
                    f"did not improve best={self.best_val_layout_score:.4f} "
                    f"(epoch {self.epoch}, train step {self.steps.get('train')})"
                )

        if self.rank == 0 and val_summary:
            self.wandb_writer.log_dict(val_summary, train_step)

        return True

    def _prepare_train_batch(self, batch):
        return batch

    def _release_train_batch(self):
        pass

    def train_epoch(self, train_loader):
        batch_time = AverageMeter("Batch Time", self.device, ":.4f")
        data_time = AverageMeter("Data Time", self.device, ":.4f")
        mem = AverageMeter("Mem (GB)", self.device, ":.4f")
        phase = "train"

        loss_names = self._get_scalar_log_keys(phase)
        loss_names = [f"Loss/{phase}_{name}" for name in loss_names]
        loss_meters = {name: AverageMeter(name, self.device, ":.4f") for name in loss_names}

        for config in self.gradient_clipper.configs:
            param_names = ",".join(config["module_names"])
            loss_meters[f"Grad/{param_names}"] = AverageMeter(
                f"Grad/{param_names}", self.device, ":.4f"
            )

        progress = ProgressMeter(
            num_batches=(self.limit_train_batches if self.limit_train_batches is not None
                         else len(train_loader) // self.gradient_accumulation_steps),
            meters=[
                batch_time,
                data_time,
                mem,
                self.time_elapsed_meter,
                *loss_meters.values(),
            ],
            real_meters={},
            prefix="Train Epoch: [{}]".format(self.epoch),
        )

        self.model.train()
        end = time.time()

        iters_per_epoch = len(train_loader)
        limit_train_batches = (
            iters_per_epoch if self.limit_train_batches is None else self.limit_train_batches
        )
        start_data_iter = 0
        if self._resume_where is not None:
            start_data_iter = next_train_data_iter_from_progress(
                where=self._resume_where,
                max_epochs=self.max_epochs,
                epoch=int(self.epoch),
                limit_train_batches=limit_train_batches,
                train_steps=int(self.steps.get(phase, 0)),
            )
            logging.info(
                "Resuming epoch %d at batch %d/%d (train step %d, where %.8f)",
                self.epoch,
                start_data_iter,
                limit_train_batches,
                self.steps.get(phase, 0),
                self._resume_where,
            )
            self._resume_where = None

        if self.gradient_clipper is not None:
            self.gradient_clipper.setup_clipping(self.model)

        loader_iter = self._batch_iterator(train_loader)
        try:
            for data_iter in range(start_data_iter, limit_train_batches):
                assert data_iter < limit_train_batches
                exact_epoch = self.epoch + float(data_iter) / limit_train_batches
                batch_where = float(exact_epoch) / self.max_epochs
                self._set_backbone_grad_for_progress(batch_where)
                input_wait_seconds = 0.0
                input_timing = {}
                for micro_step in range(self.gradient_accumulation_steps):
                    wait_started = time.perf_counter()
                    try:
                        batch = next(loader_iter)
                    except StopIteration:
                        return False

                    input_wait_seconds += time.perf_counter() - wait_started
                    for key, value in batch.pop('_input_timing', {}).items():
                        input_timing[key] = input_timing.get(key, 0.0) + value
                    batch = self._prepare_train_batch(batch)
                    batch = copy_data_to_device(batch, self.device, non_blocking=True)
                    is_first = micro_step == 0
                    is_last = micro_step + 1 == self.gradient_accumulation_steps
                    self._run_train_step(
                        batch,
                        phase,
                        loss_meters,
                        zero_grad=is_first,
                        sync_grad=is_last,
                        advance_step=is_last,
                        loss_scale=1.0 / self.gradient_accumulation_steps,
                    )
                    del batch
                data_time.update(input_wait_seconds)

                self.where = batch_where

                assert self.where <= 1 + self.EPSILON
                if self.where < 1.0:
                    for optim in self.optims:
                        optim.step_schedulers(self._optimizer_scheduler_progress())
                else:
                    logging.warning(
                        "Skipping scheduler update at terminal progress %.6f",
                        self.where,
                    )

                if self.steps[phase] % self.logging_conf.log_freq == 0:
                    for i, optim in enumerate(self.optims):
                        for j, param_group in enumerate(optim.optimizer.param_groups):
                            for option in optim.schedulers[j]:
                                optim_prefix = (
                                    f"{i}_"
                                    if len(self.optims) > 1
                                    else (
                                        "" + f"{j}_"
                                        if len(optim.optimizer.param_groups) > 1
                                        else ""
                                    )
                                )
                                self.wandb_writer.log(
                                    os.path.join("Optim", f"{optim_prefix}", option),
                                    param_group[option],
                                    self.steps[phase],
                                )
                    self.wandb_writer.log(
                        os.path.join("Optim", "where"),
                        self.where,
                        self.steps[phase],
                    )

                if self.gradient_clipper is not None:
                    for optim in self.optims:
                        self.scaler.unscale_(optim.optimizer)

                    grad_norm_dict = self.gradient_clipper(model=self.model)

                    for key, grad_norm in grad_norm_dict.items():
                        loss_meters[f"Grad/{key}"].update(grad_norm)

                for optim in self.optims:
                    self.scaler.step(optim.optimizer)
                self.scaler.update()

                batch_time.update(time.time() - end)
                end = time.time()
                self.time_elapsed_meter.update(
                    time.time() - self.start_time + self.ckpt_time_elapsed
                )
                mem.update(torch.cuda.max_memory_allocated() // 1e9)

                if data_iter % self.logging_conf.log_freq == 0:
                    progress.display(data_iter)
                    timings = {'batch_s': batch_time.val,
                               'input_wait_s': input_wait_seconds, **input_timing}
                    if dist.is_available() and dist.is_initialized():
                        keys = ('input_wait_s', 'scene_wait_s', 'reference_prepare_s',
                                'reference_allocate_s', 'reference_read_s', 'reference_resize_s',
                                'reference_augment_s', 'reference_write_s', 'reference_h2d_enqueue_s')
                        slowest = torch.tensor([timings.get(k, 0.0) for k in keys], device=self.device)
                        dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
                        timings.update({f'{k}_max_rank': v for k, v in zip(keys, slowest.tolist())})
                    self.wandb_writer.log_dict(
                        {f'Perf/train/{key}': value for key, value in timings.items()},
                        self.steps[phase],
                    )
                    logging.info('Input timing (CPU preparation overlaps compute): %s', timings)

                self._release_train_batch()
                if int(self.steps.get(phase, 0)) in self.checkpoint_conf.get('recovery_save_steps', ()):
                    self.save_checkpoint(self.epoch, checkpoint_names=["checkpoint"])
                    end = time.time()
                if (
                    self.max_train_steps is not None
                    and int(self.steps.get(phase, 0)) >= self.max_train_steps
                ):
                    return False

                if self._should_run_step_val():
                    self.run_val()
                    self.save_checkpoint(self.epoch, checkpoint_names=["checkpoint"])
                    self.model.train()
                    end = time.time()
        except BaseException:
            logging.exception("Training failed before dataloader cleanup (rank %s)", self.rank)
            raise
        finally:
            self._shutdown_dataloader_iterator(loader_iter)

        return True

    def _should_run_step_val(self) -> bool:
        if self.val_dataset is None or self.val_step_freq <= 0:
            return False

        train_step = int(self.steps.get("train", 0))
        if train_step <= 0 or train_step % self.val_step_freq != 0:
            return False

        return self._last_val_train_step != train_step

    def _run_train_step(
        self,
        batch: Mapping[str, Any],
        phase: str,
        loss_meters: Dict[str, AverageMeter],
        *,
        zero_grad: bool = True,
        sync_grad: bool = True,
        advance_step: bool = True,
        loss_scale: float = 1.0,
    ) -> None:
        if zero_grad:
            for optim in self.optims:
                optim.zero_grad(set_to_none=True)
            self._set_layout_training_stage()

        amp_type = self.optim_conf.amp.amp_dtype
        assert amp_type in ["bfloat16", "float16"], f"Invalid Amp type: {amp_type}"
        amp_dtype = torch.bfloat16 if amp_type == "bfloat16" else torch.float16
        sync_context = (
            nullcontext()
            if sync_grad or not hasattr(self.model, "no_sync")
            else self.model.no_sync()
        )
        with sync_context:
            with torch.cuda.amp.autocast(
                enabled=self.optim_conf.amp.enabled,
                dtype=amp_dtype,
            ):
                loss_dict = self._step(
                    batch,
                    self.model,
                    phase,
                    loss_meters,
                    advance_step=advance_step,
                )

            loss = loss_dict["objective"]
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                logging.error("Loss is %s; stopping this optimization step", loss_value)
                return

            ddp_weight = float(loss_dict.get('_ddp_scene_weight', 1.0))
            self.scaler.scale(loss * float(loss_scale) * ddp_weight).backward()
        loss_meters[f"Loss/{phase}_loss"].update(loss_value, batch["images"].shape[0])

    def _step(
        self,
        batch,
        model: nn.Module,
        phase: str,
        loss_meters: dict,
        *,
        advance_step: bool = True,
    ):
        batch["global_step"] = self.steps.get(phase, 0)
        y_hat = model(
            x=batch["images"],
            gt_id=self._layout_conditioning_ids(batch, phase),
            **({'layout_references':batch['layout_references']} if 'layout_references' in batch else {}),
            prompt_points=batch.get("prompt_points"),
            **({"candidate_ids": batch["candidate_ids"]}
               if "candidate_ids" in batch else {}),
            **({"reference_features": batch["reference_features"]}
               if "reference_features" in batch else {}),
            **({"reference_images": batch["reference_images"]}
               if "reference_images" in batch else {}),
            **({"reference_patch_features": batch["reference_patch_features"]}
               if "reference_patch_features" in batch else {}),
            **({"reference_tail_images": batch["reference_tail_images"]}
               if "reference_tail_images" in batch else {}),
            **({"reference_image_indices": batch["reference_image_indices"]}
               if "reference_image_indices" in batch else {}),
            **({"reference_directions": batch["reference_directions"]}
               if "reference_directions" in batch else {}),
            **({"bank_ids": batch["bank_ids"]} if "bank_ids" in batch else {}),
            **{key: batch[key] for key in ("crop_source_image", "crop_source_points", "crop_source_scale") if key in batch},
        )

        loss_dict = self._compute_loss(y_hat, batch, phase)

        log_data = {**y_hat, **loss_dict, **batch}

        self._update_and_log_scalars(
            log_data,
            phase,
            self.steps[phase],
            loss_meters,
            write_step=advance_step,
        )
        if advance_step:
            self._log_debug_batch_metadata(batch, y_hat, phase, self.steps[phase])
        if phase == "val":
            data_iter = getattr(self, "_cur_data_iter", 0)
            slots = getattr(self, "_viz_slots", {0: 0})
            selected = data_iter in slots
            viz_step = getattr(self, "_viz_step", self.steps[phase])
            viz_tag = slots.get(data_iter, 0)
            self._log_tb_visuals(
                log_data,
                phase,
                viz_step,
                force=selected,
                viz_tag=viz_tag,
                predictions=y_hat,
            )
            self._log_3d_instance_viz(
                y_hat,
                batch,
                phase,
                viz_step,
                force=selected,
                viz_tag=viz_tag,
            )
        elif advance_step:
            self._log_tb_visuals(
                log_data,
                phase,
                self.steps[phase],
                predictions=y_hat,
            )
            self._log_3d_instance_viz(y_hat, batch, phase, self.steps[phase])
        if advance_step:
            self.steps[phase] += 1
        return loss_dict

    def _log_debug_batch_metadata(
        self,
        batch: Mapping,
        y_hat: Mapping,
        phase: str,
        step: int,
    ) -> None:
        if self.rank != 0:
            return
        freq = int(getattr(self.logging_conf, "debug_log_frequency", 0) or 0)
        if freq <= 0 or step % freq != 0:
            return

        images = batch.get("images")
        img_num = int(images.shape[1]) if torch.is_tensor(images) and images.ndim >= 2 else None
        instance_masks = batch.get("instance_masks")
        mask_pos_rate = None
        if torch.is_tensor(instance_masks):
            mask_pos_rate = float(instance_masks.float().mean().item())

        logging.info(
            "[debug-batch] phase=%s step=%s seq_name=%s "
            "instance_name=%s frame_ids=%s img_num=%s mask_pos_rate=%s",
            phase,
            step,
            self._preview_debug_value(batch.get("seq_name")),
            self._preview_debug_value(batch.get("instance_name")),
            self._preview_debug_value(batch.get("ids")),
            img_num,
            f"{mask_pos_rate:.6f}" if mask_pos_rate is not None else None,
        )

    def _preview_debug_value(self, value: Any, max_items: int = 4):
        if value is None:
            return None
        if torch.is_tensor(value):
            value = value.detach().cpu()
            if value.ndim == 0:
                return value.item()
            return value[:max_items].tolist()
        if isinstance(value, np.ndarray):
            if value.ndim == 0:
                return value.item()
            return value[:max_items].tolist()
        if isinstance(value, (list, tuple)):
            return list(value[:max_items])
        return value

    def _update_and_log_scalars(
        self,
        data: Mapping,
        phase: str,
        step: int,
        loss_meters: dict,
        *,
        write_step: bool = True,
    ):
        keys_to_log = self._get_scalar_log_keys(phase)
        batch_size = data["images"].shape[0]
        write_wandb_per_step = phase != "val" and write_step

        tensor_keys = [key for key in keys_to_log if key in data and torch.is_tensor(data[key])]
        tensor_values = (torch.stack([data[key].detach().reshape(()) for key in tensor_keys]).cpu().tolist()
                         if tensor_keys else [])
        scalar_values = dict(zip(tensor_keys, tensor_values))

        for key in keys_to_log:
            if key in data:
                value = scalar_values[key] if key in scalar_values else data[key]
                loss_meters[f"Loss/{phase}_{key}"].update(value, batch_size)
                if (
                    write_wandb_per_step
                    and step % self.logging_conf.log_freq == 0
                    and self.rank == 0
                ):
                    self.wandb_writer.log(f"{phase}/{key}", value, step)

    _INSTANCE_RGB = np.array(
        [
            [255, 80, 80],
            [80, 200, 255],
            [120, 230, 100],
            [255, 200, 80],
            [200, 120, 255],
            [255, 240, 120],
            [100, 240, 220],
            [240, 130, 200],
            [180, 150, 100],
            [150, 200, 220],
        ],
        dtype=np.float32,
    )

    def _log_3d_instance_viz(
        self,
        y_hat: Mapping,
        batch: Mapping,
        phase: str,
        step: int,
        max_instances: int = 5,
        max_points_per_instance: int = 3000,
        threshold: float = 0.0,
        force=None,
        viz_tag: int = 0,
        log_prefix: str | None = None,
    ) -> None:
        del threshold, viz_tag
        if self.rank != 0 or not self.logging_conf.log_visuals:
            return
        if force is False:
            return
        freq_cfg = self.logging_conf.log_visual_frequency
        if phase not in freq_cfg or freq_cfg[phase] <= 0:
            return
        if force is None and step % freq_cfg[phase] != 0:
            return

        prefix = log_prefix or phase
        bank_ids = batch.get("bank_ids")
        bank_id = int(bank_ids[0]) if bank_ids is not None else None
        if bank_ids is not None and not bool((bank_ids == bank_id).all()):
            raise ValueError("Visualize one asset library at a time")
        mesh_bank = self._mesh_viz_bank(bank_id)
        if (
            mesh_bank is None
            or "cls_logits" not in y_hat
            or "layout" not in y_hat
            or batch.get("gt_id") is None
            or "layout" not in batch
        ):
            return

        from album.model.reference_bank import predicted_asset_ids
        hier_ids = predicted_asset_ids(y_hat).detach().cpu()
        flat_ids = (
            y_hat.get("cls_leaf_logits", y_hat["cls_logits"])
            .detach()
            .argmax(dim=-1)
            .cpu()
        )
        gt_ids = batch["gt_id"].detach().cpu().long()
        if "candidate_ids" in y_hat:
            flat_ids = hier_ids
        n_instances = min(max_instances, hier_ids.shape[1])
        if n_instances <= 0:
            return

        pred_layout = self._pred_layout_for_error_viz(
            y_hat["layout"].detach(), y_hat, batch,
        )[0, :n_instances].float()
        gt_layout = batch["layout"].to(
            device=pred_layout.device,
            dtype=pred_layout.dtype,
        )[0, :n_instances]
        if getattr(self.logging_conf, 'predicted_layout_only', False):
            comparison = self._instance_comparison_to_obj3d(
                mesh_bank, hier_ids[0, :n_instances], gt_ids[0, :n_instances],
                pred_layout, gt_layout, max_points_per_instance=max_points_per_instance)
            if comparison is not None:
                self.wandb_writer.log(
                    f'{prefix}/pred_layout_pred_id',
                    wandb.Object3D(comparison, caption=(
                        'Predicted asset + predicted layout; GT overlaid for comparison.')), step)
            return
        gt_arr = self._instance_meshpoints_to_obj3d(
            mesh_bank,
            gt_ids[0, :n_instances],
            gt_layout,
            max_points_per_instance=max_points_per_instance,
        )
        decodes = (
            ("hier", hier_ids, "hierarchical joint decode (category -> subtype -> leaf)"),
            ("flat", flat_ids, "flat global-softmax argmax over all leaf codes"),
        )
        if "candidate_ids" in y_hat:
            decodes = ((None, hier_ids, "candidate-mapped asset decode"),)
        for suffix, decode_ids, decode_desc in decodes:
            pred_arr = self._instance_comparison_to_obj3d(
                mesh_bank,
                decode_ids[0, :n_instances],
                gt_ids[0, :n_instances],
                pred_layout,
                gt_layout,
                max_points_per_instance=max_points_per_instance,
            )
            if pred_arr is None:
                continue
            self.wandb_writer.log(
                f"{prefix}/3d_pred_instances" + (f"_{suffix}" if suffix else ""),
                wandb.Object3D(
                    pred_arr,
                    caption=(
                        f"predicted code from the {decode_desc}; "
                        "prediction and GT use the same per-instance colors; "
                        "GT uses the GT instance and GT layout"
                    ),
                ),
                step,
            )
        if gt_arr is not None:
            self.wandb_writer.log(
                f"{prefix}/3d_gt_instances",
                wandb.Object3D(gt_arr),
                step,
            )
        layout_arr = self._instance_comparison_to_obj3d(
            mesh_bank, gt_ids[0, :n_instances], gt_ids[0, :n_instances],
            pred_layout, gt_layout, max_points_per_instance=max_points_per_instance,
        )
        if layout_arr is not None:
            self.wandb_writer.log(
                f"{prefix}/3d_pred_layout",
                wandb.Object3D(layout_arr, caption=(
                    "GT asset geometry at predicted layout overlaid with GT asset at GT layout; "
                    "isolates pose/scale/translation from asset classification"
                )),
                step,
            )

    def _mesh_viz_bank(self, bank_id: int | None = None):
        paths = self._layout_conf_value("codebook_points_path")
        if isinstance(paths, Mapping):
            paths = {str(key): value for key, value in paths.items()}
            if bank_id is None or str(bank_id) not in paths:
                raise ValueError(f"Missing visualization point bank for bank_id={bank_id}")
            return get_codebook_point_bank(paths[str(bank_id)])
        if not hasattr(self, "_mesh_viz_bank_cached"):
            bank = None
            layout_conf = getattr(self.loss, "layout", None)
            try:
                path = (
                    layout_conf.get("codebook_points_path", None)
                    if layout_conf is not None
                    else None
                )
            except AttributeError:
                path = getattr(layout_conf, "codebook_points_path", None)
            if path:
                try:
                    bank = get_codebook_point_bank(path)
                except Exception as exc:
                    logging.warning("[viz] mesh-point bank load failed: %s", exc)
            self._mesh_viz_bank_cached = bank
        return self._mesh_viz_bank_cached

    def _instance_meshpoints_to_obj3d(
        self,
        bank: torch.Tensor,
        ids: torch.Tensor,
        layouts: torch.Tensor,
        max_points_per_instance: int = 3000,
    ) -> Optional[np.ndarray]:
        parts: list[np.ndarray] = []
        for instance_idx in range(ids.shape[0]):
            code_id = int(ids[instance_idx])
            if code_id < 0 or code_id >= bank.shape[0]:
                continue
            canonical = bank[code_id].float()
            if canonical.shape[0] > max_points_per_instance:
                keep = torch.linspace(0, canonical.shape[0] - 1, max_points_per_instance).long()
                canonical = canonical[keep]

            layout = layouts[instance_idx].float().cpu()
            center = layout[:3]
            scale = layout[3]
            rot6d = layout[4:10]
            first, second = rot6d[:3], rot6d[3:]
            basis1 = F.normalize(first, dim=-1)
            basis2 = F.normalize(second - (basis1 * second).sum() * basis1, dim=-1)
            basis3 = torch.cross(basis1, basis2, dim=-1)
            rotation = torch.stack([basis1, basis2, basis3], dim=-1)
            camera0 = (rotation @ canonical.T).T * scale + center

            color = self._INSTANCE_RGB[instance_idx % len(self._INSTANCE_RGB)]
            rgb = np.broadcast_to(color, (camera0.shape[0], 3))
            xyz = camera0.numpy().astype(np.float32)
            parts.append(np.concatenate([xyz, rgb], axis=1).astype(np.float32))

        if not parts:
            return None
        return np.concatenate(parts, axis=0).astype(np.float32)

    def _instance_comparison_to_obj3d(
        self,
        bank: torch.Tensor,
        pred_ids: torch.Tensor,
        gt_ids: torch.Tensor,
        pred_layouts: torch.Tensor,
        gt_layouts: torch.Tensor,
        max_points_per_instance: int = 3000,
    ) -> Optional[np.ndarray]:
        parts = []
        for ids, layouts in (
            (pred_ids, pred_layouts),
            (gt_ids, gt_layouts),
        ):
            cloud = self._instance_meshpoints_to_obj3d(
                bank,
                ids,
                layouts,
                max_points_per_instance=max_points_per_instance,
            )
            if cloud is not None:
                parts.append(cloud)
        if not parts:
            return None
        return np.concatenate(parts, axis=0).astype(np.float32)

    def _layout_conf_value(self, key: str, default: Any = None) -> Any:
        layout_conf = getattr(self.loss, "layout", None)
        if layout_conf is None:
            return default
        try:
            return layout_conf.get(key, default)
        except AttributeError:
            return getattr(layout_conf, key, default)

    def _pred_layout_for_error_viz(
        self,
        pred_layout: torch.Tensor,
        predictions: Mapping,
        gt_batch: Mapping,
    ) -> torch.Tensor:
        basis_mode = self._layout_conf_value("center_residual_basis", "none")
        if basis_mode in ("none", None, False) or pred_layout.dim() != 3:
            return pred_layout

        if basis_mode == "obs_centroid":
            basis = gt_batch.get("obs_centroid", None)
            center_residual = pred_layout[..., :3]
            valid = gt_batch.get("obs_instance_valid", None)
        elif basis_mode == "pred_obs_centroid":
            basis = predictions.get("layout_pred_basis", None)
            center_residual = predictions.get("layout_center_residual", None)
            valid = predictions.get("layout_basis_valid", None)
            if basis is not None and center_residual is None:
                center_residual = pred_layout[..., :3] - basis.to(
                    device=pred_layout.device,
                    dtype=pred_layout.dtype,
                )
        else:
            return pred_layout

        if basis is None or not torch.is_tensor(center_residual):
            return pred_layout
        basis = basis.to(device=pred_layout.device, dtype=pred_layout.dtype)
        center_residual = center_residual.to(
            device=pred_layout.device,
            dtype=pred_layout.dtype,
        )
        if valid is not None and torch.is_tensor(valid) and valid.shape[:2] == basis.shape[:2]:
            valid = valid.to(device=pred_layout.device, dtype=torch.bool)
            basis = basis * valid.to(dtype=basis.dtype).unsqueeze(-1)
        return torch.cat([center_residual + basis, pred_layout[..., 3:]], dim=-1)

    def _layout_error_annotation_values(
        self,
        predictions: Mapping | None,
        batch: Mapping,
    ) -> torch.Tensor | None:
        if predictions is None:
            return None
        pred_layout = predictions.get("layout", None)
        gt_layout = batch.get("layout", None)
        if not torch.is_tensor(pred_layout) or not torch.is_tensor(gt_layout):
            return None

        with torch.no_grad():
            pred_layout = pred_layout.detach()
            gt_layout = gt_layout.to(device=pred_layout.device, dtype=pred_layout.dtype)
            if pred_layout.dim() == 2 and gt_layout.dim() == 2:
                pred_layout = pred_layout.unsqueeze(1)
                gt_layout = gt_layout.unsqueeze(1)
            elif pred_layout.dim() == 2 and gt_layout.dim() == 3 and gt_layout.shape[1] == 1:
                pred_layout = pred_layout.unsqueeze(1)
            if pred_layout.dim() != 3 or gt_layout.dim() != 3:
                return None
            if pred_layout.shape[-1] < 10 or gt_layout.shape[-1] < 10:
                return None

            pred_layout = self._pred_layout_for_error_viz(pred_layout, predictions, batch)
            n_batch = min(pred_layout.shape[0], gt_layout.shape[0])
            n_instances = min(pred_layout.shape[1], gt_layout.shape[1])
            if n_batch <= 0 or n_instances <= 0:
                return None
            pred = pred_layout[:n_batch, :n_instances].float()
            gt = gt_layout[:n_batch, :n_instances].float()
            shift_error = (pred[..., :3] - gt[..., :3]).norm(dim=-1)
            pred_scale = pred[..., 3]
            gt_scale = gt[..., 3]
            scale_error = (
                torch.log(pred_scale.clamp_min(1e-6))
                - torch.log(gt_scale.clamp(1e-2, 1e2))
            ).abs()
            scale_error = scale_error + torch.relu(1e-3 - pred_scale)

            third = self._per_instance_pose_chamfer(pred, gt, batch)
            if third is None:
                third = (pred[..., 4:10] - gt[..., 4:10]).abs().mean(dim=-1)
                self._layout_error_third_prefix = "r"
            else:
                self._layout_error_third_prefix = "m"
            return torch.stack([shift_error, scale_error, third], dim=-1).detach().cpu()

    def _per_instance_pose_chamfer(
        self,
        pred: torch.Tensor,
        gt: torch.Tensor,
        gt_batch: Mapping,
    ) -> torch.Tensor | None:
        if bool(self._layout_conf_value("layout_9dof", False)):
            return None
        if str(self._layout_conf_value("can_points_source", "batch")) != "codebook":
            return None
        points_path = self._layout_conf_value("codebook_points_path", None)
        gt_ids = gt_batch.get("gt_id", None)
        if not points_path or gt_ids is None:
            return None
        if not torch.is_tensor(gt_ids):
            gt_ids = torch.as_tensor(np.asarray(gt_ids))
        if gt_ids.dim() == 1:
            gt_ids = gt_ids.unsqueeze(0)
        batch_size, n_instances = pred.shape[:2]
        if gt_ids.shape[0] < batch_size or gt_ids.shape[1] < n_instances:
            return None

        if isinstance(points_path, Mapping):
            from album.model.bank_routing import bank_groups
            errors = pred.new_empty((batch_size, n_instances))
            for _, indices in bank_groups(gt_batch.get("bank_ids"), batch_size, points_path):
                indices = indices.to(pred.device)
                small = {key: value[indices.to(value.device)]
                         for key, value in gt_batch.items()
                         if torch.is_tensor(value) and value.ndim and value.shape[0] == batch_size}
                bank_id = int(small["bank_ids"][0])
                group = self._pose_chamfer_from_bank(
                    pred[indices], gt[indices], small,
                    self._mesh_viz_bank(bank_id), bank_id=bank_id,
                )
                errors[indices] = group
            return errors
        return self._pose_chamfer_from_bank(
            pred, gt, gt_batch, get_codebook_point_bank(str(points_path)),
        )

    def _pose_chamfer_from_bank(self, pred, gt, gt_batch, bank, bank_id=None):
        gt_ids = gt_batch["gt_id"]
        if not torch.is_tensor(gt_ids):
            gt_ids = torch.as_tensor(np.asarray(gt_ids))
        if gt_ids.dim() == 1:
            gt_ids = gt_ids.unsqueeze(0)
        batch_size, n_instances = pred.shape[:2]
        ids = gt_ids[:batch_size, :n_instances].detach().to("cpu", torch.long)
        rows = bank[ids.clamp(0, bank.shape[0] - 1).reshape(-1)]
        n_points = rows.shape[1]
        keep = int(self._layout_conf_value("codebook_points_subsample", 1024) or 0)
        if 0 < keep < n_points:
            indices = torch.linspace(0, n_points - 1, keep).round().long()
            rows = rows[:, indices]
        device = pred.device
        canonical = rows.to(device=device, dtype=torch.float32).reshape(
            batch_size,
            n_instances,
            -1,
            3,
        )
        id_valid = ((ids >= 0) & (ids < bank.shape[0])).to(device)
        mode = str(self._layout_conf_value("pose_chamfer_mode", "chamfer"))
        clamp = float(self._layout_conf_value("pose_chamfer_clamp", 1.0))
        decouple = bool(self._layout_conf_value("pose_chamfer_decouple_rt", False))

        if mode in ("l1", "symmin_l1") and decouple:
            from losses.layout import _symmetry_metadata, canonical_rotation_mesh_loss
            valid = id_valid[..., None].expand(*id_valid.shape, canonical.shape[-2])
            symmetry = (None, None, None)
            if mode == "symmin_l1":
                tables = self._layout_conf_value("pose_symmetry_table_path")
                points = self._layout_conf_value("codebook_points_path")
                if isinstance(tables, Mapping):
                    tables = {str(k): v for k, v in tables.items()}[str(bank_id)]
                    points = {str(k): v for k, v in points.items()}[str(bank_id)]
                symmetry = _symmetry_metadata(
                    {"gt_id": ids.to(device)}, pred, tables, points,
                    bool(self._layout_conf_value("pose_symmetry_allow_tilt", True)),
                )
            _, per_instance = canonical_rotation_mesh_loss(
                pred, gt, canonical, valid, clamp, mode=mode,
                symmetry_rotations=symmetry[0], symmetry_valid=symmetry[1],
                symmetry_continuous_z=symmetry[2],
            )
            return per_instance.masked_fill(~id_valid, float("nan"))

        with torch.cuda.amp.autocast(enabled=False):
            pred_float = pred.float()
            gt_float = gt.float()
            pred_rot = rot6d_to_rotmat(
                pred_float[..., 4:10].reshape(batch_size * n_instances, 6)
            ).reshape(batch_size, n_instances, 3, 3)
            gt_rot = rot6d_to_rotmat(
                gt_float[..., 4:10].reshape(batch_size * n_instances, 6)
            ).reshape(batch_size, n_instances, 3, 3)
            pred_scale = pred_float[..., 3:4].unsqueeze(-1).clamp(1e-3, 1e2)
            gt_scale = gt_float[..., 3:4].unsqueeze(-1).clamp(1e-3, 1e2)
            pred_center = pred_float[..., :3].unsqueeze(-2)
            gt_center = gt_float[..., :3].unsqueeze(-2)
            if decouple:
                pred_scale = gt_scale
                pred_center = gt_center
            placed_pred = (
                pred_scale * torch.einsum("bipq,binq->binp", pred_rot, canonical)
                + pred_center
            )
            placed_gt = (
                gt_scale * torch.einsum("bipq,binq->binp", gt_rot, canonical)
                + gt_center
            )
            if mode == "chamfer":
                distances = torch.cdist(placed_pred, placed_gt)
                pred_to_gt = distances.min(dim=-1).values.clamp_max(clamp)
                gt_to_pred = distances.min(dim=-2).values.clamp_max(clamp)
                per_instance = 0.5 * (
                    pred_to_gt.mean(dim=-1) + gt_to_pred.mean(dim=-1)
                )
            else:
                distances = (placed_pred - placed_gt).norm(dim=-1).clamp_max(clamp)
                if mode == "mse":
                    distances = distances.pow(2)
                per_instance = distances.mean(dim=-1)
            per_instance = torch.where(
                id_valid,
                per_instance,
                per_instance.new_full((), float("nan")).expand_as(per_instance),
            )
        return per_instance

    @staticmethod
    def _format_layout_error_value(value: float) -> str:
        if not math.isfinite(value):
            return "nan"
        value = abs(float(value))
        if value >= 100:
            return f"{value:.0f}"
        if value >= 10:
            return f"{value:.1f}"
        return f"{value:.2f}"

    def _format_layout_error_label(
        self,
        instance_idx: int,
        values: np.ndarray,
    ) -> str | None:
        if values.shape[0] < 3 or not np.isfinite(values[:3]).all():
            return None
        shift = self._format_layout_error_value(float(values[0]))
        scale = self._format_layout_error_value(float(values[1]))
        third_prefix = getattr(self, "_layout_error_third_prefix", "r")
        rotation = self._format_layout_error_value(float(values[2]))
        return f"i{instance_idx} sh{shift} sc{scale} {third_prefix}{rotation}"

    def _annotate_seg_rgbs_with_layout_errors(
        self,
        seg_rgbs: np.ndarray,
        instance_masks: torch.Tensor | None,
        images: torch.Tensor | None,
        layout_errors: torch.Tensor | np.ndarray | None,
        n_samples: int,
    ) -> np.ndarray:
        if (
            seg_rgbs is None
            or layout_errors is None
            or not torch.is_tensor(instance_masks)
            or not torch.is_tensor(images)
            or instance_masks.dim() != 5
        ):
            return seg_rgbs
        if images.dim() == 5:
            img_batch, img_views, img_h, img_w = (
                images.shape[0],
                images.shape[1],
                images.shape[-2],
                images.shape[-1],
            )
        elif images.dim() == 4:
            img_batch, img_views, img_h, img_w = (
                images.shape[0],
                1,
                images.shape[-2],
                images.shape[-1],
            )
        else:
            return seg_rgbs
        if img_h <= 0 or img_w <= 0:
            return seg_rgbs

        errors_np = (
            layout_errors.detach().cpu().numpy()
            if torch.is_tensor(layout_errors)
            else np.asarray(layout_errors)
        )
        if errors_np.ndim != 3 or errors_np.shape[-1] < 3:
            return seg_rgbs
        mask_batch, mask_instances, mask_views = instance_masks.shape[:3]
        stacked_samples = seg_rgbs.shape[0] // int(img_h)
        tiled_views = seg_rgbs.shape[1] // int(img_w)
        vis_samples = min(
            int(n_samples),
            int(img_batch),
            int(mask_batch),
            int(errors_np.shape[0]),
            int(stacked_samples),
        )
        vis_views = min(int(img_views), int(mask_views), int(tiled_views))
        vis_instances = min(int(mask_instances), int(errors_np.shape[1]))
        if vis_samples <= 0 or vis_views <= 0 or vis_instances <= 0:
            return seg_rgbs

        masks_np = (
            instance_masks[:vis_samples, :vis_instances, :vis_views]
            .detach()
            .cpu()
            .numpy()
        )
        annotated = np.ascontiguousarray(seg_rgbs.copy())
        min_area = max(8, int(round(float(img_h * img_w) * 0.0001)))
        font = cv2.FONT_HERSHEY_SIMPLEX
        large = max(img_h, img_w) > 256
        legend_scale = 0.40 if large else 0.32
        tag_scale = 0.45 if large else 0.35

        def put_text(text: str, x: int, y: int, scale: float) -> None:
            cv2.putText(annotated, text, (x, y), font, scale, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(
                annotated,
                text,
                (x, y),
                font,
                scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        for batch_idx in range(vis_samples):
            row_y = batch_idx * int(img_h)
            (_, line_h), line_base = cv2.getTextSize("i0", font, legend_scale, 1)
            step_h = line_h + line_base + 4
            max_lines = max(1, (int(img_h) - 6) // step_h)
            drawn = 0
            for instance_idx in range(vis_instances):
                if drawn >= max_lines:
                    break
                label = self._format_layout_error_label(
                    instance_idx,
                    errors_np[batch_idx, instance_idx],
                )
                if label is None:
                    continue
                if float(np.abs(masks_np[batch_idx, instance_idx]).sum()) <= 0:
                    continue
                put_text(
                    label,
                    4,
                    row_y + 4 + (drawn + 1) * step_h - line_base,
                    legend_scale,
                )
                drawn += 1

            for view_idx in range(vis_views):
                col_x = view_idx * int(img_w)
                used_boxes: list[tuple[int, int, int, int]] = []
                for instance_idx in range(vis_instances):
                    if not np.isfinite(errors_np[batch_idx, instance_idx][:3]).all():
                        continue
                    mask = masks_np[batch_idx, instance_idx, view_idx]
                    mask = mask > (0.5 if np.issubdtype(mask.dtype, np.floating) else 0)
                    if mask.shape != (img_h, img_w):
                        mask = cv2.resize(
                            mask.astype(np.uint8),
                            (int(img_w), int(img_h)),
                            interpolation=cv2.INTER_NEAREST,
                        ).astype(bool)
                    if int(mask.sum()) < min_area:
                        continue
                    ys, xs = np.nonzero(mask)
                    if xs.size == 0:
                        continue

                    tag = f"i{instance_idx}"
                    (tag_w, tag_h), tag_base = cv2.getTextSize(tag, font, tag_scale, 1)
                    box_h = tag_h + tag_base + 2
                    x_position = int(
                        np.clip(
                            col_x + int(xs.mean()) - tag_w // 2,
                            col_x + 2,
                            max(col_x + 2, col_x + int(img_w) - tag_w - 2),
                        )
                    )
                    y_top = row_y + tag_h + 2
                    y_bottom = max(y_top, row_y + int(img_h) - tag_base - 2)
                    y_position = int(
                        np.clip(
                            row_y + int(ys.mean()) + tag_h // 2,
                            y_top,
                            y_bottom,
                        )
                    )

                    def collides(x_pos: int, y_pos: int) -> bool:
                        for old_x1, old_y1, old_x2, old_y2 in used_boxes:
                            if not (
                                x_pos + tag_w < old_x1
                                or old_x2 < x_pos
                                or y_pos < old_y1
                                or old_y2 < y_pos - box_h
                            ):
                                return True
                        return False

                    guard = 0
                    while guard <= vis_instances and collides(x_position, y_position):
                        y_position += box_h + 2
                        if y_position > y_bottom:
                            y_position = y_top
                            x_position = int(
                                min(
                                    x_position + tag_w + 4,
                                    col_x + int(img_w) - tag_w - 2,
                                )
                            )
                        guard += 1
                    put_text(tag, x_position, y_position, tag_scale)
                    used_boxes.append(
                        (
                            x_position,
                            y_position - box_h,
                            x_position + tag_w,
                            y_position,
                        )
                    )
        return annotated

    def _log_tb_visuals(
        self,
        batch: Mapping,
        phase: str,
        step: int,
        force=None,
        viz_tag: int = 0,
        predictions: Mapping | None = None,
        log_prefix: str | None = None,
    ) -> None:
        if self.rank != 0 or force is False:
            return
        if not (
            self.logging_conf.log_visuals
            and phase in self.logging_conf.log_visual_frequency
            and self.logging_conf.log_visual_frequency[phase] > 0
            and (
                force is True
                or step % self.logging_conf.log_visual_frequency[phase] == 0
            )
        ):
            return

        if predictions is not None and 'cls_mask_logits' in predictions:
            from pathlib import Path
            from PIL import Image
            from train_utils.multiview_masks import render_multiview_masks

            rendered = render_multiview_masks(
                predictions, batch, step=step,
                max_instances=getattr(self.logging_conf, 'mask_visual_max_instances', 4),
            )
            if rendered is not None:
                pixels, caption = rendered
                prefix = (log_prefix or phase).removesuffix('/layout_predicted_id').removesuffix('/layout_gt_id')
                directory = Path(self.logging_conf.log_dir) / 'multiview_masks'
                directory.mkdir(parents=True, exist_ok=True)
                path = directory / f'{prefix.replace("/", "__")}_step_{step:06d}_v{viz_tag}.png'
                Image.fromarray(pixels).save(path)
                self.wandb_writer.log(f'{prefix}/multiview_masks', wandb.Image(pixels, caption=caption), step)
                logging.info('Multiview predicted-mask image: %s', path)
            if getattr(self.logging_conf, "predicted_layout_only", False):
                return

        n_samples = self.logging_conf.log_visual_frequency.n_samples
        seg_tensor = batch.get("instance_masks")
        images_tensor = batch.get("images")
        if torch.is_tensor(images_tensor):
            mean = torch.tensor(
                [0.485, 0.456, 0.406],
                device=images_tensor.device,
                dtype=images_tensor.dtype,
            ).view(1, 1, 3, 1, 1)
            std = torch.tensor(
                [0.229, 0.224, 0.225],
                device=images_tensor.device,
                dtype=images_tensor.dtype,
            ).view(1, 1, 3, 1, 1)
            images_tensor = (images_tensor.detach() * std + mean).clamp(0, 1)
        instance_masks_tensor = batch.get("instance_masks")
        if seg_tensor is None or images_tensor is None:
            return
        seg_vis = seg_tensor if torch.is_tensor(seg_tensor) else torch.as_tensor(seg_tensor)
        if seg_vis.dim() == 5:
            seg_vis = seg_vis.any(dim=1)
        seg_rgbs = visualize_segmentation(
            n_samples,
            seg_vis.detach(),
            images_tensor.detach() if torch.is_tensor(images_tensor) else images_tensor,
            compare_tensor=None,
            compare_is_binary=True,
            binary_masks=True,
        )
        if seg_rgbs is None:
            return
        layout_errors = self._layout_error_annotation_values(predictions, batch)
        seg_rgbs = self._annotate_seg_rgbs_with_layout_errors(
            seg_rgbs,
            instance_masks_tensor,
            images_tensor if torch.is_tensor(images_tensor) else None,
            layout_errors,
            n_samples,
        )
        self.wandb_writer.log(f"{log_prefix or phase}/seg_rgbs", wandb.Image(seg_rgbs), step)
