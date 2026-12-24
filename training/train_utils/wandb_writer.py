import atexit
import logging
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union
import torch
import wandb

from .distributed import get_machine_local_and_dist_rank
from .real_scene_validation import REAL_METRICS

REAL_VALIDATION_KEYS = frozenset(f"real_val/{name}" for name in REAL_METRICS)


MIXED_ACCURACY_KEYS = frozenset(
    f"val/{source}/{cohort}/{metric}"
    for source in ("ase", "internscenes")
    for cohort in ("seen", "unseen")
    for metric in ("acc_classification", "acc_top5")
)

VALIDATION_LAYOUT_METRICS = (
    "loss_layout",
    "loss_layout_meshl1",
    "loss_layout_center",
    "loss_layout_scale",
    "loss_layout_rot_geodesic",
)
MIXED_LAYOUT_KEYS = frozenset(
    {f"val/{metric}" for metric in VALIDATION_LAYOUT_METRICS}
    | {
        f"val/{source}/{cohort}/layout_predicted_id/{metric}"
        for source in ("ase", "internscenes")
        for cohort in ("seen", "unseen")
        for metric in ("loss", "meshl1")
    }
)
MIXED_ACCURACY_LAYOUT_KEYS = MIXED_ACCURACY_KEYS | MIXED_LAYOUT_KEYS

TRAINING_METRICS = (
    "loss", "loss_classification", "acc_classification", "debug_cls_acc5",
    *VALIDATION_LAYOUT_METRICS,
)
MIXED_TRAINING_KEYS = frozenset(
    {f"train/{metric}" for metric in TRAINING_METRICS}
    | {
        f"train/{source}/seen/{metric}"
        for source in ("ase", "internscenes")
        for metric in ("acc_classification", "acc_top5", "loss_classification")
    }
)
SAMV_MASK_KEYS = frozenset(
    f'{phase}/{metric}' for phase in ('train', 'val')
    for metric in ('loss_cls_mask', 'debug_loss_cls_mask_weighted',
                   'debug_loss_cls_mask_bce', 'debug_loss_cls_mask_dice')
)
POSE_SEARCH_METRICS = (
    'loss_layout_pose_base', 'loss_layout_pose_refine', 'loss_layout_pose_rank',
    'pose_oracle_meshl1', 'pose_selection_gap', 'pose_top1_match',
    'pose_rank_pairs', 'pose_refine_improvement',
    'loss_layout_meshl1_strict', 'loss_layout_meshl1_symmetry',
    'loss_layout_rot_geodesic_sym', 'pose_positive_candidates', 'pose_initial_oracle_meshl1',
    'loss_layout_pose_set_ce', 'pose_selection_set_hit', 'pose_acceptable_probability',
    'pose_refine_candidates',
    *(f'pose_symmetry_{group}_{metric}' for group in ('asymmetric', 'discrete', 'continuous')
      for metric in ('fraction', 'meshl1_sum', 'count', 'oracle_sum', 'selection_gap_sum', 'set_hit_sum')),
)
POSE_SEARCH_KEYS = frozenset(f'{phase}/{metric}' for phase in ('train', 'val')
                             for metric in POSE_SEARCH_METRICS)

LAYOUT_CORE_METRICS = (
    "loss", "loss_classification", "acc_classification", "loss_layout",
    "loss_layout_meshl1", "loss_layout_scale", "loss_layout_center",
    "layout_selected_loss", "rotation_error_deg", "rotation_within_15deg_pct",
)
LAYOUT_CORE_KEYS = frozenset(
    f"{prefix}/{metric}"
    for phase in ("train", "val")
    for prefix in (
        phase,
        *(f"{phase}/{cohort}" for cohort in (("seen",) if phase == "train" else ("seen", "unseen"))),
        *(f"{phase}/{source}/{cohort}" for source in ("ase", "internscenes")
          for cohort in (("seen",) if phase == "train" else ("seen", "unseen"))),
    )
    for metric in LAYOUT_CORE_METRICS
)

LAYOUT_COMPACT_METRICS = (
    "loss", "loss_layout_meshl1", "loss_layout", "acc_classification",
    "loss_layout_scale", "loss_layout_center",
)
LAYOUT_COMPACT_KEYS = frozenset(
    f"{prefix}/{metric}"
    for prefix in ("train", "val", "val/seen", "val/unseen")
    for metric in LAYOUT_COMPACT_METRICS
)


from train_utils.dataset_layout_metrics import LAYOUT_DATASET_KEYS


def _is_visual(data: Any) -> bool:
    return isinstance(data, (wandb.Image, wandb.Object3D, wandb.Video))


def _port_is_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def _configure_wandb_proxychains_proxy() -> None:
    if os.environ.get("WANDB_PROXYCHAINS_DISABLED") == "1":
        return

    host = os.environ.get("WANDB_PROXYCHAINS_HOST", "127.0.0.1")
    port = int(os.environ.get("WANDB_PROXYCHAINS_PORT", "18080"))
    proxy_url = f"http://{host}:{port}"

    if not _port_is_open(host, port):
        repo_root = Path(__file__).resolve().parents[2]
        log_dir = repo_root / "training" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "wandb_proxychains_proxy.log"
        proxy_env = os.environ.copy()
        for key in (
            "http_proxy",
            "https_proxy",
            "all_proxy",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
        ):
            proxy_env.pop(key, None)

        with log_path.open("ab", buffering=0) as log_file:
            subprocess.Popen(
                [
                    "proxychains4",
                    "-q",
                    sys.executable,
                    "-m",
                    "train_utils.wandb_proxychains_http_proxy",
                    "--host",
                    host,
                    "--port",
                    str(port),
                ],
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=log_file,
                env=proxy_env,
                close_fds=True,
                start_new_session=True,
            )

        for _ in range(20):
            if _port_is_open(host, port):
                break
            time.sleep(0.1)
        else:
            raise RuntimeError(
                f"Failed to start W&B proxychains proxy on {proxy_url}. " f"See {log_path}."
            )

    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ[key] = proxy_url

    for key in ("all_proxy", "ALL_PROXY"):
        os.environ.pop(key, None)

    os.environ["WANDB_HTTP_PROXY"] = proxy_url
    os.environ["WANDB_HTTPS_PROXY"] = proxy_url
    os.environ.setdefault("no_proxy", "localhost,127.0.0.1,::1")
    os.environ.setdefault("NO_PROXY", os.environ["no_proxy"])


class WandBLogger:

    def __init__(
        self,
        project: str = "depth-anything-3",
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        entity: Optional[str] = None,
        tags: Optional[list] = None,
        notes: Optional[str] = None,
        metric_profile: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        profiles = {
            "layout_datasets": LAYOUT_DATASET_KEYS,
            None: None,
            "mixed_accuracy": MIXED_ACCURACY_KEYS,
            "mixed_accuracy_layout": MIXED_ACCURACY_LAYOUT_KEYS | MIXED_TRAINING_KEYS,
            "mixed_samv": MIXED_ACCURACY_LAYOUT_KEYS | MIXED_TRAINING_KEYS | SAMV_MASK_KEYS | POSE_SEARCH_KEYS,
            "layout_core": LAYOUT_CORE_KEYS,
            "layout_compact": LAYOUT_COMPACT_KEYS,
        }
        if metric_profile not in profiles:
            raise ValueError(f"Unknown W&B metric profile: {metric_profile}")
        self._metric_keys = profiles[metric_profile]
        self._dataset_layout_profile = metric_profile == "layout_datasets"
        self._predicted_layout_visuals_only = metric_profile in ("layout_core", "layout_compact")
        self._log_learning_rates = metric_profile in ("mixed_accuracy_layout", "mixed_samv")
        self._pending_step: Optional[int] = None
        self._run: Optional[Any] = None
        _, self._rank = get_machine_local_and_dist_rank()

        if self._rank == 0:
            if kwargs.get("mode") != "disabled":
                _configure_wandb_proxychains_proxy()
            logging.info(f"WandB logger instantiated. Project: {project}, Name: {name}")
            self._run = wandb.init(
                project=project,
                name=name,
                config=config,
                entity=entity,
                tags=tags,
                notes=notes,
                **kwargs,
            )
        else:
            logging.debug(f"Not logging on this process because rank {self._rank} != 0")

        atexit.register(self.close)

    @property
    def run(self) -> Optional[Any]:
        return self._run

    def flush(self) -> None:
        if self._run:
            self._run.log({}, commit=True)
            self._pending_step = None

    def close(self) -> None:
        if self._run:
            wandb.finish()
            self._run = None

    def _allows(self, name: str, data: Any) -> bool:
        if getattr(self, "_dataset_layout_profile", False):
            if _is_visual(data):
                return (name.startswith("real_val/")
                        or name.endswith("/pred_layout_pred_id")
                        or name.endswith("/multiview_masks"))
            return name in LAYOUT_DATASET_KEYS
        if _is_visual(data) and getattr(self, "_predicted_layout_visuals_only", False):
            return name.endswith("/pred_layout_pred_id")
        return (self._metric_keys is None or name in self._metric_keys
                or name in REAL_VALIDATION_KEYS
                or _is_visual(data)
                or (self._log_learning_rates
                    and re.fullmatch(r"Optim/(?:\d+_/)?lr", name) is not None))

    def log_dict(self, payload: Dict[str, Any], step: int) -> None:
        if not self._run:
            return
        if self._metric_keys is not None:
            if self._pending_step is not None and step > self._pending_step:
                self.flush()
            payload = {key: value for key, value in payload.items()
                       if self._allows(key, value)}
            if not payload:
                return

        payload_with_step = {**payload, "step": step}
        wandb.log(payload_with_step, step=step)
        self._pending_step = int(step)

    def log(self, name: str, data: Any, step: int) -> None:
        if not self._run or not self._allows(name, data):
            return

        if isinstance(data, torch.Tensor):
            data = data.item()

        wandb.log({name: data, "step": step}, step=step)
        self._pending_step = int(step)

    def log_visuals(
        self, name: str, data: Union[torch.Tensor, Any], step: int, fps: int = 4
    ) -> None:
        if not self._run:
            return


        if data.ndim == 3:
            import numpy as np

            if isinstance(data, torch.Tensor):
                data = data.cpu().numpy()
            data_hwc = np.transpose(data, (1, 2, 0))
            if data_hwc.min() < 0 or data_hwc.max() <= 1.0:
                data_hwc = ((data_hwc + 1) / 2 * 255).clip(0, 255).astype("uint8")
            wandb.log({name: wandb.Image(data_hwc), "step": step}, step=step)
            self._pending_step = int(step)
        elif data.ndim == 5:
            import numpy as np

            if isinstance(data, torch.Tensor):
                data = data.cpu().numpy()
            video = data[0]
            video_thwc = np.transpose(video, (0, 2, 3, 1))
            if video_thwc.min() < 0 or video_thwc.max() <= 1.0:
                video_thwc = ((video_thwc + 1) / 2 * 255).clip(0, 255).astype("uint8")
            wandb.log(
                {name: wandb.Video(video_thwc, fps=fps, format="mp4"), "step": step}, step=step
            )
            self._pending_step = int(step)
        else:
            raise ValueError(
                f"Unsupported data dimensions: {data.ndim}. "
                "Expected 3D for images or 5D for videos."
            )
