import torch
import torch.distributed as dist

DATASET_LAYOUT_METRICS = (
    "loss_layout", "loss_layout_center", "loss_layout_scale", "loss_layout_meshl1",
)
OVERALL_METRICS = (
    "loss", "acc_classification", *DATASET_LAYOUT_METRICS,
)
REAL_LAYOUT_METRICS = frozenset(
    "real_val/" + key for key in ("bbox_corner_l1_m", "center_error_m", "aabb_iou", "mask_iou")
)
LAYOUT_DATASET_KEYS = frozenset(
    [f"{phase}/{key}" for phase in ("train", "val") for key in OVERALL_METRICS]
    + [f"{phase}/{bank}/{cohort}/{key}"
       for phase in ("train", "val") for bank in ("ase", "internscenes", "worldsimready")
       for cohort in (("seen",) if phase == "train" else ("seen", "unseen"))
       for key in DATASET_LAYOUT_METRICS]
) | REAL_LAYOUT_METRICS | frozenset({'train/loss_camera', 'val/loss_camera'}) | frozenset(
    f'train/{source}/seen/{metric}'
    for source in ('scan2cad',)
    for metric in ('acc_classification', 'loss_layout_meshl1')
)


def configure_layout_monitoring(cfg):
    cfg.logging.wandb_writer.metric_profile = "layout_datasets"
    cfg.logging.wandb_writer._convert_ = "all"
    cfg.logging.predicted_layout_only = True
    cfg.logging.log_visuals = True
    cfg.logging.log_reference_attention = False
    cfg.logging.mask_visual_max_instances = 4
    cfg.logging.group_metric_frequency = 20
    cfg.logging.scalar_keys_to_log = {
        phase: {"keys_to_log": list(OVERALL_METRICS)}
        for phase in ("train", "val")
    }
    cfg.loss.layout.return_instance_metrics = True


class DatasetLayoutMeter:
    def __init__(self, library_names=("ase", "internscenes")):
        self.library_names = tuple(library_names)
        self.values = {}

    @torch.no_grad()
    def add(self, phase, metrics, batch):
        if metrics is None:
            raise RuntimeError("Dataset layout logging requires per-instance layout metrics")
        shape = batch["gt_id"].shape
        if any(metrics[k].shape != shape for k in DATASET_LAYOUT_METRICS):
            raise ValueError("Per-instance layout metrics must match the GT instance axes")
        device = metrics["loss_layout"].device
        sums = self.values.setdefault(phase, torch.zeros(len(self.library_names), 2, 5,
                                                       device=device, dtype=torch.float64))
        for bank in range(len(self.library_names)):
            for group in range(2):
                mask = ((batch["bank_ids"] == bank)[:, None]
                        & (batch["target_unseen_asset"] == bool(group))
                        & (batch["gt_id"] >= 0))
                sums[bank, group] += torch.stack([
                    mask.sum(), *(metrics[k].detach()[mask].double().sum()
                                  for k in DATASET_LAYOUT_METRICS)])

    def finish(self, phase):
        sums = self.values.pop(phase, None)
        if sums is None:
            return {}
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(sums)
        out = {}
        for bank, name in enumerate(self.library_names):
            for group, cohort in enumerate(("seen", "unseen")):
                values = sums[bank, group]
                if values[0] > 0:
                    out.update({f"{phase}/{name}/{cohort}/{key}": float(value / values[0])
                                for key, value in zip(DATASET_LAYOUT_METRICS, values[1:])})
        return out

