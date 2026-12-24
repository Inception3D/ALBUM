import numpy as np
import torch
import torch.nn.functional as F
from losses.layout import compute_layout_loss
from train_utils.general import check_and_fix_inf_nan


def _grouped_log_softmax(logits, group_ids, n_groups):
    flat = logits.float().reshape(-1, logits.shape[-1])
    groups = group_ids.to(device=flat.device, dtype=torch.long)
    expanded = groups.unsqueeze(0).expand(flat.shape[0], -1)
    maxima = flat.new_full((flat.shape[0], n_groups), float("-inf"))
    maxima.scatter_reduce_(1, expanded, flat, reduce="amax", include_self=True)
    selected_max = maxima.gather(1, expanded).detach()
    active = torch.isfinite(selected_max)
    selected_max = torch.where(active, selected_max, torch.zeros_like(selected_max))
    exponentials = (flat - selected_max).exp()
    sums = flat.new_zeros(flat.shape[0], n_groups)
    sums.scatter_add_(1, expanded, exponentials)
    normalizer = selected_max + sums.gather(1, expanded).clamp_min(
        torch.finfo(flat.dtype).tiny
    ).log()
    return (flat - normalizer).masked_fill(~active, float("-inf")).reshape_as(logits)


def factorized_hierarchy_log_probs(
    leaf_logits,
    category_logits,
    subtype_logits,
    leaf_to_cat,
    leaf_to_sub,
    sub_to_cat,
):
    category_log_probs = F.log_softmax(category_logits.float(), dim=-1)
    subtype_cond_log_probs = _grouped_log_softmax(
        subtype_logits,
        sub_to_cat,
        category_logits.shape[-1],
    )
    subtype_joint_log_probs = subtype_cond_log_probs + category_log_probs.index_select(
        -1,
        sub_to_cat.to(category_log_probs.device),
    )
    leaf_cond_log_probs = _grouped_log_softmax(
        leaf_logits,
        leaf_to_sub,
        subtype_logits.shape[-1],
    )
    leaf_joint_log_probs = leaf_cond_log_probs + subtype_joint_log_probs.index_select(
        -1,
        leaf_to_sub.to(subtype_joint_log_probs.device),
    )
    return (
        category_log_probs,
        subtype_cond_log_probs,
        subtype_joint_log_probs,
        leaf_cond_log_probs,
        leaf_joint_log_probs,
    )


def classification_js_consistency(
    full_logits: torch.Tensor,
    crop_logits: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    if full_logits.shape != crop_logits.shape:
        raise ValueError(
            "Full-memory and crop-only logits must have the same shape: "
            f"full={tuple(full_logits.shape)}, crop={tuple(crop_logits.shape)}"
        )
    temp = float(temperature)
    if temp <= 0.0:
        raise ValueError("crop consistency temperature must be positive")
    n_codes = full_logits.shape[-1]
    full_flat = full_logits.reshape(-1, n_codes).float()
    crop_flat = crop_logits.reshape(-1, n_codes).float()
    shared_support = torch.isfinite(full_flat) | torch.isfinite(crop_flat)
    if not bool(shared_support.any(dim=-1).all()):
        raise ValueError("classification consistency received an all-masked row")
    finite_floor = -1.0e4
    full_flat = full_flat.masked_fill(~torch.isfinite(full_flat), finite_floor)
    crop_flat = crop_flat.masked_fill(~torch.isfinite(crop_flat), finite_floor)
    full_log_probs = F.log_softmax(
        full_flat / temp,
        dim=-1,
    )
    crop_log_probs = F.log_softmax(
        crop_flat / temp,
        dim=-1,
    )
    mixture_log_probs = torch.logaddexp(full_log_probs, crop_log_probs) - np.log(2.0)
    js = 0.5 * (
        F.kl_div(
            mixture_log_probs,
            full_log_probs,
            reduction="batchmean",
            log_target=True,
        )
        + F.kl_div(
            mixture_log_probs,
            crop_log_probs,
            reduction="batchmean",
            log_target=True,
        )
    )
    return check_and_fix_inf_nan(js * (temp * temp), "loss_cls_consistency")


def compute_cross_scene_consistency(
    predictions,
    batch,
    *,
    bank,
    counts,
    momentum: float,
    update: bool,
):
    embedding = predictions.get("cls_embedding")
    gt_id = batch.get("gt_id")
    if embedding is None or gt_id is None:
        return None

    n_codes, dim = bank.shape
    flat = embedding.reshape(-1, embedding.shape[-1]).float()
    if flat.shape[-1] != dim:
        raise ValueError(
            "cross-scene consistency bank width does not match the embedding: "
            f"bank={dim}, embedding={flat.shape[-1]}"
        )
    labels = gt_id.reshape(-1).to(device=flat.device, dtype=torch.long)
    valid = (labels >= 0) & (labels < n_codes)
    if not bool(valid.any()):
        return None
    flat = F.normalize(flat[valid], dim=-1)
    labels = labels[valid]

    warm = counts[labels] > 0
    loss = None
    if bool(warm.any()):
        target = F.normalize(bank[labels[warm]], dim=-1).detach()
        loss = check_and_fix_inf_nan(
            (1.0 - (flat[warm] * target).sum(dim=-1)).mean(),
            "loss_cls_cross_scene",
        )

    if update:
        with torch.no_grad():
            detached = flat.detach()
            unique, inverse = torch.unique(labels, return_inverse=True)
            summed = torch.zeros(unique.shape[0], dim, device=flat.device, dtype=bank.dtype)
            summed.index_add_(0, inverse, detached.to(bank.dtype))
            hits = torch.zeros(unique.shape[0], device=flat.device, dtype=bank.dtype)
            hits.index_add_(0, inverse, torch.ones_like(inverse, dtype=bank.dtype))
            batch_mean = F.normalize(summed / hits.unsqueeze(1), dim=-1)
            seen = counts[unique] > 0
            blend = torch.where(seen.unsqueeze(1), bank.new_tensor(momentum), bank.new_zeros(()))
            bank[unique] = blend * bank[unique] + (1.0 - blend) * batch_mean
            counts[unique] = counts[unique] + hits

    return loss


def _crop_only_metric_name(name: str) -> str:
    for prefix in ("loss_", "acc_", "debug_"):
        if name.startswith(prefix):
            return f"{prefix}crop_only_{name[len(prefix):]}"
    return f"crop_only_{name}"


class MultitaskLoss(torch.nn.Module):

    def __init__(
        self,
        layout=None,
        classifier=None,
        mask=None,
        cross_scene=None,
        camera=None,
        **kwargs,
    ):
        super().__init__()
        self.layout = layout
        self.classifier = classifier
        self.mask = mask
        self.camera = camera
        self.cross_scene = cross_scene
        self._cross_scene_bank = None
        self._cross_scene_counts = None
        self._cb_top_idx = None
        self._hier_loaded = False
        self._hier_leaf_to_cat = None
        self._hier_n_cat = 0
        self._hier_leaf_to_sub = None
        self._hier_n_sub = 0
        self._cb_cos = None

    def _ensure_cross_scene_bank(self, n_codes: int, dim: int, device, dtype):
        if self._cross_scene_bank is None:
            self._cross_scene_bank = torch.zeros(n_codes, dim, device=device, dtype=dtype)
            self._cross_scene_counts = torch.zeros(n_codes, device=device, dtype=dtype)
        return self._cross_scene_bank, self._cross_scene_counts

    def _ensure_cb_top_idx(self, device, label_smoothing: float, smoothing_topk: int):
        if self._cb_top_idx is not None:
            return self._cb_top_idx
        if self.classifier is None or label_smoothing <= 0:
            return None
        cb_path = (
            self.classifier.get("codebook_path", None)
            if isinstance(self.classifier, dict)
            else getattr(self.classifier, "codebook_path", None)
        )
        if not cb_path:
            return None
        payload = torch.load(str(cb_path), map_location="cpu", weights_only=False)
        cb = payload["latents"].float()
        K = cb.shape[0]
        cb_flat = cb.reshape(K, -1)
        cb_n = cb_flat / cb_flat.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        sim = cb_n @ cb_n.T
        _, top_idx = sim.topk(smoothing_topk + 1, dim=-1)
        self._cb_top_idx = top_idx.to(device)
        del sim, cb_n, cb_flat
        print(
            f"[loss] Built codebook top-{smoothing_topk + 1} sim index: "
            f"{self._cb_top_idx.shape}, eps={label_smoothing}"
        )
        return self._cb_top_idx

    def _ensure_hierarchy(self, device):
        if self._hier_loaded:
            return
        self._hier_loaded = True
        path = (
            self.classifier.get("hierarchy_path", None)
            if isinstance(self.classifier, dict)
            else getattr(self.classifier, "hierarchy_path", None)
        )
        if not path:
            return
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
        levels = payload["levels"]
        cat = next(
            (l for l in levels if l.get("kind") == "semantic" or l.get("name") == "category"),
            levels[0],
        )
        self._hier_leaf_to_cat = cat["leaf_to_cluster"].long().to(device)
        self._hier_n_cat = int(cat["K"])
        sub = next((l for l in levels if l.get("name") == "geom_subtype"), None)
        if sub is not None:
            self._hier_leaf_to_sub = sub["leaf_to_cluster"].long().to(device)
            self._hier_n_sub = int(sub["K"])
        print(
            f"[loss] Loaded hierarchy: n_cat={self._hier_n_cat} "
            f"n_geom_subtype={self._hier_n_sub} (geom={'yes' if sub is not None else 'NO'})"
        )

    def _ensure_cb_cos(self, device):
        if self._cb_cos is not None:
            return self._cb_cos
        cb_path = (
            self.classifier.get("codebook_path", None)
            if isinstance(self.classifier, dict)
            else getattr(self.classifier, "codebook_path", None)
        )
        if not cb_path:
            return None
        payload = torch.load(str(cb_path), map_location="cpu", weights_only=False)
        cb = payload["latents"].float()
        K = cb.shape[0]
        cb_n = cb.reshape(K, -1)
        cb_n = cb_n / cb_n.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        self._cb_cos = (cb_n @ cb_n.T).to(device=device, dtype=torch.float16)
        del cb_n, cb
        print(
            f"[loss] Built codebook cosine matrix for shape metrics: {tuple(self._cb_cos.shape)}"
        )
        return self._cb_cos

    def forward(self, predictions, batch, *, layout_weight_scale: float = 1.0) -> dict:
        if layout_weight_scale not in (0.0, 1.0):
            raise ValueError("layout_weight_scale must be 0 (explicit staged warmup) or 1")
        total_loss = 0
        loss_dict = {}

        if "cls_logits" in predictions and self.classifier is not None:
            dev = predictions["cls_logits"].device
            ls = float(self.classifier.get("label_smoothing", 0.0))
            ls_topk = int(self.classifier.get("label_smoothing_topk", 10))
            cb_top_idx = self._ensure_cb_top_idx(dev, ls, ls_topk) if ls > 0 else None
            hlw = self.classifier.get("hier_level_weights", None)
            cat_w = (
                float(hlw["category"])
                if hlw and "category" in hlw
                else float(self.classifier.get("hier_category_weight", 0.0))
            )
            sub_w = float(hlw["geom_subtype"]) if hlw and "geom_subtype" in hlw else 0.0
            flat_w = float(self.classifier.get("flat_weight", 0.0))
            if (
                predictions.get("cls_category_logits") is None
                or predictions.get("cls_subtype_logits") is None
            ):
                flat_w = 0.0
            shape_tau = float(self.classifier.get("shape_tau", 0.65))
            self._ensure_hierarchy(dev)
            cb_cos = self._ensure_cb_cos(dev)
            cls_loss_dict = compute_classifier_loss(
                predictions,
                batch,
                label_smoothing=ls,
                smoothing_topk=ls_topk,
                codebook_top_idx=cb_top_idx,
                diversity_temperature=float(self.classifier.get("diversity_temperature", 0.5)),
                hier_leaf_to_cat=self._hier_leaf_to_cat,
                hier_n_cat=self._hier_n_cat,
                hier_leaf_to_sub=self._hier_leaf_to_sub,
                hier_n_sub=self._hier_n_sub,
                cb_cos=cb_cos,
                shape_tau=shape_tau,
            )
            diversity_weight = float(self.classifier.get("diversity_weight", 0.0))
            leaf_weight = float(self.classifier.get("leaf_weight", 1.0))
            _z = cls_loss_dict["loss_cls"].new_zeros(())
            cls_loss = (
                leaf_weight * cls_loss_dict["loss_cls"]
                + flat_w * cls_loss_dict.get("loss_classification_flat", _z)
                + diversity_weight * cls_loss_dict.get("loss_cls_diversity", _z)
                + cat_w * cls_loss_dict.get("loss_cls_hier_cat", _z)
                + sub_w * cls_loss_dict.get("loss_cls_hier_geom_subtype", _z)
            )
            cls_weight = float(self.classifier.get("weight", 1.0))
            weighted_cls = cls_loss * cls_weight
            total_loss = total_loss + weighted_cls
            loss_dict.update(cls_loss_dict)
            loss_dict["debug_loss_cls_total"] = cls_loss.detach()
            loss_dict["debug_loss_cls_weighted"] = weighted_cls.detach()

            if "alignment_weight" in self.classifier:
                raise ValueError("Legacy alignment loss is not supported")

            crop_logits = predictions.get("cls_crop_only_logits")
            if crop_logits is not None:
                crop_predictions = {"cls_logits": crop_logits}
                for source, target in (
                    ("cls_crop_only_leaf_logits", "cls_leaf_logits"),
                    ("cls_crop_only_category_logits", "cls_category_logits"),
                    ("cls_crop_only_subtype_logits", "cls_subtype_logits"),
                ):
                    if source in predictions:
                        crop_predictions[target] = predictions[source]
                crop_loss_dict = compute_classifier_loss(
                    crop_predictions,
                    batch,
                    label_smoothing=ls,
                    smoothing_topk=ls_topk,
                    codebook_top_idx=cb_top_idx,
                    diversity_temperature=float(
                        self.classifier.get("diversity_temperature", 0.5)
                    ),
                    hier_leaf_to_cat=self._hier_leaf_to_cat,
                    hier_n_cat=self._hier_n_cat,
                    hier_leaf_to_sub=self._hier_leaf_to_sub,
                    hier_n_sub=self._hier_n_sub,
                    cb_cos=cb_cos,
                    shape_tau=shape_tau,
                )
                crop_z = crop_loss_dict["loss_cls"].new_zeros(())
                crop_cls_loss = (
                    leaf_weight * crop_loss_dict["loss_cls"]
                    + flat_w
                    * crop_loss_dict.get("loss_classification_flat", crop_z)
                    + diversity_weight
                    * crop_loss_dict.get("loss_cls_diversity", crop_z)
                    + cat_w * crop_loss_dict.get("loss_cls_hier_cat", crop_z)
                    + sub_w
                    * crop_loss_dict.get("loss_cls_hier_geom_subtype", crop_z)
                )
                crop_weight = float(
                    self.classifier.get("crop_only_weight", 0.0)
                )
                weighted_crop_cls = crop_cls_loss * cls_weight * crop_weight
                total_loss = total_loss + weighted_crop_cls
                loss_dict.update(
                    {
                        _crop_only_metric_name(key): value
                        for key, value in crop_loss_dict.items()
                    }
                )
                loss_dict["debug_loss_crop_only_cls_total"] = (
                    crop_cls_loss.detach()
                )
                loss_dict["debug_loss_crop_only_cls_weighted"] = (
                    weighted_crop_cls.detach()
                )

                consistency_temperature = float(
                    self.classifier.get("crop_consistency_temperature", 2.0)
                )
                category_only = (
                    leaf_weight == 0.0
                    and flat_w == 0.0
                    and sub_w == 0.0
                    and cat_w > 0.0
                    and "cls_category_logits" in predictions
                    and "cls_crop_only_category_logits" in predictions
                )
                if category_only:
                    joint_consistency = classification_js_consistency(
                        predictions["cls_category_logits"],
                        predictions["cls_crop_only_category_logits"],
                        temperature=consistency_temperature,
                    )
                    flat_consistency = joint_consistency
                else:
                    joint_consistency = classification_js_consistency(
                        predictions["cls_logits"],
                        crop_logits,
                        temperature=consistency_temperature,
                    )
                    flat_consistency = joint_consistency
                    if (
                        "cls_leaf_logits" in predictions
                        and "cls_crop_only_leaf_logits" in predictions
                    ):
                        flat_consistency = classification_js_consistency(
                            predictions["cls_leaf_logits"],
                            predictions["cls_crop_only_leaf_logits"],
                            temperature=consistency_temperature,
                        )
                consistency = 0.5 * (joint_consistency + flat_consistency)
                consistency_weight = float(
                    self.classifier.get("crop_consistency_weight", 0.0)
                )
                weighted_consistency = (
                    consistency * cls_weight * consistency_weight
                )
                total_loss = total_loss + weighted_consistency
                loss_dict["loss_cls_consistency"] = consistency
                loss_dict["debug_loss_cls_consistency_joint"] = (
                    joint_consistency.detach()
                )
                loss_dict["debug_loss_cls_consistency_flat"] = (
                    flat_consistency.detach()
                )
                loss_dict["debug_loss_cls_consistency_weighted"] = (
                    weighted_consistency.detach()
                )

        if self.cross_scene is not None and "cls_embedding" in predictions and "candidate_logits" not in predictions:
            cross_weight = float(self.cross_scene.get("weight", 0.0))
            warmup = int(self.cross_scene.get("warmup_steps", 0))
            step = int(batch.get("global_step", 0) or 0)
            embedding = predictions["cls_embedding"]
            bank, counts = self._ensure_cross_scene_bank(
                int(predictions["cls_logits"].shape[-1]),
                int(embedding.shape[-1]),
                embedding.device,
                torch.float32,
            )
            cross_loss = compute_cross_scene_consistency(
                predictions,
                batch,
                bank=bank,
                counts=counts,
                momentum=float(self.cross_scene.get("momentum", 0.99)),
                update=torch.is_grad_enabled(),
            )
            if cross_loss is not None:
                loss_dict["loss_cls_cross_scene"] = cross_loss
                if cross_weight > 0.0 and step >= warmup:
                    weighted_cross = cross_loss * cross_weight
                    total_loss = total_loss + weighted_cross
                    loss_dict["debug_loss_cls_cross_scene_weighted"] = (
                        weighted_cross.detach()
                    )

        if "cls_mask_logits" in predictions and self.mask is not None:
            mask_loss_dict = compute_mask_loss(
                predictions,
                batch,
                dice_weight=float(self.mask.get("dice_weight", 1.0)),
                bce_weight=float(self.mask.get("bce_weight", 1.0)),
                return_instance_metrics=bool(self.layout and self.layout.get("return_instance_metrics", False)),
            )
            weighted_mask = mask_loss_dict["loss_cls_mask"] * float(
                self.mask.get("weight", 0.2)
            )
            total_loss = total_loss + weighted_mask
            loss_dict.update(mask_loss_dict)
            loss_dict["debug_loss_cls_mask_weighted"] = weighted_mask.detach()

        if "layout" in predictions:
            layout_kwargs = {}
            outer_layout_weight = 1.0
            if self.layout is not None:
                layout_kwargs = {k: v for k, v in self.layout.items() if k != "weight"}
                outer_layout_weight = float(self.layout.get("weight", 1.0))

            layout_loss_dict = compute_layout_loss(predictions, batch, **layout_kwargs)
            layout_loss = layout_loss_dict["loss_layout"]
            weighted_layout_loss = (layout_loss * outer_layout_weight
                                    if layout_weight_scale else layout_loss.new_zeros(()))

            total_loss = total_loss + weighted_layout_loss
            loss_dict.update(layout_loss_dict)
            loss_dict["debug_loss_layout_weighted"] = weighted_layout_loss.detach()

        camera_values = None
        if self.camera is not None:
            from losses.camera import compute_camera_loss
            camera_weight = float(self.camera.get('weight', .2))
            if camera_weight <= 0:
                raise ValueError('Enabled camera supervision must have a positive weight')
            camera_losses = compute_camera_loss(predictions, batch, **dict(self.camera))
            camera_values = camera_losses.pop('_camera_loss_per_scene')
            total_loss = total_loss + camera_weight * camera_losses['loss_camera']
            loss_dict.update(camera_losses)
        loss_dict["objective"] = total_loss
        loss_dict["loss"] = total_loss
        if "_instance_layout_metrics" in loss_dict:
            assert self.classifier is not None and "candidate_logits" in predictions
            for key in ("label_smoothing", "diversity_weight", "flat_weight", "crop_only_weight",
                        "crop_consistency_weight", "alignment_weight"):
                assert not self.classifier.get(key, 0), key
            assert not any(self.classifier.get("hier_level_weights", {}).values())
            assert not self.classifier.get("hier_category_weight", 0)
            assert self.cross_scene is None
            with torch.no_grad():
                logits = predictions["cls_logits"].detach().float()
                target = batch["target_candidate_index"]
                per = loss_dict.pop("_instance_layout_metrics")
                per["acc_classification"] = (logits.argmax(-1) == target).float()
                per["loss_classification"] = F.cross_entropy(
                    logits.flatten(0, 1), target.flatten(), reduction="none").reshape_as(target)
                per["loss"] = (
                    float(self.classifier.get("weight", 1)) * float(self.classifier.get("leaf_weight", 1))
                    * per["loss_classification"]
                    + outer_layout_weight * layout_weight_scale * per["loss_layout"])
                mask_values = loss_dict.pop("_instance_mask_loss", None)
                if mask_values is not None:
                    per["loss"] = per["loss"] + float(self.mask.get("weight", .2)) * mask_values
                if camera_values is not None:
                    per['loss'] = per['loss'] + camera_weight * camera_values[:, None]
                loss_dict["_instance_metrics"] = per

        return loss_dict


def compute_mask_loss(
    predictions,
    batch,
    dice_weight: float = 1.0,
    bce_weight: float = 1.0,
    return_instance_metrics: bool = False,
) -> dict:
    logits = predictions["cls_mask_logits"]
    target = batch.get("instance_masks")
    if target is None:
        raise ValueError("Auxiliary mask supervision requires instance_masks labels")
    if target.ndim != 5:
        raise ValueError(
            "instance_masks must have shape (B,I,V,H,W), "
            f"got {tuple(target.shape)}"
        )
    if target.shape[:3] != logits.shape[:3]:
        raise ValueError(
            "mask logits and labels must match in batch/instance/view axes: "
            f"logits={tuple(logits.shape)}, labels={tuple(target.shape)}"
        )

    pooled = F.adaptive_avg_pool2d(
        target.reshape(-1, 1, target.shape[-2], target.shape[-1]).float(),
        output_size=logits.shape[-2:],
    ).reshape_as(logits)
    flat_logits = logits.reshape(logits.shape[0] * logits.shape[1], -1).float()
    flat_target = pooled.reshape(pooled.shape[0] * pooled.shape[1], -1).float()

    bce = F.binary_cross_entropy_with_logits(
        flat_logits,
        flat_target,
        reduction="none",
    ).mean(dim=-1)
    probability = flat_logits.sigmoid()
    intersection = (probability * flat_target).sum(dim=-1)
    denominator = probability.sum(dim=-1) + flat_target.sum(dim=-1)
    dice = 1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)
    loss = bce_weight * bce.mean() + dice_weight * dice.mean()
    loss = check_and_fix_inf_nan(loss, "loss_cls_mask")
    result = {
        "loss_cls_mask": loss,
        "debug_loss_cls_mask_bce": bce.mean().detach(),
        "debug_loss_cls_mask_dice": dice.mean().detach(),
    }
    if return_instance_metrics:
        result["_instance_mask_loss"] = (bce_weight * bce + dice_weight * dice).detach().reshape(logits.shape[:2])
    return result


def flat_cross_entropy(
    leaf_logits_flat,
    gt_flat,
    label_smoothing: float = 0.0,
    codebook_top_idx=None,
    smoothing_topk: int = 10,
    allowed_leaf_mask=None,
):
    if label_smoothing > 0.0 and codebook_top_idx is not None:
        topk = min(smoothing_topk, codebook_top_idx.shape[1] - 1)
        if topk > 0:
            neighbors = codebook_top_idx[gt_flat, 1 : 1 + topk]
            valid_neighbors = torch.ones_like(neighbors, dtype=torch.bool)
            if allowed_leaf_mask is not None:
                valid_neighbors &= allowed_leaf_mask[neighbors]
            neighbor_count = valid_neighbors.sum(dim=1)
            leaf_log_probs = F.log_softmax(leaf_logits_flat, dim=-1)
            gt_nll = -leaf_log_probs.gather(1, gt_flat.unsqueeze(1)).squeeze(1)
            neighbor_nll = -leaf_log_probs.gather(1, neighbors)
            neighbor_nll = neighbor_nll.masked_fill(~valid_neighbors, 0.0)
            smoothed = (
                (1.0 - label_smoothing) * gt_nll
                + label_smoothing
                * neighbor_nll.sum(dim=1)
                / neighbor_count.clamp_min(1)
            )
            per_instance = torch.where(neighbor_count > 0, smoothed, gt_nll)
            return per_instance.mean()
    return F.cross_entropy(leaf_logits_flat, gt_flat)


def hierarchical_decode(logits, leaf_to_cat, n_cat, leaf_to_sub=None, n_sub=0):
    N = logits.shape[0]
    probs = F.softmax(logits, dim=-1)
    P_cat = logits.new_zeros(N, n_cat).index_add_(1, leaf_to_cat, probs)
    cat_pred = P_cat.argmax(1)
    if leaf_to_sub is None or n_sub <= 0:
        valid_leaf = leaf_to_cat.unsqueeze(0) == cat_pred.unsqueeze(1)
        leaf_pred = logits.masked_fill(~valid_leaf, float("-inf")).argmax(1)
        return cat_pred, None, leaf_pred
    P_sub = logits.new_zeros(N, n_sub).index_add_(1, leaf_to_sub, probs)
    sub_to_cat = leaf_to_cat.new_zeros(n_sub)
    sub_to_cat[leaf_to_sub] = leaf_to_cat
    valid_sub = sub_to_cat.unsqueeze(0) == cat_pred.unsqueeze(1)
    sub_pred = P_sub.masked_fill(~valid_sub, -1.0).argmax(1)
    valid_leaf = leaf_to_sub.unsqueeze(0) == sub_pred.unsqueeze(1)
    leaf_pred = logits.masked_fill(~valid_leaf, float("-inf")).argmax(1)
    return cat_pred, sub_pred, leaf_pred


def compute_classifier_loss(
    predictions,
    batch,
    label_smoothing: float = 0.0,
    smoothing_topk: int = 10,
    codebook_top_idx=None,
    diversity_temperature: float = 0.5,
    hier_leaf_to_cat=None,
    hier_n_cat: int = 0,
    hier_leaf_to_sub=None,
    hier_n_sub: int = 0,
    cb_cos=None,
    shape_tau: float = 0.65,
):
    if "candidate_logits" in predictions:
        from album.model.reference_bank import dynamic_classifier_loss
        return dynamic_classifier_loss(predictions, batch)
    cls_logits = predictions["cls_logits"]
    leaf_logits = predictions.get("cls_leaf_logits", cls_logits)
    category_logits = predictions.get("cls_category_logits")
    subtype_logits = predictions.get("cls_subtype_logits")
    gt_id = batch.get("gt_id")
    if gt_id is None:
        zero = cls_logits.new_zeros(())
        return {"loss_cls": zero, "debug_cls_acc": zero, "debug_cls_acc5": zero}

    B, I, K = cls_logits.shape
    logits_flat = cls_logits.reshape(B * I, K).float()
    leaf_logits_flat = leaf_logits.reshape(B * I, K).float()
    gt_flat = gt_id.reshape(B * I).to(device=logits_flat.device, dtype=torch.long)
    allowed_leaf_mask = torch.isfinite(leaf_logits_flat).any(dim=0)
    if not bool(allowed_leaf_mask[gt_flat].all()):
        invalid_gt = torch.unique(gt_flat[~allowed_leaf_mask[gt_flat]]).tolist()
        raise ValueError(
            "Classification GT contains code IDs excluded by the model allowlist: "
            f"{invalid_gt[:10]}"
        )
    N = logits_flat.shape[0]
    hier_cat_loss = logits_flat.new_zeros(())
    hier_cat_acc = logits_flat.new_zeros(())
    hier_sub_loss = logits_flat.new_zeros(())
    hier_sub_acc = logits_flat.new_zeros(())
    flat_loss = None
    have_cat = hier_leaf_to_cat is not None and hier_n_cat > 0
    have_sub = hier_leaf_to_sub is not None and hier_n_sub > 0
    have_factorized = (
        category_logits is not None
        and subtype_logits is not None
        and have_cat
        and have_sub
    )
    gt_cat = hier_leaf_to_cat[gt_flat] if have_cat else None
    gt_sub = hier_leaf_to_sub[gt_flat] if have_sub else None
    category_log_probs = None
    subtype_cond_log_probs = None
    subtype_joint_log_probs = None
    leaf_cond_log_probs = None

    if have_factorized:
        category_logits_flat = category_logits.reshape(N, -1).float()
        subtype_logits_flat = subtype_logits.reshape(N, -1).float()
        if category_logits_flat.shape[-1] != hier_n_cat:
            raise ValueError(
                "Category head size does not match hierarchy: "
                f"head={category_logits_flat.shape[-1]}, hierarchy={hier_n_cat}"
            )
        if subtype_logits_flat.shape[-1] != hier_n_sub:
            raise ValueError(
                "Subtype head size does not match hierarchy: "
                f"head={subtype_logits_flat.shape[-1]}, hierarchy={hier_n_sub}"
            )
        sub_to_cat = hier_leaf_to_cat.new_full((hier_n_sub,), -1)
        sub_to_cat[hier_leaf_to_sub] = hier_leaf_to_cat
        if (sub_to_cat < 0).any() or not torch.equal(
            sub_to_cat[hier_leaf_to_sub],
            hier_leaf_to_cat,
        ):
            raise ValueError("Every geometry subtype must belong to one category")
        (
            category_log_probs,
            subtype_cond_log_probs,
            subtype_joint_log_probs,
            leaf_cond_log_probs,
            recomputed_joint_log_probs,
        ) = factorized_hierarchy_log_probs(
            leaf_logits_flat,
            category_logits_flat,
            subtype_logits_flat,
            hier_leaf_to_cat,
            hier_leaf_to_sub,
            sub_to_cat,
        )

        gt_leaf_nll = -leaf_cond_log_probs.gather(
            1,
            gt_flat.unsqueeze(1),
        ).squeeze(1)
        loss_per_instance = gt_leaf_nll
        if label_smoothing > 0.0 and codebook_top_idx is not None:
            topk = min(smoothing_topk, codebook_top_idx.shape[1] - 1)
            if topk > 0:
                neighbors = codebook_top_idx[gt_flat, 1 : 1 + topk]
                same_subtype = (
                    hier_leaf_to_sub[neighbors] == gt_sub.unsqueeze(1)
                ) & allowed_leaf_mask[neighbors]
                neighbor_count = same_subtype.sum(dim=1)
                neighbor_nll = -leaf_cond_log_probs.gather(1, neighbors)
                neighbor_nll = neighbor_nll.masked_fill(~same_subtype, 0.0)
                neighbor_nll = neighbor_nll.sum(dim=1) / neighbor_count.clamp_min(1)
                smoothed = (
                    (1.0 - label_smoothing) * gt_leaf_nll
                    + label_smoothing * neighbor_nll
                )
                loss_per_instance = torch.where(
                    neighbor_count > 0,
                    smoothed,
                    gt_leaf_nll,
                )
        loss = loss_per_instance.mean()
        flat_loss = flat_cross_entropy(
            leaf_logits_flat,
            gt_flat,
            label_smoothing,
            codebook_top_idx,
            smoothing_topk,
            allowed_leaf_mask,
        )
        hier_cat_loss = F.nll_loss(category_log_probs, gt_cat)
        hier_sub_loss = F.nll_loss(subtype_cond_log_probs, gt_sub)
        if recomputed_joint_log_probs.shape != logits_flat.shape:
            raise ValueError("Factorized joint leaf scores have an invalid shape")
    else:
        loss = flat_cross_entropy(
            leaf_logits_flat,
            gt_flat,
            label_smoothing,
            codebook_top_idx,
            smoothing_topk,
            allowed_leaf_mask,
        )
        flat_loss = loss.detach()

        if have_cat or have_sub:
            probs_full = F.softmax(leaf_logits_flat, dim=-1)
        if have_cat:
            P_cat = logits_flat.new_zeros(N, hier_n_cat)
            P_cat.index_add_(1, hier_leaf_to_cat, probs_full)
            p_gt = P_cat.gather(1, gt_cat.unsqueeze(1)).squeeze(1).clamp(min=1e-8)
            hier_cat_loss = -(p_gt.log()).mean()
        if have_sub:
            P_sub = logits_flat.new_zeros(N, hier_n_sub)
            P_sub.index_add_(1, hier_leaf_to_sub, probs_full)
            p_gt = P_sub.gather(1, gt_sub.unsqueeze(1)).squeeze(1).clamp(min=1e-8)
            hier_sub_loss = -(p_gt.log()).mean()

    loss = check_and_fix_inf_nan(loss, "loss_cls")
    flat_loss = check_and_fix_inf_nan(flat_loss, "loss_classification_flat")
    hier_cat_loss = check_and_fix_inf_nan(hier_cat_loss, "loss_cls_hier_cat")
    hier_sub_loss = check_and_fix_inf_nan(
        hier_sub_loss,
        "loss_cls_hier_geom_subtype",
    )

    with torch.no_grad():
        log_probs = F.log_softmax(logits_flat, dim=-1)
        probs = log_probs.exp()
        pred = logits_flat.argmax(dim=-1)
        acc = (pred == gt_flat).float().mean()
        raw_pred = leaf_logits_flat.argmax(dim=-1)
        raw_acc = (raw_pred == gt_flat).float().mean()
        topk = min(5, K)
        _, top5 = logits_flat.topk(topk, dim=-1)
        acc5 = (top5 == gt_flat.unsqueeze(-1)).any(dim=-1).float().mean()

        shape_recall1 = logits_flat.new_zeros(())
        shape_recall5 = logits_flat.new_zeros(())
        same_subtype1 = logits_flat.new_zeros(())
        same_subtype5 = logits_flat.new_zeros(())
        acc5_subtype = logits_flat.new_zeros(())
        if cb_cos is not None:
            if hier_leaf_to_cat is not None:
                gt_cat_m = hier_leaf_to_cat[gt_flat]
                gate1 = hier_leaf_to_cat[pred] == gt_cat_m
                gate5 = hier_leaf_to_cat[top5] == gt_cat_m.unsqueeze(-1)
            else:
                gate1 = torch.ones(N, dtype=torch.bool, device=logits_flat.device)
                gate5 = torch.ones(N, topk, dtype=torch.bool, device=logits_flat.device)
            cos1 = cb_cos[pred, gt_flat].float()
            cos5 = cb_cos[top5, gt_flat.unsqueeze(-1)].float()
            shape_recall1 = ((cos1 >= shape_tau) & gate1).float().mean()
            shape_recall5 = (((cos5 >= shape_tau) & gate5).any(dim=-1)).float().mean()
        if have_sub:
            gt_sub_m = hier_leaf_to_sub[gt_flat]
            same_subtype1 = (hier_leaf_to_sub[pred] == gt_sub_m).float().mean()
            same_subtype5 = (
                (hier_leaf_to_sub[top5] == gt_sub_m.unsqueeze(-1)).any(dim=-1).float().mean()
            )
            pred_sub = hier_leaf_to_sub[pred]
            out_mask = hier_leaf_to_sub.unsqueeze(0) != pred_sub.unsqueeze(1)
            masked = logits_flat.masked_fill(out_mask, float("-inf"))
            _, top5s = masked.topk(topk, dim=-1)
            acc5_subtype = (top5s == gt_flat.unsqueeze(-1)).any(dim=-1).float().mean()

        cat_acc_flat = logits_flat.new_zeros(())
        sub_acc_flat = logits_flat.new_zeros(())
        acc_flat = raw_acc
        cat_nll_flat = logits_flat.new_zeros(())
        sub_nll_flat = logits_flat.new_zeros(())
        if have_cat:
            cat_p_f, sub_p_f, leaf_p_f = hierarchical_decode(
                leaf_logits_flat,
                hier_leaf_to_cat,
                hier_n_cat,
                hier_leaf_to_sub,
                hier_n_sub,
            )
            cat_acc_flat = (cat_p_f == gt_cat).float().mean()
            acc_flat = (leaf_p_f == gt_flat).float().mean()
            if sub_p_f is not None and have_sub:
                sub_acc_flat = (sub_p_f == gt_sub).float().mean()
        if have_cat or have_sub:
            probs_leaf_flat = F.softmax(leaf_logits_flat, dim=-1)
        if have_cat:
            P_cat_f = logits_flat.new_zeros(N, hier_n_cat)
            P_cat_f.index_add_(1, hier_leaf_to_cat, probs_leaf_flat)
            p_gt_f = P_cat_f.gather(1, gt_cat.unsqueeze(1)).squeeze(1).clamp(min=1e-8)
            cat_nll_flat = -(p_gt_f.log()).mean()
        if have_sub:
            P_sub_f = logits_flat.new_zeros(N, hier_n_sub)
            P_sub_f.index_add_(1, hier_leaf_to_sub, probs_leaf_flat)
            p_gt_f = P_sub_f.gather(1, gt_sub.unsqueeze(1)).squeeze(1).clamp(min=1e-8)
            sub_nll_flat = -(p_gt_f.log()).mean()

        cat_acc_c2f = logits_flat.new_zeros(())
        sub_acc_c2f = logits_flat.new_zeros(())
        acc_c2f = acc
        if have_factorized:
            cat_pred = category_log_probs.argmax(dim=-1)
            sub_pred = subtype_joint_log_probs.argmax(dim=-1)
            cat_acc_c2f = (cat_pred == gt_cat).float().mean()
            sub_acc_c2f = (sub_pred == gt_sub).float().mean()
            hier_cat_acc = cat_acc_c2f
            hier_sub_acc = sub_acc_c2f
        elif have_cat:
            cat_acc_c2f = cat_acc_flat
            sub_acc_c2f = sub_acc_flat
            acc_c2f = acc_flat
            hier_cat_acc = (
                hier_leaf_to_cat[raw_pred] == gt_cat
            ).float().mean()
            if have_sub:
                hier_sub_acc = (
                    hier_leaf_to_sub[raw_pred] == gt_sub
                ).float().mean()

        pred_bi = pred.reshape(B, I)
        gt_bi = gt_flat.reshape(B, I)
        unique_frac = logits_flat.new_tensor(
            [torch.unique(row).numel() / max(I, 1) for row in pred_bi],
            dtype=torch.float32,
        ).mean()
        gt_unique_frac = logits_flat.new_tensor(
            [torch.unique(row).numel() / max(I, 1) for row in gt_bi],
            dtype=torch.float32,
        ).mean()
        mode_frac = logits_flat.new_tensor(
            [torch.unique(row, return_counts=True)[1].max().item() / max(I, 1) for row in pred_bi],
            dtype=torch.float32,
        ).mean()
        pred_gt_overlap = logits_flat.new_tensor(
            [
                (row_pred[:, None] == row_gt[None, :]).any(dim=1).float().mean().item()
                for row_pred, row_gt in zip(pred_bi, gt_bi)
            ],
            dtype=torch.float32,
        ).mean()
        entropy_terms = torch.where(
            probs > 0,
            probs * log_probs,
            torch.zeros_like(probs),
        )
        entropy = -entropy_terms.sum(dim=-1).mean()
        effective_k = int(allowed_leaf_mask.sum().item())
        entropy = entropy / np.log(max(effective_k, 2))
        conf = probs.max(dim=-1).values.mean()

    diversity_loss = logits_flat.new_zeros(())
    if I > 1:
        temp = max(float(diversity_temperature), 1e-6)
        div_probs = F.softmax(logits_flat / temp, dim=-1).reshape(B, I, K)
        pair_sim = torch.bmm(div_probs, div_probs.transpose(1, 2))
        gt_bi_live = gt_flat.reshape(B, I)
        diff_gt = gt_bi_live[:, :, None] != gt_bi_live[:, None, :]
        tri = torch.triu(
            torch.ones(I, I, dtype=torch.bool, device=logits_flat.device),
            diagonal=1,
        )
        pair_mask = diff_gt & tri.unsqueeze(0)
        if pair_mask.any():
            diversity_loss = pair_sim[pair_mask].mean()
    diversity_loss = check_and_fix_inf_nan(diversity_loss, "loss_cls_diversity")

    return {
        "loss_cls": loss,
        "loss_semantic_hier": hier_cat_loss,
        "loss_geometry_hier": hier_sub_loss,
        "loss_classification_hier": loss,
        "acc_semantic_hier": cat_acc_c2f.detach(),
        "acc_geometry_hier": sub_acc_c2f.detach(),
        "acc_classification_hier": acc_c2f.detach(),
        "loss_semantic_flat": cat_nll_flat.detach(),
        "loss_geometry_flat": sub_nll_flat.detach(),
        "loss_classification_flat": flat_loss,
        "acc_semantic_flat": cat_acc_flat.detach(),
        "acc_geometry_flat": sub_acc_flat.detach(),
        "acc_classification_flat": acc_flat.detach(),
        "loss_cls_diversity": diversity_loss,
        "loss_cls_hier_cat": hier_cat_loss,
        "loss_cls_hier_geom_subtype": hier_sub_loss,
        "debug_cls_cat_acc": hier_cat_acc.detach(),
        "debug_cls_subtype_acc": hier_sub_acc.detach(),
        "debug_cls_shape_recall1": shape_recall1.detach(),
        "debug_cls_shape_recall5": shape_recall5.detach(),
        "debug_cls_same_subtype1": same_subtype1.detach(),
        "debug_cls_same_subtype5": same_subtype5.detach(),
        "debug_cls_acc5_subtype": acc5_subtype.detach(),
        "debug_cls_cat_acc_c2f": cat_acc_c2f.detach(),
        "debug_cls_subtype_acc_c2f": sub_acc_c2f.detach(),
        "debug_cls_acc_c2f": acc_c2f.detach(),
        "debug_cls_acc": raw_acc.detach(),
        "debug_cls_acc5": acc5.detach(),
        "debug_cls_unique_frac": unique_frac.detach(),
        "debug_gt_unique_frac": gt_unique_frac.detach(),
        "debug_cls_mode_frac": mode_frac.detach(),
        "debug_cls_pred_gt_overlap": pred_gt_overlap.detach(),
        "debug_cls_entropy": entropy.detach(),
        "debug_cls_conf": conf.detach(),
    }
