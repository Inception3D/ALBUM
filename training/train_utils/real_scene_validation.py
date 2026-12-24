from __future__ import annotations

from contextlib import contextmanager
import hashlib
import itertools
import json
import logging
import math
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
import torch
import torch.distributed as dist
import torch.nn.functional as F

from album.model.reference_bank import bind_reference_bank
from losses.layout import rot6d_to_rotmat


METRIC = "bbox_corner_l1_m"
METRIC_VERSION = "scan_obb_corner_assignment_l1_v1"
REAL_METRICS = (
    METRIC, "center_error_m", "aabb_iou", "mask_iou", "mask_iou_anchor",
    "mask_iou_support", "scene_count", "object_count", "mask_view_count",
    "seconds", "best_bbox_corner_l1_m", "best_step",
)
BANK_ATTRIBUTES = (
    "reference_bank", "_projection_bank_count", "_proj_depth_path",
    "_proj_rgb_path", "_proj_depth_mm", "_proj_rgb_mm", "_projection_libraries",
    "_orbit_projection_banks", "_orbit_projection_mixed",
    "_orthographic_orbit_banks", "_canonical_bound_bank_id",
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def panel_signature(manifest):
    content = {key: value for key, value in manifest.items() if key != "signature"}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def box_corners(bounds):
    bounds = np.asarray(bounds, dtype=np.float64)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or (bounds[1] <= bounds[0]).any():
        raise ValueError("Expected finite, nondegenerate canonical mesh bounds")
    choices = np.array(list(itertools.product((0, 1), repeat=3)))
    return np.where(choices, bounds[1], bounds[0])


def box_metrics(predicted, target):
    predicted, target = np.asarray(predicted), np.asarray(target)
    if predicted.shape != (8, 3) or target.shape != (8, 3):
        raise ValueError("Box metrics require two 8x3 corner arrays")
    if not np.isfinite(predicted).all() or not np.isfinite(target).all():
        raise ValueError("Nonfinite box prediction/target")
    cost = np.abs(predicted[:, None] - target[None]).mean(-1)
    rows, columns = linear_sum_assignment(cost)
    pmin, pmax = predicted.min(0), predicted.max(0)
    tmin, tmax = target.min(0), target.max(0)
    intersection = np.maximum(np.minimum(pmax, tmax) - np.maximum(pmin, tmin), 0).prod()
    union = (pmax - pmin).prod() + (tmax - tmin).prod() - intersection
    return {
        METRIC: float(cost[rows, columns].mean()),
        "center_error_m": float(np.linalg.norm(predicted.mean(0) - target.mean(0))),
        "aabb_iou": float(intersection / union) if union > 0 else 0.0,
    }


@contextmanager
def evaluation_state(model, bank_path, chunk_size=0):
    head = model.instance_latent_decoder
    missing = object()
    attributes = {key: getattr(head, key, missing) for key in BANK_ATTRIBUTES}
    modules = [(module, module.training) for module in model.modules()]
    chunks = [(module, module.chunk_size) for module in
              (getattr(model, "reference_encoder", None), head.reference_candidates)
              if module is not None and hasattr(module, "chunk_size")]
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    devices = sorted({parameter.device.index for parameter in model.parameters() if parameter.is_cuda})
    with torch.random.fork_rng(devices=devices):
        try:
            random.seed(20261020)
            np.random.seed(20261020)
            torch.random.default_generator.manual_seed(20261020)
            for device in devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(20261020)
            model.eval()
            bind_reference_bank(model, bank_path)
            for module, _ in chunks:
                module.chunk_size = 0
            yield
        finally:
            for key, value in attributes.items():
                if value is missing:
                    if hasattr(head, key):
                        delattr(head, key)
                else:
                    setattr(head, key, value)
            for module, value in chunks:
                module.chunk_size = value
            for module, training in modules:
                module.training = training
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)


def forward_inputs(data, scene, device, *, needs_intrinsics=False):
    rgb = torch.from_numpy(data["rgb_uint8"].copy()).to(device).float().movedim(-1, -3) / 255
    rgb = (rgb - rgb.new_tensor([.485, .456, .406])[:, None, None]) / rgb.new_tensor([.229, .224, .225])[:, None, None]
    inputs = {
        "x": rgb[None], "gt_id": None,
        "prompt_points": torch.from_numpy(data["prompt_points"].copy()).to(device)[None],
        "candidate_ids": torch.tensor(scene["candidate_ids"], device=device)[None],
    }
    if needs_intrinsics:
        intrinsics = torch.from_numpy(data["intrinsics"].copy()).to(device)
        if intrinsics.shape != (4, 3, 3) or not torch.isfinite(intrinsics).all():
            raise ValueError("ProjScore requires measured four-view intrinsics")
        inputs["intrinsics"] = intrinsics[None]
    return inputs


def mask_contact(rgb, predicted, target, points, labels):
    count, views, height, width = predicted.shape
    canvas = Image.new("RGB", (views * width, count * (height + 24)), "white")
    draw = ImageDraw.Draw(canvas)
    for index in range(count):
        for view in range(views):
            tile = rgb[view].astype(np.float32).copy()
            for mask, color in ((target[index, view], [20, 220, 70]),
                                (predicted[index, view], [240, 50, 210])):
                tile[mask] = tile[mask] * .55 + np.asarray(color) * .45
            image = Image.fromarray(tile.astype(np.uint8))
            if view == 0:
                x, y = points[index]
                ImageDraw.Draw(image).ellipse((x-4, y-4, x+4, y+4), fill="yellow", outline="black")
            y0 = index * (height + 24)
            canvas.paste(image, (view * width, y0 + 24))
            draw.text((view * width + 4, y0 + 5), f"{labels[index]} | view {view}", fill="black")
    return canvas


def box_edge_points(boxes, color):
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if (i ^ j) in (1, 2, 4)]
    t = np.linspace(0, 1, 32)[:, None]
    points = np.concatenate([box[i] * (1-t) + box[j] * t for box in boxes for i, j in edges])
    return np.concatenate([points, np.broadcast_to(color, points.shape)], axis=1).astype(np.float32)


class RealSceneEvaluator:
    def __init__(self, config):
        self.config = config
        self.path = Path(config["panel"])
        self.manifest = json.loads(self.path.read_text())
        manifest = self.manifest
        if manifest["schema"] != "real_scene_validation_v1" or manifest["metric_version"] != METRIC_VERSION:
            raise ValueError("Unsupported real-scene panel/metric")
        self.signature = panel_signature(manifest)
        if self.signature != manifest["signature"]:
            raise ValueError("Real-scene panel signature changed")
        if manifest["image_size"] != 224 or manifest["view_count"] != 4 or manifest["candidate_count"] != 20:
            raise ValueError("Real validation requires four 224px views and 20 candidates")
        if len(manifest["scenes"]) != manifest["scene_count"]:
            raise ValueError("Incomplete real-scene panel")
        if sum(len(scene["object_ids"]) for scene in manifest["scenes"]) != manifest["object_count"]:
            raise ValueError("Incomplete real-scene object list")
        for file in manifest["files"]:
            if sha256(self.path.parent / file["path"]) != file["sha256"]:
                raise ValueError(f"Changed real-scene input: {file['path']}")
        original_bank_path = str(self.path.parent / manifest["reference_bank"])
        self.bank_path = original_bank_path
        bank_meta = torch.load(self.bank_path, map_location="cpu", weights_only=False)
        if sha256(bank_meta["projection_meta"]) != manifest["provenance"]["projection_meta_sha256"]:
            raise ValueError("Real-scene projection metadata changed")
        if config.get("reference_bank"):
            override = torch.load(config["reference_bank"], map_location="cpu", weights_only=False)
            if config.get("reference_appearance") == "white_mesh":
                from data.ase_front_defaults import require_white_ase_reference
                if config.get("reference_bank_sha256") != sha256(config["reference_bank"]):
                    raise ValueError("White real-scene reference manifest changed")
                require_white_ase_reference(config["reference_bank"], original_bank_path)
            else:
                original = dict(bank_meta)
                original.pop("projection_meta", None)
                checked = dict(override)
                checked.pop("projection_meta", None)
                if config.get("reference_appearance") == "textured_rgb":
                    if config.get("reference_bank_sha256") != sha256(config["reference_bank"]):
                        raise ValueError("Textured real-scene reference manifest changed")
                    annotations = ("source_rgb_meta_sha256", "reference_texture_promotion",
                        "reference_repair_version", "repaired_code_ids", "validation",
                        "prior_manifest_preserved", "prior_reference_validation")
                    for key in annotations:
                        original.pop(key, None)
                        checked.pop(key, None)
                if checked != original:
                    raise ValueError("Real-scene bank override may change only projection_meta")
            self.bank_path = str(config["reference_bank"])

    @torch.no_grad()
    def evaluate(self, model, device, output_dir, *, amp_dtype=torch.bfloat16,
                 forward=None, save_visuals=True, fixed_anchor_assets=False):
        start = time.perf_counter()
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        device = torch.device(device)
        rows, media, scenes = [], {}, []
        head = model.instance_latent_decoder
        if self.config.get("reference_appearance") == "white_mesh" and head.layout_projection_enabled:
            raise ValueError("White reference ablation currently requires disabled layout projections")
        pose = getattr(head, "pose_search", None)
        needs_intrinsics = getattr(pose, "candidate_evidence", None) == "projected_view0"
        if getattr(model, "point_crop_scales", ()):
            raise ValueError("This fixed real-scene panel matches the SAM-V no-crop recipe")
        canonical_cache=None
        if getattr(head,'layout_query_protocol','legacy_match_v1')=='canonical_rgb_xyz_direction_vit3_v1':
            from album.model.canonical_layout import CanonicalLayoutCache
            canonical_cache=CanonicalLayoutCache(head.canonical_layout_cache)
        with evaluation_state(model, self.bank_path, 0):
            bank_uids = head.reference_bank.meta["asset_uids"]
            for code, asset in self.manifest["assets"].items():
                if bank_uids[int(code)] != asset["asset_uid"]:
                    raise ValueError(f"Real-scene candidate/bank row mismatch: {code}")
            for scene_index, scene in enumerate(self.manifest["scenes"]):
                sid = scene["scene_id"]
                with np.load(self.path.parent / scene["input"]) as source:
                    data = {key: source[key] for key in source.files}
                with np.load(self.path.parent / scene["target"]) as source:
                    targets = {key: source[key] for key in source.files}
                inputs = forward_inputs(data, scene, device, needs_intrinsics=needs_intrinsics)
                if canonical_cache is not None:
                    selected_bank=head._canonical_bound_bank_id
                    from album.model.canonical_layout import prepare_runtime_references
                    prepare_runtime_references(model,inputs,canonical_cache)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    output = model(**inputs) if forward is None else forward(model, inputs, scene, targets)
                count = len(scene["object_ids"])
                layout = output["layout"].float()[0]
                logits = output["candidate_logits"].float()[0]
                masks = output["cls_mask_logits"].float()[0]
                if layout.shape != (count, 10) or logits.shape != (count, 20) or masks.shape[:2] != (count, 4):
                    raise ValueError(f"Unexpected real-scene output shapes: {sid}")
                if not all(torch.isfinite(value).all() for value in (layout, logits, masks)) or not (layout[:, 3] > 0).all():
                    raise ValueError(f"Nonfinite/invalid real-scene prediction: {sid}")
                codes = np.asarray(scene["candidate_ids"])[logits.argmax(-1).cpu().numpy()]
                rotation = rot6d_to_rotmat(layout[:, 4:10]).cpu().numpy()
                layout_np = layout.cpu().numpy()
                def canonical_corners(code):
                    corners=box_corners(self.manifest['assets'][str(code)]['bounds'])
                    if canonical_cache is not None:
                        from album.model.canonical64_protocol import transform_points
                        old=canonical_cache.banks[selected_bank]['transforms'][int(code)].numpy()
                        corners=transform_points(corners,np.linalg.inv(old))
                    return corners
                predicted_boxes = np.stack([
                    canonical_corners(code) @ rotation[i].T * layout_np[i, 3] + layout_np[i, :3]
                    for i, code in enumerate(codes)
                ])
                prediction = F.interpolate(masks.sigmoid(), size=(224, 224), mode="bilinear", align_corners=False).cpu().numpy() >= .5
                target_masks = targets["masks"].astype(bool)
                if target_masks.shape != prediction.shape or targets["boxes"].shape != (count, 8, 3):
                    raise ValueError(f"Real-scene targets do not align: {sid}")
                intersection = (prediction & target_masks).sum((-1, -2))
                union = (prediction | target_masks).sum((-1, -2))
                iou = np.divide(intersection, union, out=np.ones_like(union, dtype=float), where=union > 0)
                scene_rows = []
                for index, object_id in enumerate(scene["object_ids"]):
                    row = dict(scene_id=sid, object_id=object_id, pred_asset_id=int(codes[index]),
                               layout=layout_np[index].tolist(), mask_iou_views=iou[index].tolist(),
                               **box_metrics(predicted_boxes[index], targets["boxes"][index]))
                    scene_rows.append(row)
                    rows.append(row)
                if save_visuals:
                    contact = mask_contact(data["rgb_uint8"], prediction, target_masks,
                                           data["prompt_points"], scene["labels"])
                    image_path = output_dir / f"{sid}_masks.jpg"
                    contact.save(image_path, quality=90)
                    edges = np.concatenate([box_edge_points(targets["boxes"], [30, 220, 70]),
                                            box_edge_points(predicted_boxes, [240, 70, 210])])
                    np.save(output_dir / f"{sid}_boxes.npy", edges)
                    if scene_index < int(self.config.get("visual_scene_count", 2)):
                        import wandb
                        media[f"real_val/masks/{sid}"] = wandb.Image(str(image_path), caption="GT scan masks: green; predicted masks: magenta; click: yellow")
                        media[f"real_val/boxes/{sid}"] = wandb.Object3D(edges)
                scenes.append(dict(scene_id=sid, objects=scene_rows,
                                   predicted_boxes=predicted_boxes.tolist(), target_boxes=targets["boxes"].tolist()))
                logging.info("Real validation: scene %s (%d/%d)", sid, scene_index + 1, self.manifest["scene_count"])
                del output, inputs, layout, logits, masks
        if canonical_cache is not None:canonical_cache.close()
        mask_ious = np.array([row["mask_iou_views"] for row in rows])
        metrics = {f"real_val/{key}": float(np.mean([row[key] for row in rows]))
                   for key in (METRIC, "center_error_m", "aabb_iou")}
        metrics.update({
            "real_val/mask_iou": float(mask_ious.mean()),
            "real_val/mask_iou_anchor": float(mask_ious[:, 0].mean()),
            "real_val/mask_iou_support": float(mask_ious[:, 1:].mean()),
            "real_val/scene_count": len(scenes), "real_val/object_count": len(rows),
            "real_val/mask_view_count": mask_ious.size, "real_val/seconds": time.perf_counter() - start,
        })
        result = dict(panel=str(self.path), signature=self.signature, metric_version=METRIC_VERSION,
                      gt_kind="partial scan OBB; not complete-shape GT",
                      predicted_id_only=not fixed_anchor_assets,
                      fixed_anchor_assets=fixed_anchor_assets,
                      intrinsics_in_forward=needs_intrinsics, metrics=metrics, scenes=scenes)
        (output_dir / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return metrics, media


def restore_layout_best(checkpoint, metric):
    previous_metric = checkpoint.get("best_val_layout_metric", "loss_layout_meshl1")
    score = float(checkpoint.get("best_val_layout_score", math.inf))
    return score if previous_metric == metric and math.isfinite(score) else math.inf


def update_real_best(previous, *, signature, score, step, layout_has_trained):
    identity = {"panel_signature": signature, "metric": METRIC, "metric_version": METRIC_VERSION}
    state = dict(previous or {})
    if any(state.get(key) != value for key, value in identity.items()):
        state = dict(identity, score=math.inf, step=None)
    if not math.isfinite(state["score"]):
        state.update(score=math.inf, step=None)
    improved = layout_has_trained and math.isfinite(score) and score < state["score"]
    if improved:
        state.update(score=float(score), step=int(step))
    return state, improved


def run_real_validation(trainer):
    config = getattr(trainer, "real_validation_conf", None)
    if not config or not config.get("enabled", False):
        return
    step = int(trainer.steps["train"])
    frequency = int(config.get("every_n_validations", 1))
    if frequency < 1:
        raise ValueError("real_validation.every_n_validations must be positive")
    if getattr(trainer, "_last_real_val_train_step", None) == step:
        return
    if (getattr(trainer, "_val_pass_idx", 0) + 1) % frequency:
        return
    payload = [None]
    media = {}
    if trainer.rank == 0:
        try:
            evaluator = getattr(trainer, "_real_scene_evaluator", None)
            if evaluator is None:
                evaluator = trainer._real_scene_evaluator = RealSceneEvaluator(config)
            model = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
            directory = Path(trainer.logging_conf.log_dir) / "real_validation" / f"step_{step:08d}"
            metrics, media = evaluator.evaluate(model, trainer.device, directory)
            payload[0] = dict(metrics=metrics, signature=evaluator.signature)
        except Exception as error:
            logging.exception("Real-scene validation failed")
            payload[0] = dict(error=f"{type(error).__name__}: {error}")
    if dist.is_available() and dist.is_initialized():
        dist.broadcast_object_list(payload, src=0)
    if "error" in payload[0]:
        raise RuntimeError(f"Real-scene validation failed: {payload[0]['error']}")
    metrics = payload[0]["metrics"]
    stage = getattr(trainer, "layout_training_stage", None)
    state, improved = update_real_best(
        getattr(trainer, "best_real_layout", None), signature=payload[0]["signature"],
        score=metrics[f"real_val/{METRIC}"], step=step,
        layout_has_trained=stage is None or step > stage.classification_steps,
    )
    trainer.best_real_layout = state
    trainer._last_real_val_train_step = step
    if improved:
        trainer.save_checkpoint(trainer.epoch, checkpoint_names=["best_real_layout"])
    if trainer.rank == 0:
        if math.isfinite(state["score"]):
            metrics["real_val/best_bbox_corner_l1_m"] = state["score"]
            metrics["real_val/best_step"] = state["step"]
        trainer.wandb_writer.log_dict({**metrics, **media}, step)
        path = Path(trainer.logging_conf.log_dir) / "real_validation" / "metrics.jsonl"
        with path.open("a") as stream:
            stream.write(json.dumps(dict(train_step=step, panel_signature=payload[0]["signature"],
                                         improved=improved, **metrics), allow_nan=False) + "\n")
        logging.info("Real validation %s=%.6f m; best=%.6f at step %s%s",
                     METRIC, metrics[f"real_val/{METRIC}"], state["score"], state["step"],
                     " -> best_real_layout.pt" if improved else "")
