from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping
import torch
import torch.nn.functional as F
from train_utils.general import check_and_fix_inf_nan

_CODEBOOK_POINT_BANK: dict[str, torch.Tensor] = {}
_SYMMETRY_TABLES: dict[str, dict[str, torch.Tensor]] = {}
MESH_LOSS_MODES = ("chamfer", "l1", "symmin_l1")


def rot6d_to_rotmat(r6d: torch.Tensor) -> torch.Tensor:
    a1 = r6d[..., 0:3]
    a2 = r6d[..., 3:6]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def get_codebook_point_bank(path: str | Path) -> torch.Tensor:
    key = str(path)
    bank = _CODEBOOK_POINT_BANK.get(key)
    if bank is None:
        payload = torch.load(key, map_location="cpu", mmap=True, weights_only=False)
        bank = payload["points"]
        _CODEBOOK_POINT_BANK[key] = bank
        print(f"[loss] Loaded mesh-point bank {key}: {tuple(bank.shape)} {bank.dtype}")
    return bank


def get_symmetry_table(path: str | Path) -> dict[str, torch.Tensor]:
    key = str(path)
    table = _SYMMETRY_TABLES.get(key)
    if table is None:
        payload = torch.load(key, map_location="cpu", weights_only=False)
        if payload.get("schema") not in ("layout_symmetry_v1", "layout_yaw_symmetry_v2"):
            raise ValueError(f"Not a layout symmetry table: {key}")
        rotations, count = payload["rotations"].float(), payload["count"].long()
        if not torch.allclose(rotations[:, 0], torch.eye(3).expand_as(rotations[:, 0]), atol=1e-5):
            raise ValueError(f"Symmetry element 0 must be the identity: {key}")
        if payload["num_assets"] != payload["bank_num_assets"]:
            raise ValueError(f"Symmetry table covers a partial bank: {key}")
        continuous = payload.get('continuous_z', torch.zeros_like(count, dtype=torch.bool)).bool()
        if continuous.shape != count.shape or (count < 1).any() or (count > rotations.shape[1]).any():
            raise ValueError(f"Invalid symmetry counts/continuous mask: {key}")
        bank_path = Path(payload['bank_path'])
        if not bank_path.is_absolute():
            relative = Path(key).resolve().parent / bank_path
            bank_path = relative if relative.exists() else bank_path
        bank_path = bank_path.resolve()
        if payload.get('schema') == 'layout_yaw_symmetry_v2':
            import hashlib
            bank = torch.load(bank_path, map_location='cpu', mmap=True, weights_only=False)
            names = list(bank.get('names', []))
            digest = hashlib.sha256('\n'.join(map(str, names)).encode()).hexdigest() if names else None
            if digest != payload.get('names_sha256') or len(bank['points']) != len(count):
                raise ValueError(f"Symmetry table asset ordering does not match its bank: {key}")
            if payload.get('axis') != 'canonical_z' or payload['tilt'].any():
                raise ValueError(f"V2 supports canonical-Z symmetries only: {key}")
        table = {"rotations": rotations, "count": count, "tilt": payload["tilt"].bool(),
                 "continuous_z": continuous, "bank_path": str(bank_path)}
        _SYMMETRY_TABLES[key] = table
        print(f"[loss] Loaded symmetry table {key}: {tuple(rotations.shape[:2])}, "
              f"asymmetric {float(((count == 1) & ~continuous).float().mean()):.1%}")
    return table


def _symmetry_metadata(
    batch: Mapping[str, Any],
    pred_layout: torch.Tensor,
    table_path: str | Mapping,
    points_path: str | Mapping,
    allow_tilt: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gt_ids = batch["gt_id"]
    if isinstance(table_path, Mapping):
        from album.model.bank_routing import bank_groups
        tables = {str(k): v for k, v in table_path.items()}
        points = {str(k): v for k, v in points_path.items()}
        groups = []
        for key, indices in bank_groups(batch.get("bank_ids"), len(gt_ids), tables):
            device_indices = indices.to(gt_ids.device)
            groups.append((device_indices, *_symmetry_metadata(
                {"gt_id": gt_ids[device_indices]}, pred_layout[device_indices],
                tables[key], points[key], allow_tilt,
            )))
        width = max(group[1].shape[-3] for group in groups)
        rotations = torch.eye(3, device=pred_layout.device).repeat(*gt_ids.shape, width, 1, 1)
        valid = torch.zeros((*gt_ids.shape, width), dtype=torch.bool, device=pred_layout.device)
        continuous = torch.zeros(gt_ids.shape, dtype=torch.bool, device=pred_layout.device)
        for device_indices, group_rotations, group_valid, group_continuous in groups:
            rotations[device_indices, :, :group_rotations.shape[-3]] = group_rotations
            valid[device_indices, :, :group_valid.shape[-1]] = group_valid
            continuous[device_indices] = group_continuous
        return rotations, valid, continuous
    table = get_symmetry_table(table_path)
    if Path(table["bank_path"]).resolve() != Path(str(points_path)).resolve():
        raise ValueError(f"Symmetry table {table_path} was built for {table['bank_path']}, "
                         f"not {points_path}")
    ids = gt_ids.detach().to("cpu", torch.long)
    n_assets, width = table["rotations"].shape[:2]
    in_range = (ids >= 0) & (ids < n_assets)
    safe = ids.clamp(0, n_assets - 1)
    valid = torch.arange(width) < table["count"][safe].unsqueeze(-1)
    if not allow_tilt:
        valid &= ~table["tilt"][safe]
    valid &= in_range.unsqueeze(-1) | (torch.arange(width) == 0)
    rotations = table["rotations"][safe]
    continuous = table['continuous_z'][safe] & in_range
    used_width = int(torch.where(valid, torch.arange(width) + 1, 0).max())
    return (rotations[..., :used_width, :, :].to(pred_layout.device),
            valid[..., :used_width].to(pred_layout.device), continuous.to(pred_layout.device))


def _symmetry_candidates(batch, pred_layout, table_path, points_path, allow_tilt):
    return _symmetry_metadata(batch, pred_layout, table_path, points_path, allow_tilt)[:2]


def _continuous_z_swing(relative: torch.Tensor) -> torch.Tensor:
    axis = relative[..., :, 2]
    x, y, c = axis.unbind(-1)
    zero = torch.zeros_like(c)
    skew = torch.stack((zero, zero, x, zero, zero, y, -x, -y, zero), -1).reshape(*c.shape, 3, 3)
    identity = torch.eye(3, device=relative.device, dtype=relative.dtype).expand_as(relative)
    direction = F.normalize(torch.stack((-y, x, zero), -1), dim=-1, eps=1e-8)
    outer = direction[..., :, None] * direction[..., None, :]
    swing = c[..., None, None] * identity + skew + (1. - c)[..., None, None] * outer
    half_turn = torch.diag(relative.new_tensor([1., -1., -1.])).expand_as(relative)
    antipodal = (x.square() + y.square() < 1e-12) & (c < 0)
    return torch.where(antipodal[..., None, None], half_turn, swing)


def rotation_geodesic_angles(pred_rot6d: torch.Tensor, gt_rot6d: torch.Tensor) -> torch.Tensor:
    with torch.autocast(device_type=pred_rot6d.device.type, enabled=False):
        relative = rot6d_to_rotmat(gt_rot6d.float()).transpose(-1, -2) @ rot6d_to_rotmat(pred_rot6d.float())
        skew = torch.stack((relative[..., 2, 1] - relative[..., 1, 2],
                            relative[..., 0, 2] - relative[..., 2, 0],
                            relative[..., 1, 0] - relative[..., 0, 1]), dim=-1)
        sine = 0.5 * torch.linalg.vector_norm(skew, dim=-1)
        cosine = 0.5 * (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0)
        return torch.atan2(sine, cosine)


def _zero_result(reference: torch.Tensor) -> dict[str, torch.Tensor]:
    zero = reference.new_zeros(())
    return {
        "loss_layout": zero,
        "loss_layout_center": zero,
        "loss_layout_scale": zero,
        "loss_layout_rot": zero,
        "loss_layout_floor_rot": zero,
        "loss_layout_yaw": zero,
        "loss_layout_chamfer": zero,
        "loss_layout_meshl1": zero,
        "loss_layout_basis_err": zero,
        "loss_layout_basis_obs": zero,
        "loss_layout_basis_valid_frac": zero,
        "loss_layout_basis_count_mean": zero,
        "loss_layout_candidate_chamfer": zero,
        "loss_layout_candidate_best_idx": zero,
        "loss_layout_candidate_score": zero,
        "loss_layout_rel_center": zero,
        "loss_layout_rel_scale": zero,
        "loss_layout_rel_rot": zero,
        "loss_layout_rel_pose": zero,
        "loss_layout_rel_pose_center": zero,
        "loss_layout_rel_pose_center_raw_l2": zero,
        "loss_layout_rel_pose_center_raw_mse": zero,
        "loss_layout_rel_pose_scale": zero,
        "loss_layout_rel_pose_rot": zero,
        "loss_layout_rel_pose_conf": zero,
        "loss_layout_rel_pose_conf_mean": zero,
    }


def _basis_diagnostics(
    predictions: Mapping[str, Any],
    batch: Mapping[str, Any],
    pred_layout: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    basis_loss = pred_layout.new_zeros(())
    valid_fraction = pred_layout.new_zeros(())
    count_mean = pred_layout.new_zeros(())
    basis = predictions.get("layout_pred_basis")
    if pred_layout.ndim != 3 or basis is None:
        return basis_loss, valid_fraction, count_mean

    basis = basis.to(device=pred_layout.device, dtype=pred_layout.dtype)
    valid = predictions.get("layout_basis_valid")
    if valid is None:
        valid = torch.ones(basis.shape[:2], device=pred_layout.device, dtype=torch.bool)
        valid_fraction = pred_layout.new_tensor(1.0)
    else:
        valid = valid.to(device=pred_layout.device, dtype=torch.bool)
        valid_fraction = valid.float().mean().detach()

    count = predictions.get("layout_pred_basis_count")
    if count is not None:
        count = count.to(device=pred_layout.device, dtype=pred_layout.dtype)
        count_mean = (count[valid].mean() if valid.any() else count.mean()).detach()

    observed = batch.get("obs_centroid")
    if observed is not None:
        observed = observed.to(device=pred_layout.device, dtype=pred_layout.dtype)
        observed_valid = batch.get("obs_instance_valid")
        if observed_valid is not None:
            valid = valid & observed_valid.to(device=pred_layout.device, dtype=torch.bool)
        error = (basis - observed).norm(dim=-1)
        basis_loss = error[valid].mean() if valid.any() else error.mean()
    return (
        check_and_fix_inf_nan(basis_loss, "loss_layout_basis_obs"),
        valid_fraction,
        count_mean,
    )


def _canonical_points(
    batch: Mapping[str, Any],
    pred_layout: torch.Tensor,
    codebook_points_path: str,
    codebook_points_subsample: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    gt_ids = batch.get("gt_id")
    if gt_ids is None:
        return None, None
    if isinstance(codebook_points_path, Mapping):
        from album.model.bank_routing import bank_groups
        paths = {str(k): v for k, v in codebook_points_path.items()}
        points = valid = None
        for key, indices in bank_groups(batch.get("bank_ids"), len(gt_ids), paths):
            device_indices = indices.to(gt_ids.device)
            group_points, group_valid = _canonical_points(
                {"gt_id": gt_ids[device_indices]}, pred_layout[device_indices],
                paths[key], codebook_points_subsample,
            )
            if points is None:
                points = group_points.new_empty((len(gt_ids), *group_points.shape[1:]))
                valid = group_valid.new_empty((len(gt_ids), *group_valid.shape[1:]))
            if group_points.shape[1:] != points.shape[1:]:
                raise ValueError("Mesh-point libraries must yield equal subsample sizes")
            points[device_indices] = group_points
            valid[device_indices] = group_valid
        return points, valid
    bank = get_codebook_point_bank(codebook_points_path)
    ids = gt_ids.detach().to("cpu", torch.long)
    rows = bank[ids.clamp(0, bank.shape[0] - 1).reshape(-1)]
    n_points = rows.shape[1]
    keep = int(codebook_points_subsample)
    if 0 < keep < n_points:
        rows = rows[:, torch.randperm(n_points)[:keep]]
    points = rows.to(device=pred_layout.device, dtype=torch.float32).reshape(*ids.shape, -1, 3)
    valid_ids = (gt_ids >= 0) & (gt_ids < bank.shape[0])
    valid = (
        valid_ids.unsqueeze(-1).expand(*ids.shape, points.shape[-2]).to(device=pred_layout.device)
    )
    return points, valid


def canonical_rotation_mesh_loss(
    pred_layout: torch.Tensor,
    gt_layout: torch.Tensor,
    points: torch.Tensor,
    valid: torch.Tensor,
    clamp: float,
    mode: str = "chamfer",
    symmetry_rotations: torch.Tensor | None = None,
    symmetry_valid: torch.Tensor | None = None,
    symmetry_continuous_z: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if mode not in MESH_LOSS_MODES:
        raise ValueError(f"Unsupported canonical mesh loss mode: {mode}")
    if mode == "symmin_l1" and (symmetry_rotations is None or symmetry_valid is None):
        raise ValueError("symmin_l1 requires per-instance symmetry rotations")
    with torch.autocast(device_type=pred_layout.device.type, enabled=False):
        batch_size, n_instances = pred_layout.shape[:2]
        pred = pred_layout.float()
        target = gt_layout.float()
        pred_rot = rot6d_to_rotmat(pred[..., 4:10].reshape(batch_size * n_instances, 6)).reshape(
            batch_size, n_instances, 3, 3
        )
        target_rot = rot6d_to_rotmat(
            target[..., 4:10].reshape(batch_size * n_instances, 6)
        ).reshape(batch_size, n_instances, 3, 3)
        relative_rot = torch.matmul(target_rot.transpose(-1, -2), pred_rot)
        placed_pred = torch.einsum("bipq,binq->binp", relative_rot, points)
        placed_target = points
        mask = valid.float()
        point_count = mask.sum(dim=-1)
        if mode == "l1":
            distances = (placed_pred - placed_target).abs().mean(dim=-1)
            distances = distances.clamp_max(float(clamp))
            per_instance = (distances * mask).sum(dim=-1) / point_count.clamp_min(1.0)
            loss = (distances * mask).sum() / mask.sum().clamp_min(1.0)
        elif mode == "symmin_l1":
            errors = []
            for start in range(0, symmetry_rotations.shape[2], 8):
                targets = torch.einsum("bimpq,binq->bimnp", symmetry_rotations[:, :, start:start+8].float(), points)
                distances = (placed_pred.unsqueeze(2) - targets).abs().mean(dim=-1).clamp_max(float(clamp))
                errors.append((distances * mask.unsqueeze(2)).sum(-1) / point_count.clamp_min(1.0).unsqueeze(-1))
            per_candidate = torch.cat(errors, dim=-1)
            usable = symmetry_valid.clone()
            usable[..., 0] = True
            per_instance = per_candidate.masked_fill(~usable, float("inf")).min(dim=-1).values
            if symmetry_continuous_z is not None:
                swing_points = torch.einsum('bipq,binq->binp', _continuous_z_swing(relative_rot), points)
                swing_distances = (swing_points - points).abs().mean(-1).clamp_max(float(clamp))
                swing_error = (swing_distances * mask).sum(-1) / point_count.clamp_min(1.)
                per_instance = torch.where(symmetry_continuous_z, swing_error, per_instance)
            loss = (per_instance * point_count).sum() / mask.sum().clamp_min(1.0)
        else:
            distances = torch.cdist(placed_pred, placed_target)
            invalid = ~valid
            pred_to_target = distances.masked_fill(invalid.unsqueeze(-2), 1e6).min(dim=-1).values
            target_to_pred = distances.masked_fill(invalid.unsqueeze(-1), 1e6).min(dim=-2).values
            pred_to_target = pred_to_target.clamp_max(float(clamp))
            target_to_pred = target_to_pred.clamp_max(float(clamp))
            per_instance = 0.5 * (
                (pred_to_target * mask).sum(dim=-1)
                + (target_to_pred * mask).sum(dim=-1)
            ) / point_count.clamp_min(1.0)
            loss = 0.5 * (
                (pred_to_target * mask).sum() + (target_to_pred * mask).sum()
            ) / mask.sum().clamp_min(1.0)
    return (
        check_and_fix_inf_nan(
            loss.to(pred_layout.dtype),
            "loss_layout_mesh",
        ),
        per_instance.to(pred_layout.dtype),
    )


def pose_selection_regret(scores, errors, tolerance, *, temperature=1., cost_scale=.1):
    if not 0 < float(cost_scale) < float('inf'):
        raise ValueError('pose_search.regret_scale must be finite and positive')
    if not 0 < float(temperature) < float('inf'):
        raise ValueError('pose_search.score_temperature must be finite and positive')
    quality = errors.detach().float()
    costs = (quality - quality.min(-1, keepdim=True).values
             - tolerance.detach().float()[..., None]).clamp_min(0.) / float(cost_scale)
    return (F.softmax(scores.float() / float(temperature), dim=-1) * costs).sum(-1)


def pose_search_supervision(predictions, gt_layout, points, valid, clamp, config,
                            mode='l1', symmetry_rotations=None, symmetry_valid=None,
                            symmetry_continuous_z=None):
    candidates = predictions['layout_candidates']
    batch, instances, count = candidates.shape[:3]

    def errors(layouts):
        k = layouts.shape[2]
        def repeat(value):
            return (None if value is None else value[:, :, None].expand(
                -1, -1, k, *([-1] * (value.ndim - 2))).reshape(batch, instances * k, *value.shape[2:]))
        return canonical_rotation_mesh_loss(
            layouts.reshape(batch, instances * k, 10),
            gt_layout[:, :, None].expand(-1, -1, k, -1).reshape(batch, instances * k, 10),
            points[:, :, None].expand(-1, -1, k, -1, -1).reshape(batch, instances * k, -1, 3),
            valid[:, :, None].expand(-1, -1, k, -1).reshape(batch, instances * k, -1),
            clamp, mode=mode, symmetry_rotations=repeat(symmetry_rotations),
            symmetry_valid=repeat(symmetry_valid),
            symmetry_continuous_z=repeat(symmetry_continuous_z))[1].reshape(batch, instances, k)

    base_errors = errors(predictions['layout_base'][:, :, None]).squeeze(-1)
    candidate_errors = errors(candidates)
    rank_loss = str(config.get('rank_loss', 'pairwise'))
    if rank_loss not in ('pairwise', 'set_ce'):
        raise ValueError('pose_search.rank_loss must be pairwise or set_ce')
    regret_weight = float(config.get('regret_weight', 0.))
    if not 0 <= regret_weight < float('inf'):
        raise ValueError('pose_search.regret_weight must be finite and nonnegative')
    if regret_weight and rank_loss != 'set_ce':
        raise ValueError('Selection regret requires symmetry-aware set_ce labels')
    with torch.no_grad():
        initial_errors = errors(predictions['layout_candidates_initial'])
        top_k = min(int(config.get('refine_top_k', 2)), count)
        if top_k < 1:
            raise ValueError('pose_search.refine_top_k must be positive')
        local_indices = initial_errors.topk(top_k, dim=-1, largest=False).indices
        quality = candidate_errors.detach()
        symmetric = torch.zeros_like(quality[..., 0], dtype=torch.bool)
        if mode == 'symmin_l1':
            symmetric = symmetry_valid.sum(-1) > 1
            if symmetry_continuous_z is not None:
                symmetric = symmetric | symmetry_continuous_z
        positive = torch.zeros_like(quality, dtype=torch.bool).scatter_(
            -1, quality.topk(top_k, dim=-1, largest=False).indices, True)
        gap = float(config.get('rank_error_gap', .005))
        if not 0 <= gap < float('inf'):
            raise ValueError('pose_search.rank_error_gap must be finite and nonnegative')
        if rank_loss == 'set_ce':
            asymmetric_gap = float(config.get('asymmetric_error_gap', .001))
            if not 0 <= asymmetric_gap <= gap:
                raise ValueError('asymmetric_error_gap must lie between zero and rank_error_gap')
            tolerance = torch.where(symmetric, gap, asymmetric_gap)
            positive = quality <= quality.min(-1, keepdim=True).values + tolerance[..., None]
        elif mode == 'symmin_l1':
            equivalent_positive = quality <= quality.min(-1, keepdim=True).values + gap
            positive = torch.where(symmetric[..., None], equivalent_positive, positive)
        pairs = positive.unsqueeze(-1) & (quality.unsqueeze(-2) - quality.unsqueeze(-1) > gap)
        usable = valid.any(-1)
        pairs &= usable[..., None, None]
        refine_mask = torch.zeros_like(positive).scatter_(-1, local_indices, True)
        if bool(config.get('refine_symmetry_equivalents', False)):
            equivalent_initial = initial_errors <= initial_errors.min(-1, keepdim=True).values + gap
            refine_mask |= symmetric[..., None] & equivalent_initial
    if bool(config.get('refine_symmetry_equivalents', False)):
        refine_errors = (candidate_errors * refine_mask).sum(-1) / refine_mask.sum(-1).clamp_min(1)
    else:
        refine_errors = candidate_errors.gather(-1, local_indices).mean(-1)
    scores = predictions['pose_scores'].float()
    pair_count = pairs.sum(dim=(-1, -2))
    if rank_loss == 'set_ce':
        temperature = float(config.get('score_temperature', 1.))
        if not 0 < temperature < float('inf'):
            raise ValueError('pose_search.score_temperature must be finite and positive')
        logits = scores / temperature
        log_probability = F.log_softmax(logits, dim=-1)
        rank_errors = -torch.logsumexp(log_probability.masked_fill(~positive, -float('inf')), dim=-1)
        rank_errors = rank_errors.clamp_min(0.)
        rank_errors = torch.where(positive.all(-1), scores.sum(-1) * 0., rank_errors)
        rank_errors = rank_errors.masked_fill(~usable, 0.)
    else:
        score_difference = scores.unsqueeze(-1) - scores.unsqueeze(-2)
        rank_values = F.relu(float(config.get('rank_margin', .1)) - score_difference)
        rank_errors = (rank_values * pairs).sum(dim=(-1, -2)) / pair_count.clamp_min(1)
    weights = [float(config.get(key, default)) for key, default in (
        ('base_weight', .5), ('refine_weight', 1.), ('rank_weight', .2))]
    if any(weight <= 0 for weight in weights):
        raise ValueError('Pose search requires positive base, refinement and ranking weights')
    auxiliary = weights[0] * base_errors + weights[1] * refine_errors + weights[2] * rank_errors
    regret_errors = torch.zeros_like(rank_errors)
    if regret_weight:
        regret_errors = pose_selection_regret(
            scores, quality, tolerance, temperature=temperature,
            cost_scale=float(config.get('regret_scale', .1))).masked_fill(~usable, 0.)
        auxiliary = auxiliary + regret_weight * regret_errors
    with torch.no_grad():
        oracle = quality.min(-1).values
        selected = quality.gather(-1, predictions['pose_selected_index'][..., None]).squeeze(-1)
        def valid_mean(value):
            return (value * usable).sum() / usable.sum().clamp_min(1)
        metrics = {
            'pose_oracle_meshl1': valid_mean(oracle),
            'pose_selection_gap': valid_mean(selected - oracle),
            'pose_top1_match': valid_mean((selected <= oracle + gap).float()),
            'pose_rank_pairs': valid_mean(pair_count.float()),
            'pose_refine_improvement': valid_mean(initial_errors.min(-1).values - oracle),
        }
        if mode == 'symmin_l1':
            metrics['pose_positive_candidates'] = valid_mean(positive.sum(-1).float())
            metrics['pose_initial_oracle_meshl1'] = valid_mean(initial_errors.min(-1).values)
        if rank_loss == 'set_ce':
            set_hit = positive.gather(-1, predictions['pose_selected_index'][..., None]).squeeze(-1)
            metrics['pose_selection_set_hit'] = valid_mean(set_hit.float())
            metrics['pose_acceptable_probability'] = valid_mean(torch.exp(-rank_errors))
            metrics['pose_refine_candidates'] = valid_mean(refine_mask.sum(-1).float())
            metrics['loss_layout_pose_set_ce'] = valid_mean(rank_errors)
            if mode == 'symmin_l1':
                continuous = (torch.zeros_like(symmetric) if symmetry_continuous_z is None
                              else symmetry_continuous_z)
                for name, group in (('asymmetric', ~symmetric),
                                    ('discrete', symmetric & ~continuous), ('continuous', continuous)):
                    mask = group & usable
                    for key, value in (('oracle_sum', oracle), ('selection_gap_sum', selected - oracle),
                                       ('set_hit_sum', set_hit.float())):
                        metrics[f'pose_symmetry_{name}_{key}'] = value.masked_fill(~mask, 0.).sum()
    metrics.update(loss_layout_pose_base=base_errors.mean(),
                   loss_layout_pose_refine=refine_errors.mean(),
                   loss_layout_pose_rank=rank_errors.mean())
    if regret_weight:
        metrics['loss_layout_pose_regret'] = valid_mean(regret_errors)
        metrics['pose_expected_excess_meshl1'] = (
            valid_mean(regret_errors) * float(config.get('regret_scale', .1)))
    return auxiliary, candidate_errors.min(-1).values, metrics


def compute_layout_loss(
    predictions: Mapping[str, Any],
    batch: Mapping[str, Any],
    center_weight: float = 0.25,
    scale_weight: float = 1.0,
    rot_weight: float = 0.0,
    rot_geodesic_weight: float = 0.0,
    center_loss_type: str = "smooth_l1",
    center_huber_beta: float = 0.25,
    pose_chamfer_weight: float = 2.0,
    pose_chamfer_clamp: float = 1.0,
    pose_chamfer_mode: str = "chamfer",
    can_points_source: str = "codebook",
    codebook_points_path: str | None = None,
    codebook_points_subsample: int = 1024,
    pose_symmetry_table_path: str | Mapping | None = None,
    pose_symmetry_allow_tilt: bool = True,
    pose_search: Mapping | None = None,
    return_instance_metrics: bool = False,
    **unused: Any,
) -> dict[str, torch.Tensor]:
    if pose_chamfer_mode not in MESH_LOSS_MODES:
        raise ValueError(f"Unsupported canonical mesh loss mode: {pose_chamfer_mode}")
    if (pose_chamfer_mode == "symmin_l1") != bool(pose_symmetry_table_path):
        raise ValueError("pose_symmetry_table_path is required by, and only used by, symmin_l1")
    if (pose_search is not None) != ('layout_candidates' in predictions):
        raise ValueError('Pose-search outputs and loss configuration must be enabled together')
    if pose_search is not None and (pose_chamfer_mode not in ('l1', 'symmin_l1') or pose_chamfer_weight <= 0):
        raise ValueError('Pose search requires positive l1/symmin_l1 mesh supervision')
    if pose_search is not None and pose_chamfer_mode == 'symmin_l1' and (rot_weight != 0 or rot_geodesic_weight != 0):
        raise ValueError('Symmetry-aware pose search must not add unique-GT rot6d/geodesic supervision')
    if float(unused.get("rel_center_weight", 0.0)) != 0.0:
        raise ValueError("The removed relative-center loss must stay disabled")
    if float(unused.get("rel_pose_weight", 0.0)) != 0.0:
        raise ValueError("The removed pairwise-pose loss must stay disabled")
    if float(unused.get("chamfer_weight", 0.0)) != 0.0:
        raise ValueError("The removed observed-point Chamfer loss must stay disabled")
    if can_points_source != "codebook" or not codebook_points_path:
        raise ValueError(
            "The review layout loss requires can_points_source='codebook' "
            "and codebook_points_path."
        )

    pred_layout = predictions.get("layout")
    gt_layout = batch.get("layout")
    if pred_layout is None or gt_layout is None:
        reference = next(
            (value for value in predictions.values() if torch.is_tensor(value)),
            torch.zeros(()),
        )
        return _zero_result(reference)

    gt_layout = gt_layout.to(device=pred_layout.device, dtype=pred_layout.dtype)
    if pred_layout.ndim != 3 or pred_layout.shape[-1] != 10:
        raise ValueError(
            "review layout must have shape (B, I, 10), " f"got {tuple(pred_layout.shape)}"
        )
    pred_flat = pred_layout.reshape(-1, 10)
    gt_flat = gt_layout.reshape(-1, 10)
    pred_center, pred_scale, pred_rot6d = (
        pred_flat[:, :3],
        pred_flat[:, 3:4],
        pred_flat[:, 4:10],
    )
    gt_center, gt_scale, gt_rot6d = (
        gt_flat[:, :3],
        gt_flat[:, 3:4],
        gt_flat[:, 4:10],
    )

    if center_loss_type in ("smooth_l1", "huber"):
        center_loss = F.smooth_l1_loss(
            pred_center,
            gt_center,
            beta=float(center_huber_beta),
        )
    elif center_loss_type in ("mse", "l2"):
        center_loss = F.mse_loss(pred_center, gt_center)
    elif center_loss_type == "l1":
        center_loss = F.l1_loss(pred_center, gt_center)
    else:
        raise ValueError(f"Unsupported center_loss_type: {center_loss_type}")
    center_loss = check_and_fix_inf_nan(center_loss, "loss_layout_center")

    scale_loss = F.l1_loss(
        torch.log(pred_scale.clamp_min(1e-6)),
        torch.log(gt_scale.clamp(1e-2, 1e2)),
    )
    scale_loss = scale_loss + F.relu(1e-3 - pred_scale).mean()
    scale_loss = check_and_fix_inf_nan(scale_loss, "loss_layout_scale")

    rot_loss = check_and_fix_inf_nan(
        F.l1_loss(pred_rot6d, gt_rot6d),
        "loss_layout_rot",
    )
    angles = rotation_geodesic_angles(pred_rot6d, gt_rot6d)
    geodesic_loss = angles.mean()

    points, point_valid = _canonical_points(
        batch,
        pred_layout,
        codebook_points_path,
        codebook_points_subsample,
    )
    pose_loss = pred_layout.new_zeros(())
    pose_per_instance = pred_layout.new_zeros(pred_layout.shape[:2])
    symmetry_rotations = symmetry_valid = symmetry_continuous_z = None
    symmetric_angles = angles
    if pose_chamfer_mode == "symmin_l1" and points is not None:
        symmetry_rotations, symmetry_valid, symmetry_continuous_z = _symmetry_metadata(
            batch, pred_layout, pose_symmetry_table_path, codebook_points_path,
            bool(pose_symmetry_allow_tilt),
        )
        with torch.no_grad(), torch.autocast(device_type=pred_layout.device.type, enabled=False):
            relative = (rot6d_to_rotmat(gt_rot6d.float()).transpose(-1, -2)
                        @ rot6d_to_rotmat(pred_rot6d.float())).reshape(*pred_layout.shape[:2], 1, 3, 3)
            folded = symmetry_rotations.transpose(-1, -2) @ relative
            cosine = (0.5 * (folded.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0)).clamp(-1.0, 1.0)
            folded_angles = torch.acos(cosine).masked_fill(~symmetry_valid, float("inf"))
            folded_angles[..., 0] = torch.acos(cosine[..., 0])
            symmetric_angles = folded_angles.min(dim=-1).values.reshape(-1)
            axis_angles = torch.acos(relative[..., 0, 2, 2].clamp(-1., 1.)).reshape(-1)
            symmetric_angles = torch.where(symmetry_continuous_z.reshape(-1), axis_angles, symmetric_angles)
    if pose_chamfer_weight > 0 and points is not None and point_valid is not None:
        pose_loss, pose_per_instance = canonical_rotation_mesh_loss(
            pred_layout,
            gt_layout,
            points,
            point_valid,
            pose_chamfer_clamp,
            mode=pose_chamfer_mode,
            symmetry_rotations=symmetry_rotations,
            symmetry_valid=symmetry_valid,
            symmetry_continuous_z=symmetry_continuous_z,
        )

    basis_loss, basis_valid_fraction, basis_count_mean = _basis_diagnostics(
        predictions,
        batch,
        pred_layout,
    )

    rel_scale = pred_layout.new_zeros(())
    if pred_layout.shape[1] > 1:
        pred_log_scale = torch.log(pred_layout[..., 3:4].clamp_min(1e-6))
        gt_log_scale = torch.log(gt_layout[..., 3:4].clamp_min(1e-6))
        rel_scale = F.mse_loss(
            pred_log_scale[:, :, None, :] - pred_log_scale[:, None, :, :],
            gt_log_scale[:, :, None, :] - gt_log_scale[:, None, :, :],
        )
        rel_scale = check_and_fix_inf_nan(rel_scale, "loss_layout_rel_self_scale")

    total = (
        center_weight * center_loss
        + scale_weight * scale_loss
        + rot_weight * rot_loss
        + pose_chamfer_weight * pose_loss
    )
    pose_auxiliary = torch.zeros_like(pose_per_instance)
    supervised_pose_per_instance = pose_per_instance
    supervised_pose_weight = pose_chamfer_weight
    pose_metrics = {}
    if pose_search is not None:
        oracle_weight = float(pose_search.get('oracle_weight', 1.))
        if not 0 < oracle_weight < float('inf'):
            raise ValueError('pose_search.oracle_weight must be finite and positive')
        supervised_pose_weight = pose_chamfer_weight * oracle_weight
        if points is None or point_valid is None:
            raise ValueError('Pose search supervision requires canonical training points')
        pose_auxiliary, supervised_pose_per_instance, pose_metrics = pose_search_supervision(
            predictions, gt_layout, points, point_valid, pose_chamfer_clamp, pose_search,
            mode=pose_chamfer_mode, symmetry_rotations=symmetry_rotations,
            symmetry_valid=symmetry_valid, symmetry_continuous_z=symmetry_continuous_z)
        point_count = point_valid.sum(-1).float()
        supervised_pose_loss = ((supervised_pose_per_instance * point_count).sum()
                                / point_count.sum().clamp_min(1))
        total = (center_weight * center_loss + scale_weight * scale_loss + rot_weight * rot_loss
                 + supervised_pose_weight * supervised_pose_loss + pose_auxiliary.mean())
    if rot_geodesic_weight != 0:
        total = total + rot_geodesic_weight * geodesic_loss
    total = check_and_fix_inf_nan(total, "loss_layout")
    result = _zero_result(pred_layout)
    result.update(
        {
            "loss_layout": total,
            "loss_layout_center": center_loss,
            "loss_layout_scale": scale_loss,
            "loss_layout_rot": rot_loss,
            "loss_layout_rot_geodesic": geodesic_loss,
            "loss_layout_rot_geodesic_sym": symmetric_angles.detach().mean(),
            "rotation_error_deg": symmetric_angles.detach().mean() * (180.0 / torch.pi),
            "rotation_within_15deg_pct": (symmetric_angles.detach() <= torch.pi / 12).float().mean() * 100,
            "layout_selected_loss": (
                center_weight * center_loss + scale_weight * scale_loss
                + pose_chamfer_weight * pose_loss).detach(),
            "rot_angle_deg_mean": angles.detach().mean() * (180.0 / torch.pi),
            "rot_angle_gt30": (angles.detach() > torch.pi / 6).float().mean(),
            "rot_angle_gt90": (angles.detach() > torch.pi / 2).float().mean(),
            "loss_layout_meshl1": pose_loss,
            "loss_layout_basis_obs": basis_loss,
            "loss_layout_basis_valid_frac": basis_valid_fraction,
            "loss_layout_basis_count_mean": basis_count_mean,
            "loss_layout_rel_scale": rel_scale,
        }
    )
    result.update(pose_metrics)
    if pose_chamfer_mode == 'symmin_l1' and points is not None:
        with torch.no_grad():
            strict, strict_per = canonical_rotation_mesh_loss(pred_layout, gt_layout, points, point_valid,
                                                              pose_chamfer_clamp, mode='l1')
            result['loss_layout_meshl1_strict'] = strict
            result['loss_layout_meshl1_symmetry'] = pose_loss.detach()
            counts = symmetry_valid.sum(-1)
            usable = point_valid.any(-1)
            groups = {'asymmetric': (counts == 1) & ~symmetry_continuous_z,
                      'discrete': (counts > 1) & ~symmetry_continuous_z,
                      'continuous': symmetry_continuous_z}
            for name, group in groups.items():
                mask = group & usable
                result[f'pose_symmetry_{name}_fraction'] = mask.sum().float() / usable.sum().clamp_min(1)
                result[f'pose_symmetry_{name}_meshl1_sum'] = pose_per_instance.masked_fill(~mask, 0).sum().detach()
                result[f'pose_symmetry_{name}_count'] = mask.sum().float()
    unseen = batch.get("target_unseen_asset")
    if return_instance_metrics or (unseen is not None and not torch.is_grad_enabled()):
        pred_center, pred_scale, pred_rot6d = (
            value.detach() for value in (pred_center, pred_scale, pred_rot6d))
        gt_center, gt_scale, gt_rot6d = (
            value.detach() for value in (gt_center, gt_scale, gt_rot6d))
        instance_shape = pred_layout.shape[:2]
        if center_loss_type in ("smooth_l1", "huber"):
            center_values = F.smooth_l1_loss(
                pred_center,
                gt_center,
                beta=float(center_huber_beta),
                reduction="none",
            ).mean(dim=-1)
        elif center_loss_type in ("mse", "l2"):
            center_values = F.mse_loss(
                pred_center,
                gt_center,
                reduction="none",
            ).mean(dim=-1)
        else:
            center_values = F.l1_loss(
                pred_center,
                gt_center,
                reduction="none",
            ).mean(dim=-1)
        scale_values = F.l1_loss(
            torch.log(pred_scale.clamp_min(1e-6)),
            torch.log(gt_scale.clamp(1e-2, 1e2)),
            reduction="none",
        ).mean(dim=-1)
        scale_values = scale_values + F.relu(1e-3 - pred_scale).mean(dim=-1)
        rot_values = F.l1_loss(
            pred_rot6d,
            gt_rot6d,
            reduction="none",
        ).mean(dim=-1)
        center_values = center_values.reshape(instance_shape)
        scale_values = scale_values.reshape(instance_shape)
        rot_values = rot_values.reshape(instance_shape)
        angle_values = angles.detach().reshape(instance_shape)
        total_values = (
            center_weight * center_values
            + scale_weight * scale_values
            + rot_weight * rot_values
            + supervised_pose_weight * supervised_pose_per_instance.detach()
            + pose_auxiliary.detach()
        )
        if rot_geodesic_weight != 0:
            total_values = total_values + rot_geodesic_weight * angle_values
        if return_instance_metrics:
            symmetric_values = symmetric_angles.detach().reshape(instance_shape)
            result["_instance_layout_metrics"] = {
                "loss_layout": total_values,
                "loss_layout_center": center_values,
                "loss_layout_scale": scale_values,
                "loss_layout_meshl1": pose_per_instance.detach(),
                "layout_selected_loss": (center_weight * center_values + scale_weight * scale_values
                                         + pose_chamfer_weight * pose_per_instance.detach()),
                "rotation_error_deg": symmetric_values * (180.0 / torch.pi),
                "rotation_within_15deg_pct": (symmetric_values <= torch.pi / 12).float() * 100,
            }
        if unseen is not None and not torch.is_grad_enabled():
            unseen = unseen.to(device=pred_layout.device, dtype=torch.bool)
            if unseen.shape != instance_shape:
                raise ValueError("Seen/unseen labels must align with layout instances")
            for name, mask in (("unseen", unseen), ("seen", ~unseen)):
                prefix = f"asset_eval_{name}_layout"
                result[f"{prefix}_count"] = mask.sum().detach().float()
                result[f"{prefix}_loss_sum"] = total_values.masked_fill(~mask, 0).sum().detach()
                result[f"{prefix}_meshl1_sum"] = pose_per_instance.masked_fill(~mask, 0).sum().detach()
    return result
