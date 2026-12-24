import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate


def candidate_collate(samples):
    if "candidate_ids" not in samples[0]:
        return default_collate(samples)
    widths = {len(sample["candidate_ids"]) for sample in samples}
    if len(widths) != 1:
        raise ValueError(
            "Candidate banks must already have one fixed width; padding is disabled"
        )
    prepared = []
    for sample in samples:
        out = dict(sample)
        ids = torch.as_tensor(sample["candidate_ids"], dtype=torch.long)
        if not len(ids) or len(ids.unique()) != len(ids):
            raise ValueError("Scene candidates must be nonempty and unique")
        out["candidate_ids"] = ids
        prepared.append(out)
    return default_collate(prepared)


def sample_scene_candidates(
    scene_ids,
    target_ids,
    *,
    n_codes: int,
    candidate_count: int = 200,
    excluded_ids=(),
    hard_negative_ids=(),
    hard_negative_fraction=0.0,
    include_scene_assets=True,
    rng=None,
):
    if candidate_count < 1 or candidate_count > n_codes:
        raise ValueError(
            f"candidate_count must lie in [1, {n_codes}], got {candidate_count}"
        )
    if not 0.0 <= hard_negative_fraction <= 1.0:
        raise ValueError("hard_negative_fraction must lie in [0, 1]")
    rng = np.random if rng is None else rng
    scene = np.unique(np.asarray(scene_ids, dtype=np.int64))
    targets = np.unique(np.asarray(target_ids, dtype=np.int64))
    if (
        np.any(scene < 0)
        or np.any(scene >= n_codes)
        or np.any(targets < 0)
        or np.any(targets >= n_codes)
    ):
        raise ValueError("Scene/target candidate IDs must be valid codebook rows")
    if not np.isin(targets, scene).all():
        raise ValueError("Every supervised target must belong to its scene bank")
    if len(targets) > candidate_count:
        raise ValueError("The fixed candidate bank is smaller than the target set")
    if not include_scene_assets:
        excluded_ids = tuple(excluded_ids)
        if np.isin(targets, np.asarray(excluded_ids, dtype=np.int64)).any():
            raise ValueError("A supervised target is excluded from this asset bank")
        scene = targets

    if len(scene) > candidate_count:
        remaining = scene[~np.isin(scene, targets)]
        keep = rng.choice(
            remaining,
            size=candidate_count - len(targets),
            replace=False,
        )
        candidates = np.concatenate([targets, keep])
    else:
        allowed = np.ones(n_codes, dtype=np.bool_)
        allowed[scene] = False
        excluded = np.asarray(tuple(excluded_ids), dtype=np.int64)
        if len(excluded):
            if np.any(excluded < 0) or np.any(excluded >= n_codes):
                raise ValueError("Excluded candidate ID is outside the codebook")
            allowed[excluded] = False
        pool = np.flatnonzero(allowed)
        needed = candidate_count - len(scene)
        if len(pool) < needed:
            raise ValueError(
                f"Only {len(pool)} negative assets are eligible, but {needed} are needed"
            )
        hard = np.unique(np.asarray(hard_negative_ids, dtype=np.int64))
        if np.any(hard < 0) or np.any(hard >= n_codes):
            raise ValueError("Hard negative ID is outside the codebook")
        hard = hard[allowed[hard]]
        hard_count = min(len(hard), int(needed * hard_negative_fraction))
        selected_hard = rng.choice(hard, size=hard_count, replace=False)
        random_pool = pool[~np.isin(pool, selected_hard)]
        extra = np.concatenate([
            selected_hard,
            rng.choice(random_pool, size=needed - hard_count, replace=False),
        ])
        candidates = np.concatenate([scene, extra])

    rng.shuffle(candidates)
    if (
        len(candidates) != candidate_count
        or len(np.unique(candidates)) != candidate_count
    ):
        raise AssertionError("Candidate sampling did not produce a unique fixed-width bank")
    if not np.isin(targets, candidates).all():
        raise AssertionError("Candidate sampling dropped a supervised target")
    return candidates.astype(np.int64, copy=False)


def configure_small_training_candidates(train_config, candidate_count):
    if not isinstance(candidate_count, int) or isinstance(candidate_count, bool):
        raise ValueError("Training candidate count must be an integer")
    commons = [train_config.common_config]
    commons.extend(library.common_config for library in train_config.dataset.get('libraries', []))
    for common in commons:
        if not common.get('reference_candidates', False):
            raise ValueError("Small candidate training requires reference candidates")
        if candidate_count < int(common.get('num_instances_per_scene', 4)):
            raise ValueError("Training candidate count must cover every clicked instance")
    for common in commons:
        common.reference_candidate_count = candidate_count
        common.reference_candidate_scope = 'targets'


def scene_asset_ids(dataset, scene):
    names = dataset.available_instances_cache.get(scene, [])
    names = set(names) | set(dataset.id_to_obj_cache.get(scene, {}))
    ids = {dataset._code_id_for_name(scene, name) for name in names}
    return sorted(code for code in ids if code is not None)


def apply_asset_split(dataset, manifest_path):
    payload = json.loads(Path(manifest_path).read_text())
    root = str(Path(dataset.ROOT).resolve())
    key = "train_scenes" if dataset.split == "train" else "val_scenes"
    matches = [names for path, names in payload[key].items()
               if str(Path(path).resolve()) == root]
    if len(matches) != 1:
        raise ValueError(f'Expected one asset-split root for {dataset.ROOT}, got {len(matches)}')
    allowed = set(matches[0])
    dataset.sequence_list = [s for s in dataset.sequence_list if s in allowed]
    dataset.reference_unseen_ids = frozenset(payload["unseen_asset_ids"])
    if dataset.split == "train":
        for scene in dataset.sequence_list:
            if dataset.reference_unseen_ids.intersection(scene_asset_ids(dataset, scene)):
                raise ValueError(f"Asset holdout leakage in {root}/{scene}")
