from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=2)
def load_selectable_bank_payload(bank_path: str) -> dict:
    path = Path(bank_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Selectable query bank missing: {path}; run "
            "tools/build_internscenes_selectable_bank.py"
        )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if int(payload.get("version", -1)) != 1:
        raise ValueError(
            f"Unsupported selectable query bank version in {path}: "
            f"{payload.get('version')!r}"
        )
    return payload


@lru_cache(maxsize=2)
def selectable_train_scene_counts(bank_path: str) -> dict[int, int]:
    code_scenes: dict[int, set[tuple[str, str]]] = defaultdict(set)
    payload = load_selectable_bank_payload(bank_path)
    for subset, subset_payload in payload.get("subsets", {}).items():
        for occurrence in subset_payload.get("occurrences", []):
            code_scenes[int(occurrence["target_code"])].add(
                (str(subset), str(occurrence["scene"]))
            )
    return {code_id: len(scenes) for code_id, scenes in code_scenes.items()}


@lru_cache(maxsize=2)
def hierarchy_leaf_to_category(hierarchy_path: str) -> torch.Tensor:
    path = Path(hierarchy_path)
    if not path.exists():
        raise FileNotFoundError(f"Hierarchy file missing: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    levels = payload.get("levels", [])
    category = next(
        (
            level
            for level in levels
            if level.get("kind") == "semantic" or level.get("name") == "category"
        ),
        None,
    )
    if category is None or "leaf_to_cluster" not in category:
        raise ValueError(f"Hierarchy has no semantic category level: {path}")
    return torch.as_tensor(category["leaf_to_cluster"], dtype=torch.long)


@lru_cache(maxsize=2)
def selectable_category_train_scene_counts(
    bank_path: str,
    hierarchy_path: str,
) -> dict[int, int]:
    leaf_to_category = hierarchy_leaf_to_category(hierarchy_path)
    category_scenes: dict[int, set[tuple[str, str]]] = defaultdict(set)
    payload = load_selectable_bank_payload(bank_path)
    for subset, subset_payload in payload.get("subsets", {}).items():
        for occurrence in subset_payload.get("occurrences", []):
            code_id = int(occurrence["target_code"])
            if not 0 <= code_id < leaf_to_category.numel():
                raise ValueError(f"Selectable bank code ID is outside hierarchy: {code_id}")
            category_id = int(leaf_to_category[code_id])
            category_scenes[category_id].add(
                (str(subset), str(occurrence["scene"]))
            )
    return {
        category_id: len(scenes)
        for category_id, scenes in category_scenes.items()
    }


def selectable_category_code_mask(
    bank_path: str,
    hierarchy_path: str,
    *,
    min_train_scenes: int,
    n_codes: int,
) -> torch.Tensor:
    if min_train_scenes < 0:
        raise ValueError("min_train_scenes must be non-negative")
    leaf_to_category = hierarchy_leaf_to_category(hierarchy_path)
    if leaf_to_category.numel() != n_codes:
        raise ValueError(
            "Hierarchy/codebook sizes do not match: "
            f"hierarchy={leaf_to_category.numel()} codebook={n_codes}"
        )
    if min_train_scenes == 0:
        return torch.ones(n_codes, dtype=torch.bool)
    counts = selectable_category_train_scene_counts(bank_path, hierarchy_path)
    allowed_categories = torch.tensor(
        [
            category_id
            for category_id, count in counts.items()
            if count >= min_train_scenes
        ],
        dtype=torch.long,
    )
    if allowed_categories.numel() == 0:
        raise ValueError(
            "Category-level selectable filter removed every category: "
            f"min_train_scenes={min_train_scenes}"
        )
    return torch.isin(leaf_to_category, allowed_categories)


def selectable_code_mask(
    bank_path: str,
    *,
    min_train_scenes: int,
    n_codes: int,
) -> torch.Tensor:
    if min_train_scenes < 0:
        raise ValueError("min_train_scenes must be non-negative")
    if n_codes <= 0:
        raise ValueError("n_codes must be positive")
    if min_train_scenes == 0:
        return torch.ones(n_codes, dtype=torch.bool)

    counts = selectable_train_scene_counts(bank_path)
    allowed_ids = [
        code_id for code_id, count in counts.items() if count >= min_train_scenes
    ]
    invalid = [code_id for code_id in allowed_ids if not 0 <= code_id < n_codes]
    if invalid:
        raise ValueError(
            "Selectable bank contains code IDs outside the configured codebook: "
            f"{invalid[:10]}"
        )
    if not allowed_ids:
        raise ValueError(
            "Selectable-code filter removed every code: "
            f"min_train_scenes={min_train_scenes}"
        )
    mask = torch.zeros(n_codes, dtype=torch.bool)
    mask[torch.tensor(allowed_ids, dtype=torch.long)] = True
    return mask
