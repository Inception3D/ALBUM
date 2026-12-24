from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import math
import os
import statistics
import sys
import tempfile
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

try:
    import orjson
except ImportError:
    orjson = None


HERE = Path(__file__).resolve().parent
ASE_ROOT = HERE.parent
sys.path.insert(0, str(ASE_ROOT))

from ase_asset_taxonomy import uniform_shape_fit
from ase_balance_layouts_v4 import (
    aabb_from_obb,
    asset_selection_usable,
    atomic_json,
    atomic_jsonl,
    make_asset_record,
    normalized_native,
    normalized_target,
    place_asset,
    polygon_area,
    resolved_for_asset,
    room_contexts,
    room_polygons,
    stable_int,
    wall_segments,
)
from ase_repair_and_densify_layout_v4 import (
    FINE_ROOM_CONTEXTS,
    collision_pairs,
    fixed_items,
    repair_collisions,
    repair_orphaned_supports,
    unassign_render_asset,
)


BUILD_SCHEMA = "ase-adaptive-fine110-balanced-v18"
DEFAULT_OUTPUT_NAME = "layout_3d_v18_adaptive_fine110_balanced.json"
CRITICAL_ROLES = {"opening_door", "opening_window", "attached_plumbing"}
DIRECT_ROLES = {
    "floor_freestanding", "floor_against_wall", "floor_covering",
    "wall_mounted", "supported_small", "soft_surface",
    "opening_door", "opening_window", "attached_plumbing",
}
ROLE_CAP = {
    "floor_freestanding": 24,
    "floor_against_wall": 28,
    "floor_covering": 3,
    "wall_mounted": 14,
    "supported_small": 24,
    "soft_surface": 3,
    "opening_door": 6,
    "opening_window": 6,
    "attached_plumbing": 3,
}
SEMANTIC_CAP = {
    "bed": 3,
    "sofa": 5,
    "chair": 8,
    "sitting_furniture": 6,
    "table": 9,
    "cabinet": 8,
    "dresser": 7,
    "storage_furniture": 8,
    "shelf": 6,
    "lamp": 8,
    "picture_frame_or_painting": 8,
    "electronic_device": 9,
    "musical_instrument": 5,
    "exercise_equipment": 5,
    "container": 9,
    "container_or_basket": 7,
    "kitchenware": 7,
    "plant_or_flower_pot": 6,
}
FINE_SCENE_CAP = {
    "bed": 2,
    "dining_chair": 3,
    "door": 6,
    "window": 6,
    "switch": 3,
    "wall_lamp": 2,
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=20260903)
    parser.add_argument("--min-target", type=int, default=24)
    parser.add_argument("--max-target", type=int, default=110)
    parser.add_argument("--area-offset", type=float, default=16.0)
    parser.add_argument("--area-sqrt-scale", type=float, default=4.8)
    parser.add_argument("--wall-metres-per-item", type=float, default=16.0)
    parser.add_argument("--min-wall-items", type=int, default=3)
    parser.add_argument("--max-wall-items", type=int, default=8)
    parser.add_argument("--placement-trials", type=int, default=3)
    parser.add_argument("--asset-scan", type=int, default=12)
    parser.add_argument("--category-scan", type=int, default=40)
    parser.add_argument("--fine-floor-fraction", type=float, default=0.50)
    parser.add_argument("--fine-cap-multiplier", type=float, default=2.25)
    parser.add_argument("--output-name", default=DEFAULT_OUTPUT_NAME)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    return parser.parse_args()


def loads_bytes(payload: bytes) -> Any:
    return orjson.loads(payload) if orjson is not None else json.loads(payload)


def read_json(path: Path) -> dict[str, Any]:
    return loads_bytes(path.read_bytes())


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("rb") as handle:
        for line in handle:
            if line.strip():
                yield loads_bytes(line)


def atomic_compact_json(path: Path, payload: Any) -> None:
    if orjson is None:
        atomic_json(path, payload, compact=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(orjson.dumps(payload, option=orjson.OPT_APPEND_NEWLINE))
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def distribution(values: list[int | float]) -> dict[str, int | float]:
    rows = sorted(values)
    if not rows:
        return {}
    at = lambda fraction: rows[min(len(rows) - 1, round((len(rows) - 1) * fraction))]
    return {
        "minimum": rows[0], "p10": at(0.10), "p25": at(0.25),
        "median": at(0.50), "p75": at(0.75), "p90": at(0.90),
        "maximum": rows[-1], "mean": round(sum(rows) / len(rows), 6),
    }


def adaptive_target(doc: dict[str, Any], config: dict[str, Any]) -> tuple[int, int, dict[str, Any]]:
    polygons = room_polygons(doc.get("structure", []))
    stored = (doc.get("density_config") or {}).get("adaptive_target_metrics") or {}
    legacy_floor_area = float(stored.get("floor_area_m2") or 0.0)
    floor_area = sum(polygon_area(polygon) for polygon in polygons)
    if floor_area <= 0:
        floor_area = legacy_floor_area
    footprint = float(stored.get("large_furniture_footprint_m2") or 0.0)
    occupancy = footprint / floor_area if floor_area > 1e-6 else 0.0
    nominal = config["area_offset"] + config["area_sqrt_scale"] * math.sqrt(max(floor_area, 0.0))
    occupancy_factor = max(0.88, 1.0 - max(0.0, occupancy - 0.32) * 0.25)
    target = round(nominal * occupancy_factor)
    target = max(config["min_target"], min(config["max_target"], target))
    perimeter = sum(
        math.hypot(float(b[0]) - float(a[0]), float(b[1]) - float(a[1]))
        for a, b, _ in wall_segments(doc.get("structure", []))
    )
    wall_target = round(perimeter / config["wall_metres_per_item"])
    wall_target = max(config["min_wall_items"], min(config["max_wall_items"], wall_target))
    wall_target = min(wall_target, target)
    metrics = {
        "floor_area_m2": round(floor_area, 6),
        "legacy_floor_area_m2": round(legacy_floor_area, 6),
        "large_furniture_footprint_m2": round(footprint, 6),
        "wall_length_m": round(perimeter, 6),
        "large_furniture_occupancy": round(occupancy, 6),
        "area_nominal_target": round(nominal, 6),
        "occupancy_factor": round(occupancy_factor, 6),
        "target_fixed_assets": target,
        "target_wall_mounted": wall_target,
    }
    return target, wall_target, metrics


def scan_shard(payload: dict[str, Any]) -> list[dict[str, Any]]:
    output = []
    for row in payload["rows"]:
        doc = read_json(Path(row["output"]))
        target, wall_target, metrics = adaptive_target(doc, payload["config"])
        output.append({
            **row,
            "adaptive_target": target,
            "wall_target": wall_target,
            "adaptive_metrics": metrics,
            "source_fixed_assets": len(fixed_items(doc)),
        })
    return output


def build_input_index(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    config = target_config(args)
    workers = max(1, min(args.workers, len(rows)))
    shards = [rows[index::workers] for index in range(workers)]
    indexed: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(scan_shard, {"rows": shard, "config": config}) for shard in shards]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            result = future.result()
            indexed.extend(result)
            print(f"[index] completed shard {index}/{workers} rows={len(result)}", flush=True)
    indexed.sort(key=lambda row: int(row["source_ordinal"]))
    atomic_jsonl(args.out / "input_index_v18.jsonl", indexed)
    return indexed


def target_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "min_target": args.min_target,
        "max_target": args.max_target,
        "area_offset": args.area_offset,
        "area_sqrt_scale": args.area_sqrt_scale,
        "wall_metres_per_item": args.wall_metres_per_item,
        "min_wall_items": args.min_wall_items,
        "max_wall_items": args.max_wall_items,
    }


def fine_cap(fine: str) -> int:
    return FINE_SCENE_CAP.get(fine, 1)


def slot_group(asset: dict[str, Any]) -> tuple[str, str]:
    return str(asset.get("semantic_category")), str(asset.get("placement_role"))


def supported_parent_ids(record: dict[str, Any]) -> list[str]:
    return [
        str(relation.get("parent"))
        for relation in record.get("relations", [])
        if relation.get("type") == "supported_by" and relation.get("parent") is not None
    ]


def clear_render_binding(record: dict[str, Any], reason: str) -> None:
    unassign_render_asset(record, reason)


def scene_counts(doc: dict[str, Any]) -> tuple[Counter[str], Counter[str], Counter[str]]:
    fine: Counter[str] = Counter()
    semantic: Counter[str] = Counter()
    roles: Counter[str] = Counter()
    for _, record in fixed_items(doc):
        fine[str(record.get("fine_class"))] += 1
        semantic[str(record.get("class"))] += 1
        roles[str(record.get("placement_role"))] += 1
    return fine, semantic, roles


def scene_cap_allows(asset: dict[str, Any], doc: dict[str, Any]) -> bool:
    fine, semantic, roles = scene_counts(doc)
    category = str(asset.get("fine_category"))
    role = str(asset.get("placement_role"))
    coarse = str(asset.get("semantic_category"))
    return (
        fine[category] < fine_cap(category)
        and roles[role] < ROLE_CAP.get(role, 10)
        and semantic[coarse] < SEMANTIC_CAP.get(coarse, 6)
    )


def context_allows(asset: dict[str, Any], known_contexts: set[str]) -> bool:
    fine = str(asset.get("fine_category"))
    if fine in FINE_ROOM_CONTEXTS:
        allowed = set(FINE_ROOM_CONTEXTS[fine])
    elif fine == "faucet":
        allowed = {"kitchen", "bathroom", "utility"}
    elif fine in {"wheelie_bin", "pedal_bin", "lidded_bin"}:
        allowed = {"kitchen", "bathroom", "utility"}
    else:
        allowed = set(asset.get("allowed_room_contexts", ["any"]))
    return "any" in allowed or not known_contexts or bool(allowed & known_contexts)


def direct_shape_allows(asset: dict[str, Any]) -> bool:
    size = [float(value) for value in asset.get("native_size", [0, 0, 0])]
    if len(size) != 3 or min(size) <= 0:
        return False
    role = str(asset.get("placement_role"))
    fine = str(asset.get("fine_category"))
    if fine == "plant":
        horizontal = sorted(size[:2])
        if horizontal[0] / max(horizontal[1], 1e-6) < 0.12:
            return False
        if max(size[:2]) > 1.10 or size[2] > 1.80:
            return False
    if role in {"floor_freestanding", "floor_against_wall"}:
        horizontal_limit = 6.0 if fine == "sectional_sofa" else 3.2
        if max(size[:2]) > horizontal_limit or size[2] > 2.80:
            return False
    if role == "soft_surface" and max(size[:2]) > 1.85:
        return False
    return True


class ShardPlanner:
    def __init__(
        self,
        assets: dict[str, dict[str, Any]],
        fine_quota: dict[str, int],
        fine_cap_quota: dict[str, int],
        seed: int,
        placement_trials: int,
        asset_scan: int,
        category_scan: int,
    ) -> None:
        self.assets = assets
        self.fine_quota = Counter({key: int(value) for key, value in fine_quota.items()})
        self.fine_cap_quota = Counter({key: int(value) for key, value in fine_cap_quota.items()})
        self.seed = seed
        self.placement_trials = placement_trials
        self.asset_scan = asset_scan
        self.category_scan = category_scan
        self.fine_counts: Counter[str] = Counter()
        self.uid_counts: Counter[str] = Counter()
        self.val_fine_counts: Counter[str] = Counter()
        self.stats: Counter[str] = Counter()
        self.by_fine: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
        self.by_group: dict[tuple[str, str], set[str]] = defaultdict(set)
        for uid, asset in assets.items():
            fine = str(asset["fine_category"])
            self.by_fine[fine].append((uid, asset))
            self.by_group[slot_group(asset)].add(fine)
        for fine, values in self.by_fine.items():
            values.sort(key=lambda row: stable_int(seed, "asset-order", fine, row[0]))
        self.slot_fit_cache: dict[
            tuple[str, str, str, tuple[int, int, int]],
            list[tuple[str, dict[str, Any], float, float]],
        ] = {}

    def remaining(self, fine: str, scene_fine: Counter[str], split: str) -> int:
        if split != "train":
            return max(0, self.fine_cap_quota[fine] - self.fine_counts[fine])
        return max(
            0,
            self.fine_cap_quota[fine] - self.fine_counts[fine] - scene_fine[fine],
        )

    def utilization(self, fine: str, scene_fine: Counter[str], split: str) -> float:
        quota = max(1, self.fine_quota[fine])
        count = self.fine_counts[fine]
        if split == "train":
            count += scene_fine[fine]
        return count / quota

    def category_order(
        self,
        scene: str,
        scene_fine: Counter[str],
        split: str,
        allowed_roles: set[str] | None = None,
        allowed_group: tuple[str, str] | None = None,
    ) -> list[str]:
        if allowed_group is not None:
            pool = self.by_group.get(allowed_group, set())
        else:
            pool = self.by_fine.keys()
        categories = []
        for fine in pool:
            if scene_fine[fine] >= fine_cap(fine):
                continue
            if split == "train" and self.remaining(fine, scene_fine, split) <= 0:
                continue
            if allowed_roles is not None:
                roles = {str(asset.get("placement_role")) for _, asset in self.by_fine[fine]}
                if not roles & allowed_roles:
                    continue
            categories.append(fine)
        categories.sort(key=lambda fine: (
            self.utilization(fine, scene_fine, split),
            0 if str(self.by_fine[fine][0][1].get("placement_role")) in CRITICAL_ROLES else 1,
            stable_int(self.seed, scene, "fine-order", fine),
        ))
        return categories

    def compatible_slot_assets(
        self,
        fine: str,
        group: tuple[str, str],
        target_size: list[float],
    ) -> list[tuple[str, dict[str, Any], float, float]]:
        quantized = tuple(
            int(round(math.log(max(float(value), 0.01)) / 0.12))
            for value in target_size
        )
        cache_key = (fine, group[0], group[1], quantized)
        cached = self.slot_fit_cache.get(cache_key)
        if cached is not None:
            return cached
        fits = []
        for uid, asset in self.by_fine.get(fine, []):
            if slot_group(asset) != group:
                continue
            score, scale, residual = uniform_shape_fit(target_size, normalized_native(asset))
            maximum_residual = max(abs(float(value)) for value in residual)
            if score < 0.66 or maximum_residual > 0.38 or not 0.48 <= scale <= 1.85:
                continue
            fits.append((uid, asset, float(score), float(scale)))
        fits.sort(key=lambda row: (-row[2], row[0]))
        self.slot_fit_cache[cache_key] = fits[:384]
        return self.slot_fit_cache[cache_key]

    def choose_slot_asset(
        self,
        fine: str,
        group: tuple[str, str],
        target_size: list[float],
        used: set[str],
        scene_uid: Counter[str],
        scene: str,
    ) -> tuple[str, dict[str, Any], float, float] | None:
        compatible = self.compatible_slot_assets(fine, group, target_size)
        choices = [row for row in compatible if row[0] not in used]
        if not choices:
            return None
        return min(choices, key=lambda row: (
            self.uid_counts[row[0]] + scene_uid[row[0]],
            -row[2],
            stable_int(self.seed, scene, "slot-uid", row[0]),
        ))

    @staticmethod
    def apply_slot_asset(
        record: dict[str, Any],
        source_record: dict[str, Any],
        uid: str,
        asset: dict[str, Any],
        score: float,
        scale: float,
        rooms: list[list[list[float]]],
        source_uid: str,
    ) -> None:
        probe = {
            "obb": source_record.get("resolved_obb", source_record["obb"]),
            "aabb_min": source_record.get("resolved_aabb_min", source_record.get("aabb_min")),
        }
        resolved, pose = resolved_for_asset(probe, asset, scale, asset["placement_role"], rooms)
        record["class"] = asset["semantic_category"]
        record["asset"] = make_asset_record(asset, scale)
        record["fine_class"] = asset["fine_category"]
        record["placement_role"] = asset["placement_role"]
        record["resolved_obb"] = resolved
        record["resolved_aabb_min"], record["resolved_aabb_max"] = aabb_from_obb(resolved)
        record["render_pose"] = pose
        record["shape_score"] = round(score, 6)
        record["render_instance_id"] = source_record.get("render_instance_id")
        record.setdefault("provenance", {}).setdefault("repairs", []).append({
            "type": "adaptive_fine110_same_slot_assignment_v18",
            "source_asset_uid": source_uid,
            "target_asset_uid": uid,
            "target_fine_category": asset["fine_category"],
            "policy": "same_coarse_semantic_exact_role_uniform_shape_fit",
        })

    def assign_source_slots(
        self,
        doc: dict[str, Any],
        source_slots: list[tuple[str, dict[str, Any]]],
        target: int,
        split: str,
        scene_fine: Counter[str],
        scene_uid: Counter[str],
        used: set[str],
    ) -> None:
        scene = str(doc.get("scene"))
        rooms = room_polygons(doc.get("structure", []))
        regular = [row for row in source_slots if not supported_parent_ids(row[1])]
        supported = [row for row in source_slots if supported_parent_ids(row[1])]
        regular.sort(key=lambda row: (
            0 if str(row[1].get("placement_role")) in CRITICAL_ROLES else 1,
            0 if row[1].get("provenance", {}).get("origin") != "generated" else 1,
            stable_int(self.seed, scene, "source-slot", row[0]),
        ))
        supported.sort(key=lambda row: stable_int(self.seed, scene, "source-supported", row[0]))
        for iid, source_record in regular + supported:
            if len(fixed_items(doc)) >= target:
                break
            parents = supported_parent_ids(source_record)
            if parents and not all(
                doc.get("instances", {}).get(parent, {}).get("asset", {}).get("asset_id")
                for parent in parents
            ):
                self.stats["source_slot_missing_parent"] += 1
                continue
            source_asset = source_record.get("asset", {})
            source_uid = str(source_asset.get("asset_id", ""))
            group = (
                str(source_asset.get("semantic_category", source_record.get("class"))),
                str(source_asset.get("placement_role", source_record.get("placement_role"))),
            )
            target_size = normalized_target(
                source_record.get("resolved_obb", source_record.get("obb", {})).get("size", [1, 1, 1])
            )
            source_fine = str(source_record.get("fine_class", source_asset.get("source_category", "")))
            fine_order = []
            if (
                source_fine in self.by_fine
                and scene_fine[source_fine] < fine_cap(source_fine)
                and (split != "train" or self.remaining(source_fine, scene_fine, split) > 0)
            ):
                fine_order.append(source_fine)
            fine_order.extend(
                fine for fine in self.category_order(
                    scene, scene_fine, split, allowed_group=group,
                )
                if fine not in fine_order
            )
            assigned = False
            for fine in fine_order:
                selected = self.choose_slot_asset(
                    fine, group, target_size, used, scene_uid, scene,
                )
                if selected is None:
                    continue
                uid, asset, score, scale = selected
                record = doc["instances"][iid]
                self.apply_slot_asset(
                    record, source_record, uid, asset, score, scale, rooms, source_uid,
                )
                scene_fine[fine] += 1
                scene_uid[uid] += 1
                used.add(uid)
                if fine != source_fine:
                    self.stats["same_slot_fine_replacements"] += 1
                elif uid != source_uid:
                    self.stats["same_fine_uid_rotations"] += 1
                else:
                    self.stats["exact_source_retentions"] += 1
                assigned = True
                break
            if not assigned:
                self.stats["source_slots_unassigned"] += 1

    def try_direct_fine(
        self,
        doc: dict[str, Any],
        fine: str,
        split: str,
        scene_fine: Counter[str],
        scene_uid: Counter[str],
        used: set[str],
        known_contexts: set[str],
        phase: str,
        attempt_ordinal: int,
    ) -> bool:
        if scene_fine[fine] >= fine_cap(fine):
            return False
        if split == "train" and self.remaining(fine, scene_fine, split) <= 0:
            return False
        scene = str(doc.get("scene"))
        strict_candidates = [
            (uid, asset, False) for uid, asset in self.by_fine.get(fine, [])
            if uid not in used
            and str(asset.get("placement_role")) in DIRECT_ROLES
            and context_allows(asset, known_contexts)
            and direct_shape_allows(asset)
        ]
        relaxed_candidates = []
        if not strict_candidates:
            for uid, source_asset in self.by_fine.get(fine, []):
                if (
                    uid in used
                    or str(source_asset.get("placement_role")) not in DIRECT_ROLES
                    or not direct_shape_allows(source_asset)
                ):
                    continue
                asset = dict(source_asset)
                asset["allowed_room_contexts"] = ["any"]
                relaxed_candidates.append((uid, asset, True))
        candidates = strict_candidates or relaxed_candidates
        candidates.sort(key=lambda row: (
            self.uid_counts[row[0]] + scene_uid[row[0]],
            stable_int(self.seed, scene, phase, attempt_ordinal, row[0]),
        ))
        for uid, asset, context_fallback in candidates[: self.asset_scan]:
            if not scene_cap_allows(asset, doc):
                continue
            for trial in range(max(1, self.placement_trials)):
                salt = f"v18:{phase}:{fine}:{attempt_ordinal}:{trial}:{uid}"
                iid, method = place_asset(doc, uid, asset, self.seed, placement_salt=salt)
                self.stats["direct_pose_attempts"] += 1
                if iid is None:
                    continue
                record = doc["instances"][iid]
                record.setdefault("provenance", {}).update({
                    "generator": "build_adaptive_fine110_full_v18",
                    "placement_phase": phase,
                    "fine_balance_target": self.fine_quota.get(fine),
                    "fine_balance_soft_cap": self.fine_cap_quota.get(fine),
                    "placement_method": method,
                    "room_context_fallback": context_fallback,
                })
                scene_fine[fine] += 1
                scene_uid[uid] += 1
                used.add(uid)
                self.stats[f"direct_added:{phase}"] += 1
                if context_fallback:
                    self.stats["room_context_fallback"] += 1
                return True
        return False

    def fill_phase(
        self,
        doc: dict[str, Any],
        target: int,
        split: str,
        scene_fine: Counter[str],
        scene_uid: Counter[str],
        used: set[str],
        known_contexts: set[str],
        phase: str,
        allowed_roles: set[str] | None,
        stop_wall_count: int | None = None,
    ) -> None:
        scene = str(doc.get("scene"))
        failures: Counter[str] = Counter()
        ordinal = 0
        while len(fixed_items(doc)) < target:
            if stop_wall_count is not None:
                _, _, roles = scene_counts(doc)
                if roles["wall_mounted"] >= stop_wall_count:
                    break
            order = self.category_order(
                scene, scene_fine, split, allowed_roles=allowed_roles,
            )
            order = [fine for fine in order if failures[fine] < 2]
            if not order:
                break
            placed = False
            for fine in order[: self.category_scan]:
                ordinal += 1
                if self.try_direct_fine(
                    doc, fine, split, scene_fine, scene_uid, used,
                    known_contexts, phase, ordinal,
                ):
                    placed = True
                    if str(self.by_fine[fine][0][1].get("placement_role")) in {
                        "floor_freestanding", "floor_against_wall"
                    }:
                        failures.clear()
                    break
                failures[fine] += 1
            if not placed:
                break

    def prune_invalid_result(self, doc: dict[str, Any]) -> dict[str, int]:
        removed_collision = 0
        removed_orphan = 0
        for _ in range(16):
            pairs = collision_pairs(doc)
            if not pairs:
                break
            victims = set()
            for left, right in pairs:
                if left in victims or right in victims:
                    continue
                victim = min(
                    (left, right),
                    key=lambda iid: (
                        0 if doc["instances"][iid].get("provenance", {}).get("origin") == "generated" else 1,
                        0 if doc["instances"][iid].get("placement_role") in {
                            "supported_small", "soft_surface", "wall_mounted"
                        } else 1,
                        stable_int(self.seed, doc.get("scene"), "collision-victim", iid),
                    ),
                )
                victims.add(victim)
            if not victims:
                break
            for iid in victims:
                clear_render_binding(doc["instances"][iid], "v18_post_assignment_collision_pruned")
                removed_collision += 1
            report = repair_orphaned_supports(doc, self.assets, self.seed)
            removed_orphan += len(report["unassigned"])
        return {"collision": removed_collision, "orphan": removed_orphan}

    def process_scene(
        self,
        row: dict[str, Any],
        output: Path,
        build_signature: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        doc = copy.deepcopy(row['_prepared_doc']) if '_prepared_doc' in row else read_json(Path(row["output"]))
        scene = str(row.get("scene", doc.get("scene")))
        split = str(row.get("split", "train"))
        target = int(row["adaptive_target"])
        wall_target = int(row["wall_target"])
        source_slots = [
            (iid, copy.deepcopy(record)) for iid, record in fixed_items(doc)
            if str(record.get("asset", {}).get("asset_id")) in self.assets
        ]
        source_fixed = len(source_slots)
        for _, record in fixed_items(doc):
            clear_render_binding(record, "v18_global_fine_rebuild")

        scene_fine: Counter[str] = Counter()
        scene_uid: Counter[str] = Counter()
        used: set[str] = set()
        self.assign_source_slots(
            doc, source_slots, target, split, scene_fine, scene_uid, used,
        )
        polygons = room_polygons(doc.get("structure", []))
        contexts = room_contexts(doc, polygons)
        known_contexts = set().union(*contexts) if contexts else set()

        self.fill_phase(
            doc, target, split, scene_fine, scene_uid, used, known_contexts,
            "critical", CRITICAL_ROLES,
        )
        self.fill_phase(
            doc, target, split, scene_fine, scene_uid, used, known_contexts,
            "wall", {"wall_mounted"}, stop_wall_count=wall_target,
        )
        self.fill_phase(
            doc, target, split, scene_fine, scene_uid, used, known_contexts,
            "general", None,
        )

        orphan_report = repair_orphaned_supports(doc, self.assets, self.seed)
        collision_report = repair_collisions(doc, self.assets, self.seed)
        orphan_after_collision = repair_orphaned_supports(doc, self.assets, self.seed + 1)
        pruned = self.prune_invalid_result(doc)
        final_pairs = collision_pairs(doc)
        if final_pairs:
            raise RuntimeError(f"unresolved collision pairs: {final_pairs[:5]}")

        final = fixed_items(doc)
        final_uids = [str(record["asset"]["asset_id"]) for _, record in final]
        if len(final_uids) != len(set(final_uids)):
            raise RuntimeError("duplicate asset UID in one scene")
        final_fine = Counter(str(record.get("fine_class")) for _, record in final)
        final_uid = Counter(final_uids)
        if split == "train":
            for fine, amount in final_fine.items():
                if self.fine_counts[fine] + amount > self.fine_cap_quota[fine]:
                    raise RuntimeError(
                        f"fine quota exceeded {fine}: "
                        f"{self.fine_counts[fine]}+{amount}>{self.fine_cap_quota[fine]}"
                    )
            self.fine_counts.update(final_fine)
            self.uid_counts.update(final_uid)
        else:
            self.val_fine_counts.update(final_fine)

        for render_id, (iid, record) in enumerate(sorted(final), 1):
            record["render_instance_id"] = render_id
            record["training_semantic"] = record.get("fine_class")

        _, _, roles = scene_counts(doc)
        doc["version"] = 18
        doc["layout_policy"] = BUILD_SCHEMA
        doc["adaptive_fine110_v18"] = {
            "build_signature": build_signature,
            "source_layout": str(Path(row["output"]).resolve()),
            "source_fixed_assets": source_fixed,
            "target_fixed_assets": target,
            "target_wall_mounted": wall_target,
            "after_fixed_assets": len(final),
            "after_wall_mounted": roles["wall_mounted"],
            "training_semantic_field": "fine_class",
            "fine_semantic_count": len(self.by_fine),
            "fine_balance_metric": "train_raw_physical_layout_occurrences",
            "uid_balance_policy": "round_robin_within_fine_and_shape_slot",
            "adaptive_metrics": row["adaptive_metrics"],
            "orphan_unassigned": (
                len(orphan_report["unassigned"])
                + len(orphan_after_collision["unassigned"])
                + pruned["orphan"]
            ),
            "collision_relocated": len(collision_report["relocated_instances"]),
            "collision_unassigned": (
                len(collision_report["unassigned_instances"]) + pruned["collision"]
            ),
        }
        if not row.get('_return_doc'):
            atomic_compact_json(output, doc)
        meta = {
            "scene": scene, "scene_key": scene, "base_scene": row.get("base_scene", scene),
            "split": split, "fixed_asset_instances": len(final),
            "wall_mounted_instances": roles["wall_mounted"],
            "adaptive_target": target, "wall_target": wall_target,
            "floor_area_m2": row["adaptive_metrics"]["floor_area_m2"],
            "output": str(output.resolve()),
            "source_ordinal": row["source_ordinal"],
        }
        detail = {
            "fine": dict(final_fine), "uid": dict(final_uid),
            "below_target": len(final) < target,
            "below_wall_target": roles["wall_mounted"] < wall_target,
        }
        if row.get('_return_doc'):
            detail['doc'] = doc
        return meta, detail


def process_shard(payload: dict[str, Any]) -> dict[str, Any]:
    shard = int(payload["shard"])
    assets_doc = read_json(Path(payload["catalog"]))
    assets = {
        uid: asset for uid, asset in assets_doc["assets"].items()
        if asset_selection_usable(asset)
    }
    planner = ShardPlanner(
        assets=assets,
        fine_quota=payload["fine_quota"],
        fine_cap_quota=payload["fine_cap_quota"],
        seed=int(payload["seed"]) + shard * 100003,
        placement_trials=int(payload["placement_trials"]),
        asset_scan=int(payload["asset_scan"]),
        category_scan=int(payload["category_scan"]),
    )
    output_root = Path(payload["out"])
    shard_root = output_root / "shards"
    shard_root.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    density: list[int] = []
    targets: list[int] = []
    wall_density: list[int] = []
    wall_targets: list[int] = []
    below_target = 0
    below_wall = 0
    rows = payload["rows"]
    for ordinal, row in enumerate(rows, 1):
        scene = str(row["scene"])
        output = output_root / "layouts" / scene / payload["output_name"]
        try:
            resumed = False
            if payload["skip_existing"] and output.is_file():
                doc = read_json(output)
                metadata = doc.get("adaptive_fine110_v18") or {}
                if metadata.get("build_signature") == payload["build_signature"]:
                    final = fixed_items(doc)
                    final_fine = Counter(str(record.get("fine_class")) for _, record in final)
                    final_uid = Counter(str(record["asset"]["asset_id"]) for _, record in final)
                    if row["split"] == "train" and all(
                        planner.fine_counts[fine] + amount <= planner.fine_cap_quota[fine]
                        for fine, amount in final_fine.items()
                    ):
                        planner.fine_counts.update(final_fine)
                        planner.uid_counts.update(final_uid)
                        resumed = True
                    elif row["split"] != "train":
                        planner.val_fine_counts.update(final_fine)
                        resumed = True
                    if resumed:
                        _, _, roles = scene_counts(doc)
                        meta = {
                            "scene": scene, "scene_key": scene,
                            "base_scene": row.get("base_scene", scene),
                            "split": row["split"], "fixed_asset_instances": len(final),
                            "wall_mounted_instances": roles["wall_mounted"],
                            "adaptive_target": row["adaptive_target"],
                            "wall_target": row["wall_target"],
                            "floor_area_m2": row["adaptive_metrics"]["floor_area_m2"],
                            "output": str(output.resolve()),
                            "source_ordinal": row["source_ordinal"],
                        }
                        detail = {
                            "below_target": len(final) < int(row["adaptive_target"]),
                            "below_wall_target": roles["wall_mounted"] < int(row["wall_target"]),
                        }
                        planner.stats["resumed"] += 1
            if not resumed:
                meta, detail = planner.process_scene(
                    row, output, payload["build_signature"],
                )
                planner.stats["processed"] += 1
            manifest.append(meta)
            density.append(int(meta["fixed_asset_instances"]))
            targets.append(int(meta["adaptive_target"]))
            wall_density.append(int(meta["wall_mounted_instances"]))
            wall_targets.append(int(meta["wall_target"]))
            below_target += int(detail["below_target"])
            below_wall += int(detail["below_wall_target"])
        except Exception as error:
            failure = {
                "scene": scene, "source": row["output"],
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(limit=12),
            }
            failures.append(failure)
            with (shard_root / f"failures_{shard:03d}.jsonl").open(
                "a", encoding="utf-8"
            ) as handle:
                handle.write(json.dumps(failure, ensure_ascii=False, separators=(",", ":")) + "\n")
            print(f"[v18 failure shard={shard:02d}] scene={scene} {failure['error']}", flush=True)
        if ordinal % 100 == 0 or ordinal == len(rows):
            quota_total = sum(planner.fine_quota.values())
            used_total = sum(planner.fine_counts.values())
            print(
                f"[v18 shard={shard:02d}] {ordinal}/{len(rows)} "
                f"ok={len(manifest)} fail={len(failures)} below={below_target} "
                f"wall_below={below_wall} fine_quota={used_total}/{quota_total}",
                flush=True,
            )

    manifest_path = shard_root / f"manifest_{shard:03d}.jsonl"
    atomic_jsonl(manifest_path, manifest)
    summary = {
        "shard": shard,
        "assigned": len(rows),
        "completed": len(manifest),
        "failed": len(failures),
        "manifest": str(manifest_path.resolve()),
        "fine_quota": dict(planner.fine_quota),
        "fine_cap_quota": dict(planner.fine_cap_quota),
        "fine_counts": dict(planner.fine_counts),
        "uid_counts": dict(planner.uid_counts),
        "val_fine_counts": dict(planner.val_fine_counts),
        "density": density,
        "targets": targets,
        "wall_density": wall_density,
        "wall_targets": wall_targets,
        "below_target": below_target,
        "below_wall_target": below_wall,
        "planner_stats": dict(planner.stats),
        "failure_preview": failures[:50],
    }
    atomic_json(shard_root / f"summary_{shard:03d}.json", summary)
    return summary


def partition_fine_targets(
    global_targets: dict[str, int], shard_capacities: list[int], seed: int,
) -> list[dict[str, int]]:
    total_capacity = sum(shard_capacities)
    output = [dict() for _ in shard_capacities]
    for fine, target in global_targets.items():
        exact = [target * capacity / max(total_capacity, 1) for capacity in shard_capacities]
        assigned = [math.floor(value) for value in exact]
        remainder = target - sum(assigned)
        order = sorted(
            range(len(shard_capacities)),
            key=lambda shard: (
                -(exact[shard] - assigned[shard]),
                stable_int(seed, "quota-remainder", fine, shard),
            ),
        )
        for shard in order[:remainder]:
            assigned[shard] += 1
        for shard, amount in enumerate(assigned):
            output[shard][fine] = amount
    return output


def write_markdown_report(
    path: Path,
    summary: dict[str, Any],
    category_rows: list[dict[str, Any]],
) -> None:
    fine = summary["fine_balance"]
    uid = summary["uid_balance"]
    density = summary["scene_density"]
    wall = summary["wall_density"]
    lines = [
        "# v18 自适应 110 细类均衡报告",
        "",
        f"- Layout 数：{summary['scenes']:,}（train {summary['train_scenes']:,} / val {summary['val_scenes']:,}）",
        f"- 场景资产数：min {density['minimum']} / median {density['median']} / mean {density['mean']:.2f} / max {density['maximum']}",
        f"- 墙面资产数：min {wall['minimum']} / median {wall['median']} / mean {wall['mean']:.2f} / max {wall['maximum']}",
        f"- Fine raw occurrence：min {fine['minimum']:,} / median {fine['median']:,} / max {fine['maximum']:,} / max:min {fine['ratio_max_min']:.4f}x",
        f"- UID：min {uid['minimum']:,} / median {uid['median']:,} / max {uid['maximum']:,}",
        f"- 未达自适应数量目标的场景：{summary['scenes_below_target']:,}",
        f"- 未达墙面数量目标的场景：{summary['scenes_below_wall_target']:,}",
        "",
        "| Fine category | Role | Usable UID | Floor | Soft cap | Train occurrences | Floor gap | UID min | UID median | UID max |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in category_rows:
        lines.append(
            f"| {row['fine_category']} | {row['placement_role']} | {row['usable_uids']:,} | "
            f"{row['target']:,} | {row['soft_cap']:,} | {row['train_occurrences']:,} | {row['gap']:,} | "
            f"{row['uid_min']:,} | {row['uid_median']:,} | {row['uid_max']:,} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = arguments()
    args.source_manifest = args.source_manifest.resolve()
    args.catalog = args.catalog.resolve()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    catalog_doc = read_json(args.catalog)
    assets = {
        uid: asset for uid, asset in catalog_doc["assets"].items()
        if asset_selection_usable(asset)
    }
    fine_categories = sorted({str(asset["fine_category"]) for asset in assets.values()})
    if len(fine_categories) != 110:
        raise RuntimeError(
            f"expected exactly 110 usable fine categories, found {len(fine_categories)}"
        )
    rows = []
    for source_ordinal, row in enumerate(iter_jsonl(args.source_manifest)):
        if args.limit is not None and len(rows) >= args.limit:
            break
        scene = str(row.get("scene", row.get("base_scene")))
        rows.append({
            **row,
            "scene": scene,
            "source_ordinal": source_ordinal,
            "split": str(row.get("split", "train")),
        })
    if not rows:
        raise RuntimeError("source manifest is empty")

    build_parameters = {
        "schema": BUILD_SCHEMA,
        "source_manifest": str(args.source_manifest),
        "source_manifest_sha256": sha256(args.source_manifest),
        "catalog": str(args.catalog),
        "catalog_sha256": sha256(args.catalog),
        "target_config": target_config(args),
        "placement_trials": args.placement_trials,
        "asset_scan": args.asset_scan,
        "category_scan": args.category_scan,
        "fine_floor_fraction": args.fine_floor_fraction,
        "fine_cap_multiplier": args.fine_cap_multiplier,
        "seed": args.seed,
        "rows": len(rows),
    }
    build_signature = hashlib.sha256(
        json.dumps(build_parameters, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    build_parameters["build_signature"] = build_signature
    atomic_json(args.out / "build_parameters.json", build_parameters)

    index_path = args.out / "input_index_v18.jsonl"
    indexed = []
    if index_path.is_file() and args.skip_existing:
        candidate = list(iter_jsonl(index_path))
        if len(candidate) == len(rows) and all(
            int(row.get("source_ordinal", -1)) == index
            for index, row in enumerate(candidate)
        ):
            indexed = candidate
            print(f"[index] reused {len(indexed)} cached rows", flush=True)
    if not indexed:
        indexed = build_input_index(rows, args)

    audit = {
        "schema": f"{BUILD_SCHEMA}-input-audit",
        "scenes": len(indexed),
        "train_scenes": sum(row["split"] == "train" for row in indexed),
        "val_scenes": sum(row["split"] != "train" for row in indexed),
        "source_density": distribution([row["source_fixed_assets"] for row in indexed]),
        "adaptive_target_density": distribution([row["adaptive_target"] for row in indexed]),
        "wall_target_density": distribution([row["wall_target"] for row in indexed]),
        "floor_area_m2": distribution([
            float(row["adaptive_metrics"]["floor_area_m2"]) for row in indexed
        ]),
        "train_target_capacity": sum(
            int(row["adaptive_target"]) for row in indexed if row["split"] == "train"
        ),
        "val_target_capacity": sum(
            int(row["adaptive_target"]) for row in indexed if row["split"] != "train"
        ),
        "fine_categories": len(fine_categories),
        "usable_uids": len(assets),
    }
    atomic_json(args.out / "input_audit_v18.json", audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
    if args.audit_only:
        return

    total_train_capacity = int(audit["train_target_capacity"])
    balanced_floor_capacity = round(total_train_capacity * args.fine_floor_fraction)
    quotient, remainder = divmod(balanced_floor_capacity, len(fine_categories))
    category_order = sorted(
        fine_categories,
        key=lambda fine: stable_int(args.seed, "global-fine-remainder", fine),
    )
    global_targets = {
        fine: quotient + int(index < remainder)
        for index, fine in enumerate(category_order)
    }
    global_caps = {
        fine: max(global_targets[fine], math.ceil(global_targets[fine] * args.fine_cap_multiplier))
        for fine in fine_categories
    }

    workers = max(1, min(args.workers, len(indexed)))
    shards: list[list[dict[str, Any]]] = [[] for _ in range(workers)]
    for row in indexed:
        shard = stable_int(args.seed, "worker-shard", row["scene"]) % workers
        shards[shard].append(row)
    for shard in shards:
        shard.sort(key=lambda row: stable_int(args.seed, "processing-order", row["scene"]))
    shard_capacities = [
        sum(int(row["adaptive_target"]) for row in shard if row["split"] == "train")
        for shard in shards
    ]
    shard_quotas = partition_fine_targets(global_targets, shard_capacities, args.seed)
    shard_cap_quotas = partition_fine_targets(global_caps, shard_capacities, args.seed + 17)
    quota_doc = {
        "global_targets": global_targets,
        "global_soft_caps": global_caps,
        "shard_train_capacities": shard_capacities,
        "shard_quotas": shard_quotas,
        "shard_soft_caps": shard_cap_quotas,
        "total_train_capacity": total_train_capacity,
    }
    atomic_json(args.out / "fine_quota_plan_v18.json", quota_doc)

    common = {
        "catalog": str(args.catalog), "out": str(args.out),
        "output_name": args.output_name, "seed": args.seed,
        "placement_trials": args.placement_trials,
        "asset_scan": args.asset_scan, "category_scan": args.category_scan,
        "skip_existing": args.skip_existing,
        "build_signature": build_signature,
    }
    payloads = [
        {
            **common, "shard": shard, "rows": shards[shard],
            "fine_quota": shard_quotas[shard],
            "fine_cap_quota": shard_cap_quotas[shard],
        }
        for shard in range(workers)
    ]
    summaries = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(process_shard, payload) for payload in payloads]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            summaries.append(result)
            print(
                f"[aggregate] shard={result['shard']} completed={result['completed']} "
                f"failed={result['failed']}",
                flush=True,
            )
    summaries.sort(key=lambda row: int(row["shard"]))

    manifest = []
    train_fine: Counter[str] = Counter()
    train_uid: Counter[str] = Counter()
    val_fine: Counter[str] = Counter()
    density: list[int] = []
    targets: list[int] = []
    wall_density: list[int] = []
    wall_targets: list[int] = []
    for summary in summaries:
        manifest.extend(iter_jsonl(Path(summary["manifest"])))
        train_fine.update({key: int(value) for key, value in summary["fine_counts"].items()})
        train_uid.update({key: int(value) for key, value in summary["uid_counts"].items()})
        val_fine.update({key: int(value) for key, value in summary["val_fine_counts"].items()})
        density.extend(int(value) for value in summary["density"])
        targets.extend(int(value) for value in summary["targets"])
        wall_density.extend(int(value) for value in summary["wall_density"])
        wall_targets.extend(int(value) for value in summary["wall_targets"])
    manifest.sort(key=lambda row: int(row["source_ordinal"]))
    manifest_path = args.out / "scene_manifest_adaptive_fine110_v18.jsonl"
    atomic_jsonl(manifest_path, manifest)

    category_assets: dict[str, list[str]] = defaultdict(list)
    category_roles: dict[str, set[str]] = defaultdict(set)
    for uid, asset in assets.items():
        fine = str(asset["fine_category"])
        category_assets[fine].append(uid)
        category_roles[fine].add(str(asset["placement_role"]))
    category_rows = []
    for fine in sorted(fine_categories):
        uid_values = sorted(train_uid[uid] for uid in category_assets[fine])
        actual = train_fine[fine]
        category_rows.append({
            "fine_category": fine,
            "placement_role": "|".join(sorted(category_roles[fine])),
            "usable_uids": len(uid_values),
            "target": global_targets[fine],
            "soft_cap": global_caps[fine],
            "train_occurrences": actual,
            "val_occurrences": val_fine[fine],
            "gap": max(0, global_targets[fine] - actual),
            "completion": round(actual / max(global_targets[fine], 1), 8),
            "uid_min": uid_values[0],
            "uid_median": statistics.median(uid_values),
            "uid_mean": round(sum(uid_values) / len(uid_values), 6),
            "uid_max": uid_values[-1],
        })
    atomic_jsonl(args.out / "fine_category_counts_v18.jsonl", category_rows)
    atomic_jsonl(args.out / "uid_counts_v18.jsonl", [
        {
            "asset_uid": uid,
            "fine_category": assets[uid]["fine_category"],
            "semantic_category": assets[uid]["semantic_category"],
            "placement_role": assets[uid]["placement_role"],
            "train_occurrences": train_uid[uid],
        }
        for uid in sorted(assets)
    ])

    fine_values = [train_fine[fine] for fine in fine_categories]
    uid_values = [train_uid[uid] for uid in assets]
    target_gaps = [target - actual for target, actual in zip(targets, density)]
    wall_gaps = [target - actual for target, actual in zip(wall_targets, wall_density)]
    fine_dist = distribution(fine_values)
    fine_dist["ratio_max_min"] = round(max(fine_values) / max(min(fine_values), 1), 8)
    uid_dist = distribution(uid_values)
    aggregate = {
        "schema": BUILD_SCHEMA,
        "build_signature": build_signature,
        "manifest": str(manifest_path.resolve()),
        "scenes": len(manifest),
        "train_scenes": sum(row["split"] == "train" for row in manifest),
        "val_scenes": sum(row["split"] != "train" for row in manifest),
        "fine_categories": len(fine_categories),
        "usable_uids": len(assets),
        "scene_density": distribution(density),
        "adaptive_targets": distribution(targets),
        "adaptive_target_gap": distribution(target_gaps),
        "scenes_within_5_of_target": sum(gap <= 5 for gap in target_gaps),
        "wall_density": distribution(wall_density),
        "wall_targets": distribution(wall_targets),
        "wall_target_gap": distribution(wall_gaps),
        "scenes_below_target": sum(
            int(summary["below_target"]) for summary in summaries
        ),
        "scenes_below_wall_target": sum(
            int(summary["below_wall_target"]) for summary in summaries
        ),
        "fine_balance": fine_dist,
        "uid_balance": uid_dist,
        "fine_target_minimum": min(global_targets.values()),
        "fine_target_maximum": max(global_targets.values()),
        "fine_categories_below_95pct_target": sum(
            row["completion"] < 0.95 for row in category_rows
        ),
        "fine_total_deficit": sum(row["gap"] for row in category_rows),
        "failed_scenes": sum(int(summary["failed"]) for summary in summaries),
        "needs_copy_fill": (
            any(row["completion"] < 0.95 for row in category_rows)
            or fine_dist["ratio_max_min"] > 2.40
        ),
        "category_top10": sorted(
            category_rows, key=lambda row: (-row["train_occurrences"], row["fine_category"])
        )[:10],
        "category_bottom10": sorted(
            category_rows, key=lambda row: (row["train_occurrences"], row["fine_category"])
        )[:10],
        "shard_summaries": [
            {
                key: value for key, value in summary.items()
            if key not in {
                    "fine_quota", "fine_cap_quota", "fine_counts", "uid_counts", "val_fine_counts",
                    "density", "targets", "wall_density", "wall_targets",
                }
            }
            for summary in summaries
        ],
    }
    atomic_json(args.out / "summary_v18.json", aggregate)
    write_markdown_report(args.out / "FINE110_BALANCE_REPORT_V18.md", aggregate, category_rows)
    print(json.dumps(aggregate, ensure_ascii=False, indent=2), flush=True)
    if aggregate["failed_scenes"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
