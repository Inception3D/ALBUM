from __future__ import annotations

import argparse
import copy
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from ase_balance_layouts_v4 import (
    FLOOR_PARENT_CLASSES,
    OPENINGS,
    STRUCTURAL,
    SOFT_PARENT_CLASSES,
    aabb_from_obb,
    asset_selection_usable,
    atomic_json,
    boxes_overlap,
    find_asset_pose,
    generated_record,
    make_asset_record,
    normalized_native,
    normalized_target,
    place_asset,
    point_segment,
    polygon_area,
    resolved_for_asset,
    room_inward_yaw,
    room_contexts,
    room_polygons,
    stable_int,
    uniform_shape_fit,
    wrap_pi,
)


ROOT = Path(__file__).resolve().parent
ALLOWED_DENSITY_ROLES = {
    "floor_freestanding", "floor_against_wall", "floor_covering",
    "wall_mounted", "supported_small", "ceiling_mounted",
}
ROLE_CAP = {
    "floor_covering": 2,
    "floor_freestanding": 10,
    "floor_against_wall": 10,
    "wall_mounted": 10,
    "supported_small": 12,
    "soft_surface": 2,
    "ceiling_mounted": 2,
}
SEMANTIC_CAP = {
    "bed": 1,
    "sofa": 2,
    "shelf": 3,
    "storage_furniture": 3,
    "cabinet": 3,
    "table": 4,
    "chair": 2,
    "sitting_furniture": 2,
    "lamp": 3,
    "picture_frame_or_painting": 3,
    "mirror": 3,
    "pillow": 4,
    "electronic_device": 2,
    "exercise_equipment": 1,
    "musical_instrument": 1,
    "small_object": 4,
    "tool": 2,
    "plant_or_flower_pot": 2,
    "container": 3,
    "appliance": 2,
}
FINE_CAP = {
    "display": 1,
    "monitor": 1,
    "computer_monitor": 1,
    "television": 1,
    "piano": 1,
    "wall_lamp": 2,
    "wall_cabinet": 1,
    "picture_frame": 2,
    "painting": 2,
    "blanket": 1,
    "exercise_bike": 1,
    "exercise_equipment": 1,
    "cap_pen": 1,
    "mechanical_pen": 1,
    "remote": 1,
    "washing_machine": 1,
    "nightstand": 2,
    "floor_lamp": 2,
}
FINE_ROOM_CONTEXTS = {
    "washing_machine": {"bathroom", "utility", "laundry"},
    "dishwasher": {"kitchen", "utility"},
    "refrigerator": {"kitchen"},
    "oven": {"kitchen"},
    "stove": {"kitchen"},
    "toilet": {"bathroom"},
    "bathtub": {"bathroom"},
    "shower": {"bathroom"},
    "tool_box": {"utility", "garage"},
    "tool_cabinet": {"utility", "garage"},
    "dumpster": {"utility", "garage", "outdoor"},
    "wheelie_bin": {"utility", "garage", "outdoor"},
    "aerosol_can": {"utility", "garage"},
    "spray_bottle": {"kitchen", "bathroom", "utility"},
    "clasp_knife": {"kitchen", "utility"},
    "bucket": {"kitchen", "bathroom", "utility", "garage"},
}
PER_SCENE_SEMANTIC_LIMITS = {
    "chair": 2,
    "sitting_furniture": 2,
    "lamp": 3,
    "mirror": 2,
    "picture_frame_or_painting": 3,
    "pillow": 2,
}
SEMANTIC_GROUP_LIMITS = {
    "seating": ({"chair", "sitting_furniture", "sofa", "ottoman", "bench"}, 3),
    "lifestyle_anchor": ({"exercise_equipment", "musical_instrument"}, 1),
}
ANCHOR_CLASSES = {
    "bed", "sofa", "table", "cabinet", "shelf", "storage_furniture", "dresser",
}


def fixed_items(doc: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return [
        (str(iid), record)
        for iid, record in doc.get("instances", {}).items()
        if record.get("asset", {}).get("asset_id")
    ]


def allowed_overlap(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return a.get("placement_role") == "floor_covering" or b.get("placement_role") == "floor_covering"


def collision_pairs(doc: dict[str, Any]) -> list[tuple[str, str]]:
    rows = fixed_items(doc)
    pairs = []
    for index, (iid_a, a) in enumerate(rows):
        for iid_b, b in rows[index + 1 :]:
            if allowed_overlap(a, b):
                continue
            if boxes_overlap(a["resolved_obb"], b["resolved_obb"], margin=0.025):
                pairs.append((iid_a, iid_b))
    return pairs


def volume(record: dict[str, Any]) -> float:
    size = record["resolved_obb"]["size"]
    return float(size[0]) * float(size[1]) * float(size[2])


def mobility(record: dict[str, Any]) -> tuple[int, float, str]:
    role = record.get("placement_role")
    cls = record.get("class")
    if role == "soft_surface":
        priority = 0
    elif role in {"supported_small", "wall_mounted", "ceiling_mounted"}:
        priority = 1
    elif cls not in ANCHOR_CLASSES:
        priority = 2
    else:
        priority = 3
    return priority, volume(record), str(record.get("render_instance_id", ""))


def replace_resolved_pose(
    record: dict[str, Any], uid: str, asset: dict[str, Any], pose: tuple,
    reason: str, original_pose: dict | None = None,
) -> None:
    scale, bottom, yaw, relations, method = pose
    probe = generated_record(
        uid, asset, scale, bottom, yaw, relations, method,
        int(record.get("render_instance_id") or 0),
    )
    record["resolved_obb"] = probe["resolved_obb"]
    record["resolved_aabb_min"] = probe["resolved_aabb_min"]
    record["resolved_aabb_max"] = probe["resolved_aabb_max"]
    record["render_pose"] = probe["render_pose"]
    record["asset"] = probe["asset"]
    record["relations"] = probe["relations"]
    record["placement_role"] = asset["placement_role"]
    provenance = record.setdefault("provenance", {"origin": "recovered"})
    provenance.setdefault("repairs", []).append({
        "type": reason,
        "placement_method": method,
        "original_render_pose": original_pose,
    })


def reorient_against_wall(doc: dict[str, Any], catalog: dict[str, Any]) -> int:
    rooms = room_polygons(doc.get("structure", []))
    changed = 0
    for _, record in fixed_items(doc):
        if record.get("placement_role") not in {"floor_against_wall", "wall_mounted"}:
            continue
        uid = record["asset"]["asset_id"]
        asset = catalog.get(uid)
        if asset is None or asset.get("front_yaw") is None:
            continue
        original = record.get("obb", {})
        if float(original.get("front_score", 0.0)) >= 0.45:
            continue
        desired = room_inward_yaw(record["resolved_obb"]["center"], rooms)
        if desired is None:
            continue
        render_yaw = wrap_pi(float(desired) - float(asset["front_yaw"]))
        old_pose = copy.deepcopy(record["render_pose"])
        if abs(wrap_pi(render_yaw - float(old_pose["yaw"]))) < math.radians(5):
            continue
        scale = float(old_pose["scale_xyz"][0])
        pose = (scale, list(old_pose["bottom_center"]), render_yaw,
                list(record.get("relations", [])), "wall_inward_reorientation")
        replace_resolved_pose(record, uid, asset, pose, "wall_inward_reorientation", old_pose)
        changed += 1
    return changed


def center_wall_distance(record: dict[str, Any], rooms: list[list[list[float]]]) -> float:
    center = record["resolved_obb"]["center"][:2]
    return min((
        point_segment(center, polygon[index], polygon[(index + 1) % len(polygon)])[1]
        for polygon in rooms for index in range(len(polygon))
    ), default=math.inf)


def relocate_record(
    doc: dict[str, Any], iid: str, catalog: dict[str, Any], seed: int, reason: str,
) -> bool:
    record = doc["instances"].pop(iid)
    uid = record.get("asset", {}).get("asset_id")
    asset = catalog.get(uid)
    if asset is None:
        doc["instances"][iid] = record
        return False
    pose = find_asset_pose(doc, asset, seed, f"repair:{reason}:{iid}:{uid}")
    if pose is None:
        doc["instances"][iid] = record
        return False
    old_pose = copy.deepcopy(record.get("render_pose"))
    replace_resolved_pose(record, uid, asset, pose, reason, old_pose)
    doc["instances"][iid] = record
    return True


def unassign_render_asset(record: dict[str, Any], reason: str, detail: dict | None = None) -> None:
    record.setdefault("provenance", {}).setdefault("repairs", []).append({
        "type": reason, **(detail or {}),
    })
    for key in ("asset", "render_pose", "fine_class", "placement_role", "render_instance_id"):
        record.pop(key, None)


def apply_scene_visual_overrides(
    doc: dict[str, Any], catalog: dict[str, Any], overrides: dict[str, Any]
) -> list[dict[str, Any]]:
    scene_rows = overrides.get("scenes", {}).get(str(doc.get("scene")), {})
    rooms = room_polygons(doc.get("structure", []))
    applied = []
    for iid, row in scene_rows.items():
        record = doc.get("instances", {}).get(str(iid))
        if record is None:
            applied.append({"instance_id": str(iid), "status": "missing_instance"})
            continue
        replacement_uid = row.get("asset_uid")
        reason = str(row.get("reason", "visual_asset_override"))
        old_uid = record.get("asset", {}).get("asset_id")
        if replacement_uid is None:
            unassign_render_asset(record, "visual_asset_unassigned", {
                "reason": reason, "old_asset_uid": old_uid,
            })
            applied.append({
                "instance_id": str(iid), "old_asset_uid": old_uid,
                "asset_uid": None, "status": "unassigned", "reason": reason,
            })
            continue
        asset = catalog.get(str(replacement_uid))
        if asset is None or asset.get("status") != "accepted":
            raise ValueError(f"invalid visual override asset {replacement_uid!r} for {iid}")
        score, scale, residual = uniform_shape_fit(
            normalized_target(record["obb"]["size"]), normalized_native(asset)
        )
        if score < 0.55 or max(abs(value) for value in residual) > 0.70 or not (0.45 <= scale <= 1.80):
            raise ValueError(
                f"visual override {replacement_uid} does not fit slot {iid}: "
                f"score={score:.3f} scale={scale:.3f}"
            )
        resolved, pose = resolved_for_asset(
            record, asset, scale, record.get("placement_role"), rooms
        )
        record["asset"] = make_asset_record(asset, scale)
        record["fine_class"] = asset["fine_category"]
        record["placement_role"] = asset["placement_role"]
        record["resolved_obb"] = resolved
        record["resolved_aabb_min"], record["resolved_aabb_max"] = aabb_from_obb(resolved)
        record["render_pose"] = pose
        record.setdefault("provenance", {}).setdefault("repairs", []).append({
            "type": "visual_asset_replacement",
            "old_asset_uid": old_uid,
            "new_asset_uid": replacement_uid,
            "shape_score": round(score, 6),
            "reason": reason,
        })
        applied.append({
            "instance_id": str(iid), "old_asset_uid": old_uid,
            "asset_uid": replacement_uid, "status": "replaced", "reason": reason,
        })
    return applied


def repair_wall_backed_positions(doc: dict[str, Any], catalog: dict[str, Any], seed: int) -> dict:
    rooms = room_polygons(doc.get("structure", []))
    moved = 0
    unassigned = []
    for iid, record in list(fixed_items(doc)):
        if record.get("placement_role") != "floor_against_wall":
            continue
        half_depth = min(map(float, record["resolved_obb"]["size"][:2])) / 2
        if center_wall_distance(record, rooms) <= half_depth + 0.30:
            continue
        if relocate_record(doc, iid, catalog, seed, "wall_backed_relocation"):
            moved += 1
        else:
            record = doc["instances"][iid]
            unassign_render_asset(record, "wall_backed_asset_unassigned", {
                "center_wall_distance": round(center_wall_distance(record, rooms), 6),
                "reason": "no_collision_free_wall_anchor",
            })
            unassigned.append(iid)
    return {"relocated": moved, "unassigned": unassigned}


def repair_collisions(doc: dict[str, Any], catalog: dict[str, Any], seed: int) -> dict:
    moved = []
    unassigned = []
    initial = collision_pairs(doc)
    attempts: Counter[str] = Counter()
    for _ in range(max(20, len(initial) * 3)):
        pairs = collision_pairs(doc)
        if not pairs:
            break
        iid_a, iid_b = pairs[0]
        ordered = sorted((iid_a, iid_b), key=lambda iid: mobility(doc["instances"][iid]))
        repaired = False
        for iid in ordered:
            attempts[iid] += 1
            if attempts[iid] > 2:
                continue
            if relocate_record(doc, iid, catalog, seed, "collision_relocation"):
                moved.append(iid)
                repaired = True
                break
        if repaired:
            continue
        iid = ordered[0]
        record = doc["instances"][iid]
        unassign_render_asset(record, "collision_asset_unassigned", {
            "collides_with": iid_b if iid == iid_a else iid_a,
        })
        unassigned.append(iid)
    return {
        "initial_pairs": initial,
        "relocated_instances": moved,
        "unassigned_instances": unassigned,
        "remaining_pairs": collision_pairs(doc),
    }


def repair_orphaned_supports(doc: dict[str, Any], catalog: dict[str, Any], seed: int) -> dict:
    relocated = []
    unassigned = []
    for iid, record in list(fixed_items(doc)):
        relations = [row for row in record.get("relations", []) if row.get("type") == "supported_by"]
        if not relations:
            continue
        invalid = []
        for relation in relations:
            parent_id = str(relation.get("parent"))
            parent = doc.get("instances", {}).get(parent_id)
            if parent is None or not parent.get("asset", {}).get("asset_id"):
                invalid.append(parent_id)
        if not invalid:
            continue
        if relocate_record(doc, iid, catalog, seed, "orphaned_support_relocation"):
            relocated.append({"instance_id": iid, "missing_rendered_parents": invalid})
            continue
        record = doc["instances"][iid]
        unassign_render_asset(record, "orphaned_support_asset_unassigned", {
            "missing_rendered_parents": invalid,
            "reason": "support_parent_has_no_rendered_asset",
        })
        unassigned.append({"instance_id": iid, "missing_rendered_parents": invalid})
    return {"relocated": relocated, "unassigned": unassigned}


def class_and_role_counts(doc: dict[str, Any]) -> tuple[Counter, Counter, Counter]:
    classes = Counter()
    roles = Counter()
    fine = Counter()
    for _, record in fixed_items(doc):
        classes[str(record.get("class"))] += 1
        roles[str(record.get("placement_role"))] += 1
        fine[str(record.get("fine_class"))] += 1
    return classes, roles, fine


def prune_excess_repetition(
    doc: dict[str, Any], occurrence: dict[str, int] | None = None,
    occurrence_increment: int = 0,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for iid, record in fixed_items(doc):
        cls = str(record.get("class"))
        if cls in PER_SCENE_SEMANTIC_LIMITS:
            grouped.setdefault(cls, []).append((iid, record))
    removed = []
    for cls, rows in grouped.items():
        limit = PER_SCENE_SEMANTIC_LIMITS[cls]
        if len(rows) <= limit:
            continue
        ordered = sorted(
            rows,
            key=lambda row: (
                (occurrence or {}).get(row[1].get("asset", {}).get("asset_id"), 0),
                -int(row[1].get("n_frames") or 0),
                -int(row[1].get("n_points") or 0),
                str(row[0]),
            ),
        )
        kept = []
        kept_uids = set()
        for iid, record in ordered:
            uid = record.get("asset", {}).get("asset_id")
            if uid not in kept_uids and len(kept) < limit:
                kept.append((iid, record))
                kept_uids.add(uid)
        for row in ordered:
            if len(kept) >= limit:
                break
            if row not in kept:
                kept.append(row)
        keep_ids = {iid for iid, _ in kept}
        for iid, record in rows:
            if iid in keep_ids:
                continue
            old_uid = record.get("asset", {}).get("asset_id")
            unassign_render_asset(record, "per_scene_repetition_pruned", {
                "semantic_category": cls,
                "limit": limit,
                "old_asset_uid": old_uid,
            })
            removed.append({
                "instance_id": iid,
                "semantic_category": cls,
                "old_asset_uid": old_uid,
                "limit": limit,
            })
            if occurrence is not None and old_uid and not any(
                other.get("asset", {}).get("asset_id") == old_uid
                for _, other in fixed_items(doc)
            ):
                occurrence[old_uid] = max(0, occurrence.get(old_uid, 0) - occurrence_increment)
    for group_name, (members, limit) in SEMANTIC_GROUP_LIMITS.items():
        rows = [
            (iid, record) for iid, record in fixed_items(doc)
            if str(record.get("class")) in members
        ]
        if len(rows) <= limit:
            continue
        ordered = sorted(
            rows,
            key=lambda row: (
                (occurrence or {}).get(row[1].get("asset", {}).get("asset_id"), 0),
                row[1].get("provenance", {}).get("origin") == "generated",
                -int(row[1].get("n_frames") or 0),
                -int(row[1].get("n_points") or 0),
                str(row[0]),
            ),
        )
        keep_ids = {iid for iid, _ in ordered[:limit]}
        for iid, record in rows:
            if iid in keep_ids:
                continue
            old_uid = record.get("asset", {}).get("asset_id")
            unassign_render_asset(record, "per_scene_group_repetition_pruned", {
                "semantic_group": group_name,
                "semantic_category": record.get("class"),
                "limit": limit,
                "old_asset_uid": old_uid,
            })
            removed.append({
                "instance_id": iid,
                "semantic_group": group_name,
                "semantic_category": record.get("class"),
                "old_asset_uid": old_uid,
                "limit": limit,
            })
            if occurrence is not None and old_uid and not any(
                other.get("asset", {}).get("asset_id") == old_uid
                for _, other in fixed_items(doc)
            ):
                occurrence[old_uid] = max(0, occurrence.get(old_uid, 0) - occurrence_increment)
    return removed


def cap_allows(asset: dict[str, Any], classes: Counter, roles: Counter, fine: Counter) -> bool:
    cls = str(asset["semantic_category"])
    role = str(asset["placement_role"])
    category = str(asset.get("fine_category"))
    group_allowed = all(
        sum(classes[member] for member in members) < limit
        for members, limit in SEMANTIC_GROUP_LIMITS.values()
        if cls in members
    )
    return (
        classes[cls] < SEMANTIC_CAP.get(cls, 5)
        and roles[role] < ROLE_CAP.get(role, 8)
        and fine[category] < FINE_CAP.get(category, 1)
        and group_allowed
    )


def build_same_slot_candidate_index(
    assets: dict[str, Any],
) -> dict[tuple[str, str], list[tuple[str, dict[str, Any]]]]:
    index: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = {}
    for uid, asset in assets.items():
        if not asset_selection_usable(asset):
            continue
        key = (str(asset.get("semantic_category")), str(asset.get("placement_role")))
        index.setdefault(key, []).append((uid, asset))
    for rows in index.values():
        rows.sort(key=lambda row: row[0])
    return index


def rebalance_same_slot_frequency(
    doc: dict[str, Any],
    candidates_by_slot: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]],
    fit_cache: dict[
        tuple[str, str, tuple[int, int, int]],
        list[tuple[str, dict[str, Any], float, float]],
    ],
    occurrence: dict[str, int],
    occurrence_increment: int,
    seed: int,
    soft_cap: int = 50,
    max_swaps: int = 8,
) -> list[dict[str, Any]]:
    if occurrence_increment <= 0:
        return []
    items = fixed_items(doc)
    if not items:
        return []
    original_instances = copy.deepcopy(doc["instances"])
    rooms = room_polygons(doc.get("structure", []))
    uid_counts = Counter(
        record.get("asset", {}).get("asset_id") for _, record in items
    )
    fine_counts = Counter(str(record.get("fine_class")) for _, record in items)
    changes: list[dict[str, Any]] = []
    deltas = Counter()
    ordered = sorted(
        items,
        key=lambda row: (
            -occurrence.get(row[1].get("asset", {}).get("asset_id"), 0),
            stable_int(seed, doc.get("scene"), "same_slot_donor", row[0]),
        ),
    )
    for iid, record in ordered:
        if len(changes) >= max_swaps:
            break
        donor_uid = record.get("asset", {}).get("asset_id")
        donor_count = occurrence.get(donor_uid, 0)
        if not donor_uid or donor_count <= soft_cap:
            continue
        key = (str(record.get("class")), str(record.get("placement_role")))
        target_size = normalized_target(
            record.get("resolved_obb", record.get("obb", {})).get("size", [1, 1, 1])
        )
        quantized = tuple(
            int(round(math.log(max(value, 0.01)) / 0.10)) for value in target_size
        )
        cache_key = (*key, quantized)
        if cache_key not in fit_cache:
            fits = []
            for receiver_uid, asset in candidates_by_slot.get(key, []):
                score, scale, residual = uniform_shape_fit(
                    target_size, normalized_native(asset)
                )
                if score < 0.72 or max(abs(value) for value in residual) > 0.28:
                    continue
                if not 0.60 <= scale <= 1.60:
                    continue
                fits.append((receiver_uid, asset, score, scale))
            fits.sort(key=lambda row: (-row[2], row[0]))
            fit_cache[cache_key] = fits[:256]
        compatible = []
        for receiver_uid, asset, score, scale in fit_cache[cache_key]:
            if receiver_uid == donor_uid or uid_counts[receiver_uid] > 0:
                continue
            receiver_count = occurrence.get(receiver_uid, 0)
            minimum_gap = max(20, 2 * occurrence_increment)
            if donor_count - receiver_count < minimum_gap:
                continue
            receiver_fine = str(asset.get("fine_category"))
            donor_fine = str(record.get("fine_class"))
            if receiver_fine != donor_fine and fine_counts[receiver_fine] > 0:
                continue
            compatible.append((
                receiver_count,
                -score,
                stable_int(seed, doc.get("scene"), iid, receiver_uid),
                receiver_uid,
                asset,
                scale,
            ))
        if not compatible:
            continue
        _, negative_score, _, receiver_uid, asset, scale = min(compatible)
        donor_fine = str(record.get("fine_class"))
        receiver_fine = str(asset.get("fine_category"))
        resolved, pose = resolved_for_asset(
            record, asset, scale, record.get("placement_role"), rooms
        )
        record["asset"] = make_asset_record(asset, scale)
        record["fine_class"] = asset["fine_category"]
        record["placement_role"] = asset["placement_role"]
        record["resolved_obb"] = resolved
        record["resolved_aabb_min"], record["resolved_aabb_max"] = aabb_from_obb(resolved)
        record["render_pose"] = pose
        record.setdefault("provenance", {}).setdefault("repairs", []).append({
            "type": "global_frequency_same_slot_replacement",
            "old_asset_uid": donor_uid,
            "new_asset_uid": receiver_uid,
            "shape_score": round(-negative_score, 6),
            "policy": "same_semantic_role_strict_shape_fit",
        })
        uid_counts[donor_uid] -= 1
        uid_counts[receiver_uid] += 1
        fine_counts[donor_fine] -= 1
        fine_counts[receiver_fine] += 1
        occurrence[receiver_uid] = occurrence.get(receiver_uid, 0) + occurrence_increment
        deltas[receiver_uid] += occurrence_increment
        if uid_counts[donor_uid] == 0:
            occurrence[donor_uid] = max(
                0, occurrence.get(donor_uid, 0) - occurrence_increment
            )
            deltas[donor_uid] -= occurrence_increment
        changes.append({
            "instance_id": iid,
            "from_asset_uid": donor_uid,
            "target_asset_uid": receiver_uid,
            "shape_score": round(-negative_score, 6),
        })
    if changes and collision_pairs(doc):
        doc["instances"] = original_instances
        for uid, delta in deltas.items():
            occurrence[uid] = max(0, occurrence.get(uid, 0) - delta)
        return []
    return changes


def adaptive_density_target(
    doc: dict[str, Any], rooms: list[list[list[float]]], minimum: int,
    assets_per_room: int, maximum: int,
) -> tuple[int, dict[str, float]]:
    floor_area = sum(polygon_area(polygon) for polygon in rooms)
    floor_footprint = 0.0
    excluded_roles = {
        "wall_mounted", "ceiling_mounted", "floor_covering",
        "supported_small", "soft_surface",
    }
    for _, record in fixed_items(doc):
        if record.get("placement_role") in excluded_roles:
            continue
        obb = record.get("resolved_obb", record.get("obb", {}))
        size = obb.get("size", [0, 0, 0])
        floor_footprint += max(float(size[0]), 0.0) * max(float(size[1]), 0.0)
    occupancy = floor_footprint / floor_area if floor_area > 1e-6 else 0.0
    nominal = min(maximum, max(minimum, len(rooms) * assets_per_room))
    occupancy_factor = max(0.75, min(1.0, 1.0 - max(0.0, occupancy - 0.18) * 1.4))
    target = max(minimum, min(maximum, int(round(nominal * occupancy_factor))))
    return target, {
        "floor_area_m2": round(floor_area, 6),
        "large_furniture_footprint_m2": round(floor_footprint, 6),
        "large_furniture_occupancy": round(occupancy, 6),
        "nominal_target": nominal,
        "occupancy_factor": round(occupancy_factor, 6),
    }


def densify(
    doc: dict[str, Any], assets: dict[str, Any], occurrence: dict[str, int],
    target: int, seed: int, occurrence_increment: int = 1,
    global_uid_cap: int | None = None,
    placement_trials: int = 1,
) -> dict:
    before = len(fixed_items(doc))
    used = {record["asset"]["asset_id"] for _, record in fixed_items(doc)}
    polygons = room_polygons(doc.get("structure", []))
    known_contexts = set().union(*room_contexts(doc, polygons)) if polygons else set()

    def context_allows(asset: dict[str, Any]) -> bool:
        fine = str(asset.get("fine_category"))
        if fine in FINE_ROOM_CONTEXTS:
            allowed = FINE_ROOM_CONTEXTS[fine]
        elif fine in {"wheelie_bin", "pedal_bin", "lidded_bin"}:
            allowed = {"kitchen", "bathroom", "utility"}
        else:
            allowed = set(asset.get("allowed_room_contexts", ["any"]))
        return "any" in allowed or not known_contexts or bool(allowed & known_contexts)

    def shape_allows(asset: dict[str, Any]) -> bool:
        size = [float(value) for value in asset.get("native_size", [1, 1, 1])]
        role = str(asset.get("placement_role"))
        if asset.get("fine_category") == "plant":
            horizontal = sorted(size[:2])
            if horizontal[0] / max(horizontal[1], 1e-6) < 0.12:
                return False
            if max(size[:2]) > 1.10 or size[2] > 1.80:
                return False
        if asset.get("fine_category") in {"bench", "storage_bench"}:
            return False
        if role in {"floor_freestanding", "floor_against_wall"}:
            if max(size[:2]) > 1.80 or size[2] > 2.20:
                return False
            if (
                asset.get("semantic_category") in ANCHOR_CLASSES | FLOOR_PARENT_CLASSES
                and (max(size[:2]) < 0.32 or size[2] < 0.32)
            ):
                return False
        if role == "soft_surface" and max(size[:2]) > 1.40:
            return False
        return True

    candidates = []
    for uid, source_asset in assets.items():
        asset = source_asset
        if source_asset.get("fine_category") == "suitcase":
            asset = dict(source_asset)
            asset["placement_role"] = "floor_against_wall"
        if (
            asset_selection_usable(asset)
            and asset.get("placement_role") in ALLOWED_DENSITY_ROLES
            and context_allows(asset)
            and shape_allows(asset)
            and uid not in used
        ):
            candidates.append((uid, asset))
    candidates.sort(key=lambda row: (
        occurrence.get(row[0], 0),
        stable_int(seed, doc.get("scene"), "density", row[0]),
    ))
    added = []
    attempts = 0

    def try_place(uid: str, asset: dict[str, Any], phase: str):
        nonlocal attempts
        for trial in range(max(1, placement_trials)):
            attempts += 1
            salt = None if trial == 0 else f"augment:{uid}:{phase}:trial:{trial}"
            iid, method = place_asset(
                doc, uid, asset, seed, placement_salt=salt,
            )
            if iid is not None:
                return iid, method
        return None, f"no_valid_{asset.get('placement_role')}_anchor"

    def usable_support_parent_count() -> int:
        count = 0
        for _, record in fixed_items(doc):
            if record.get("class") not in FLOOR_PARENT_CLASSES:
                continue
            if record.get("placement_role") in {"wall_mounted", "ceiling_mounted"}:
                continue
            obb = record.get("resolved_obb", record.get("obb", {}))
            if not obb:
                continue
            top = float(obb["center"][2]) + float(obb["size"][2]) / 2
            if 0.25 <= top <= 1.35:
                count += 1
        return count

    if target - before >= 12 and usable_support_parent_count() < 2:
        anchor_candidates = [
            (uid, asset) for uid, asset in candidates
            if asset.get("semantic_category") in FLOOR_PARENT_CLASSES
            and asset.get("placement_role") in {"floor_freestanding", "floor_against_wall"}
            and 0.30 <= float(asset.get("native_size", [1, 1, 1])[2]) <= 1.00
            and max(float(value) for value in asset.get("native_size", [1, 1, 1])[:2]) <= 1.40
        ]
        anchor_candidates.sort(key=lambda row: (
            occurrence.get(row[0], 0),
            max(float(value) for value in row[1].get("native_size", [1, 1, 1])[:2]),
            stable_int(seed, doc.get("scene"), "support_anchor", row[0]),
        ))
        classes, roles, fine = class_and_role_counts(doc)
        for uid, asset in anchor_candidates[:96]:
            if (
                uid in used
                or (
                    global_uid_cap is not None
                    and occurrence.get(uid, 0) >= global_uid_cap
                )
                or not cap_allows(asset, classes, roles, fine)
            ):
                continue
            iid, method = try_place(uid, asset, "support_anchor")
            if iid is None:
                continue
            doc["instances"][iid]["provenance"]["generator"] = "ase_repair_and_densify_layout_v4"
            doc["instances"][iid]["provenance"]["density_target"] = target
            doc["instances"][iid]["provenance"]["dependency_role"] = "support_anchor"
            added.append({"instance_id": iid, "asset_uid": uid, "method": method})
            used.add(uid)
            occurrence[uid] = occurrence.get(uid, 0) + occurrence_increment
            break

    while len(fixed_items(doc)) < target:
        classes, roles, fine = class_and_role_counts(doc)
        placed = False
        for uid, asset in candidates:
            if (
                uid in used
                or (
                    global_uid_cap is not None
                    and occurrence.get(uid, 0) >= global_uid_cap
                )
                or not cap_allows(asset, classes, roles, fine)
            ):
                continue
            iid, method = try_place(uid, asset, "density")
            if iid is None:
                continue
            doc["instances"][iid]["provenance"]["generator"] = "ase_repair_and_densify_layout_v4"
            doc["instances"][iid]["provenance"]["density_target"] = target
            added.append({"instance_id": iid, "asset_uid": uid, "method": method})
            used.add(uid)
            occurrence[uid] = occurrence.get(uid, 0) + occurrence_increment
            placed = True
            break
        if not placed:
            break
    return {"before": before, "target": target, "after": len(fixed_items(doc)), "added": added, "attempts": attempts}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", required=True, help="comma-separated scene ids")
    parser.add_argument("--layout-root", type=Path, default=ROOT / "layouts")
    parser.add_argument("--input-name", default="layout_3d_v4_balanced.json")
    parser.add_argument("--output-name", default="layout_3d_v4_dense.json")
    parser.add_argument("--catalog", type=Path, default=ROOT / "asset_catalog_balanced_v4.json")
    parser.add_argument("--occurrences", type=Path, default=ROOT / "balance_v4" / "asset_occurrence_counts.jsonl")
    parser.add_argument("--report-root", type=Path, default=ROOT / "balance_v4_dense_preview")
    parser.add_argument("--visual-overrides", type=Path,
                        default=ROOT / "asset_scene_visual_overrides_v1.json")
    parser.add_argument("--min-assets", type=int, default=28)
    parser.add_argument("--assets-per-room", type=int, default=32)
    parser.add_argument("--max-assets", type=int, default=48)
    parser.add_argument("--seed", type=int, default=20260831)
    args = parser.parse_args()

    catalog_payload = json.loads(args.catalog.read_text())
    assets = catalog_payload["assets"]
    occurrence = {}
    if args.occurrences.exists():
        for line in args.occurrences.read_text().splitlines():
            row = json.loads(line)
            occurrence[row["asset_uid"]] = int(row["raw_occurrences"])
    visual_overrides = ({"scenes": {}} if not args.visual_overrides.exists()
                        else json.loads(args.visual_overrides.read_text()))

    reports = []
    for scene in [value.strip() for value in args.scenes.split(",") if value.strip()]:
        source = args.layout_root / scene / args.input_name
        doc = json.loads(source.read_text())
        rooms = room_polygons(doc.get("structure", []))
        visual_repairs = apply_scene_visual_overrides(doc, assets, visual_overrides)
        repetition_repairs = prune_excess_repetition(doc)
        orientation_repairs = reorient_against_wall(doc, assets)
        wall_position_report = repair_wall_backed_positions(doc, assets, args.seed)
        collision_report = repair_collisions(doc, assets, args.seed)
        orphaned_support_report = repair_orphaned_supports(doc, assets, args.seed)
        target, target_metrics = adaptive_density_target(
            doc, rooms, args.min_assets, args.assets_per_room, args.max_assets,
        )
        density_report = densify(doc, assets, occurrence, target, args.seed)
        final_collisions = collision_pairs(doc)
        doc["layout_policy"] = "global_instance_balance_v4+density_and_collision_repair_v1"
        doc["density_config"] = {
            "minimum_assets_per_scene": args.min_assets,
            "assets_per_room": args.assets_per_room,
            "maximum_assets_per_scene": args.max_assets,
            "target_for_scene": target,
            "adaptive_target_metrics": target_metrics,
            "collision_margin_m": 0.01,
            "source_layout": str(source.resolve()),
        }
        destination = args.layout_root / scene / args.output_name
        atomic_json(destination, doc, compact=True)
        report = {
            "scene": scene,
            "rooms": len(rooms),
            "visual_asset_repairs": visual_repairs,
            "repetition_repairs": repetition_repairs,
            "orientation_repairs": orientation_repairs,
            "wall_position_repair": wall_position_report,
            "collision_repair": collision_report,
            "orphaned_support_repair": orphaned_support_report,
            "density": density_report,
            "adaptive_target_metrics": target_metrics,
            "final_collisions": final_collisions,
            "output": str(destination.resolve()),
        }
        reports.append(report)
        print(json.dumps(report, ensure_ascii=False), flush=True)

    args.report_root.mkdir(parents=True, exist_ok=True)
    summary = {
        "schema": "ase-v4-density-repair-preview-v1",
        "scenes": len(reports),
        "total_assets_before": sum(row["density"]["before"] for row in reports),
        "total_assets_after": sum(row["density"]["after"] for row in reports),
        "orientation_repairs": sum(row["orientation_repairs"] for row in reports),
        "wall_position_repairs": sum(
            row["wall_position_repair"]["relocated"] + len(row["wall_position_repair"]["unassigned"])
            for row in reports
        ),
        "collision_pairs_before": sum(len(row["collision_repair"]["initial_pairs"]) for row in reports),
        "collision_pairs_after": sum(len(row["final_collisions"]) for row in reports),
        "rooms": reports,
    }
    atomic_json(args.report_root / "repair_report.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
