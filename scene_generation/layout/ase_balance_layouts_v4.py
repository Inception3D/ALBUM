from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import tempfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from ase_asset_taxonomy import uniform_shape_fit


ROOT = Path(__file__).resolve().parent
DEFAULT_LAYOUT_ROOT = ROOT / "layouts"
DEFAULT_CATALOG = ROOT / "asset_catalog_balanced_v4.json"
STRUCTURAL = {"wall", "floor", "ceiling", "background", "empty_space"}
OPENINGS = {"door", "window"}
WALL_SEMANTICS = {
    "picture_frame_or_painting", "mirror", "air_conditioner", "utilities", "mount",
}
SUPPORTED_SEMANTICS = {
    "vase", "clock", "electronic_device", "small_object", "personal_item", "tool",
    "kitchenware", "faucet",
}
FLOOR_PARENT_CLASSES = {
    "table", "cabinet", "dresser", "shelf", "storage_furniture",
}
SOFT_PARENT_CLASSES = {"bed", "sofa", "mattress", "bench", "ottoman"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_int(*parts: Any) -> int:
    raw = "|".join(map(str, parts)).encode()
    return int(hashlib.sha256(raw).hexdigest()[:16], 16)


def wrap_pi(value: float) -> float:
    return (float(value) + math.pi) % (2 * math.pi) - math.pi


def wrap_box_yaw(value: float) -> float:
    return (float(value) + math.pi / 2) % math.pi - math.pi / 2


def rotate(point: list[float], yaw: float) -> list[float]:
    c, s = math.cos(yaw), math.sin(yaw)
    return [c * point[0] - s * point[1], s * point[0] + c * point[1]]


def atomic_json(path: Path, payload: Any, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            if compact:
                json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
            else:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def atomic_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def point_segment(point: list[float], a: list[float], b: list[float]) -> tuple[list[float], float]:
    ab = [b[0] - a[0], b[1] - a[1]]
    denominator = ab[0] ** 2 + ab[1] ** 2
    t = max(0.0, min(1.0, ((point[0] - a[0]) * ab[0] + (point[1] - a[1]) * ab[1]) / max(denominator, 1e-12)))
    closest = [a[0] + t * ab[0], a[1] + t * ab[1]]
    return closest, math.hypot(point[0] - closest[0], point[1] - closest[1])


def point_in_polygon(point: list[float], polygon: list[list[float]], epsilon: float = 0.0) -> bool:
    if len(polygon) < 3:
        return False
    if epsilon and any(
        point_segment(point, polygon[index], polygon[(index + 1) % len(polygon)])[1] <= epsilon
        for index in range(len(polygon))
    ):
        return True
    x, y = point
    inside = False
    for index in range(len(polygon)):
        x1, y1 = polygon[index]
        x2, y2 = polygon[(index + 1) % len(polygon)]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            inside = not inside
    return inside


def polygon_center(polygon: list[list[float]]) -> list[float]:
    return [
        sum(point[0] for point in polygon) / max(len(polygon), 1),
        sum(point[1] for point in polygon) / max(len(polygon), 1),
    ]


def polygon_area(polygon: list[list[float]]) -> float:
    return abs(sum(
        polygon[index][0] * polygon[(index + 1) % len(polygon)][1]
        - polygon[(index + 1) % len(polygon)][0] * polygon[index][1]
        for index in range(len(polygon))
    )) * 0.5


def wall_segments(structure: list[dict[str, Any]]) -> list[tuple[list[float], list[float], Any]]:
    rows = []
    for wall in structure:
        if wall.get("type") != "wall":
            continue
        length = float(wall["extent"][0])
        yaw = float(wall["yaw"])
        direction = [math.cos(yaw) * length / 2, math.sin(yaw) * length / 2]
        center = wall["center"]
        rows.append((
            [center[0] - direction[0], center[1] - direction[1]],
            [center[0] + direction[0], center[1] + direction[1]],
            wall.get("id"),
        ))
    return rows


def room_polygons(structure: list[dict[str, Any]]) -> list[list[list[float]]]:
    segments = wall_segments(structure)
    key = lambda point: (round(float(point[0]), 3), round(float(point[1]), 3))
    raw = [(key(a), key(b)) for a, b, _ in segments if key(a) != key(b)]

    def on_segment(
        point: tuple[float, float],
        start: tuple[float, float],
        end: tuple[float, float],
    ) -> bool:
        cross = (
            (point[0] - start[0]) * (end[1] - start[1])
            - (point[1] - start[1]) * (end[0] - start[0])
        )
        return (
            abs(cross) <= 1e-5
            and min(start[0], end[0]) - 1e-5 <= point[0] <= max(start[0], end[0]) + 1e-5
            and min(start[1], end[1]) - 1e-5 <= point[1] <= max(start[1], end[1]) + 1e-5
        )

    breakpoints = [set(edge) for edge in raw]
    for left, (a, b) in enumerate(raw):
        for right in range(left + 1, len(raw)):
            c, d = raw[right]
            denominator = (
                (a[0] - b[0]) * (c[1] - d[1])
                - (a[1] - b[1]) * (c[0] - d[0])
            )
            if abs(denominator) <= 1e-9:
                for point in (a, b, c, d):
                    if on_segment(point, a, b) and on_segment(point, c, d):
                        breakpoints[left].add(point)
                        breakpoints[right].add(point)
                continue
            determinant_ab = a[0] * b[1] - a[1] * b[0]
            determinant_cd = c[0] * d[1] - c[1] * d[0]
            intersection = key((
                (
                    determinant_ab * (c[0] - d[0])
                    - (a[0] - b[0]) * determinant_cd
                ) / denominator,
                (
                    determinant_ab * (c[1] - d[1])
                    - (a[1] - b[1]) * determinant_cd
                ) / denominator,
            ))
            if on_segment(intersection, a, b) and on_segment(intersection, c, d):
                breakpoints[left].add(intersection)
                breakpoints[right].add(intersection)

    adjacency_sets: dict[
        tuple[float, float], set[tuple[float, float]]
    ] = defaultdict(set)
    for (start, end), points in zip(raw, breakpoints):
        ordered = sorted(
            points,
            key=lambda point: (point[0] - start[0]) ** 2 + (point[1] - start[1]) ** 2,
        )
        for a, b in zip(ordered, ordered[1:]):
            if a == b:
                continue
            adjacency_sets[a].add(b)
            adjacency_sets[b].add(a)
    adjacency = {
        vertex: sorted(
            neighbours,
            key=lambda point: math.atan2(point[1] - vertex[1], point[0] - vertex[0]),
        )
        for vertex, neighbours in adjacency_sets.items()
    }

    polygons = []
    visited: set[tuple[tuple[float, float], tuple[float, float]]] = set()
    maximum_steps = max(8, sum(len(values) for values in adjacency.values()) + 2)
    for start in sorted(adjacency):
        for first in adjacency[start]:
            starting_edge = (start, first)
            if starting_edge in visited:
                continue
            polygon: list[tuple[float, float]] = []
            previous, current = starting_edge
            closed = False
            for _ in range(maximum_steps):
                visited.add((previous, current))
                polygon.append(previous)
                neighbours = adjacency.get(current, [])
                if previous not in neighbours:
                    break
                reverse_index = neighbours.index(previous)
                following = neighbours[(reverse_index - 1) % len(neighbours)]
                previous, current = current, following
                if (previous, current) == starting_edge:
                    closed = True
                    break
            if not closed or len(polygon) < 3:
                continue
            signed_area = sum(
                polygon[index][0] * polygon[(index + 1) % len(polygon)][1]
                - polygon[(index + 1) % len(polygon)][0] * polygon[index][1]
                for index in range(len(polygon))
            ) * 0.5
            if signed_area > 0.5:
                polygons.append([[float(x), float(y)] for x, y in polygon])

    unique: dict[tuple[tuple[float, float], ...], list[list[float]]] = {}
    for polygon in polygons:
        normalized = tuple(sorted((round(p[0], 3), round(p[1], 3)) for p in polygon))
        unique[normalized] = polygon
    if unique:
        return sorted(unique.values(), key=polygon_area, reverse=True)
    if not segments:
        return []
    points = [point for segment in segments for point in segment[:2]]
    x0, x1 = min(p[0] for p in points), max(p[0] for p in points)
    y0, y1 = min(p[1] for p in points), max(p[1] for p in points)
    return [[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]


def obb_corners(obb: dict[str, Any]) -> list[list[float]]:
    length, width = map(float, obb["size"][:2])
    center, yaw = obb["center"], float(obb["yaw"])
    return [
        [center[0] + offset[0], center[1] + offset[1]]
        for offset in (
            rotate([length / 2, width / 2], yaw),
            rotate([-length / 2, width / 2], yaw),
            rotate([-length / 2, -width / 2], yaw),
            rotate([length / 2, -width / 2], yaw),
        )
    ]


def aabb_from_obb(obb: dict[str, Any]) -> tuple[list[float], list[float]]:
    corners = obb_corners(obb)
    bottom = float(obb["center"][2]) - float(obb["size"][2]) / 2
    top = float(obb["center"][2]) + float(obb["size"][2]) / 2
    return (
        [min(p[0] for p in corners), min(p[1] for p in corners), bottom],
        [max(p[0] for p in corners), max(p[1] for p in corners), top],
    )


def boxes_overlap(a: dict[str, Any], b: dict[str, Any], margin: float = 0.025) -> bool:
    amin, amax = aabb_from_obb(a)
    bmin, bmax = aabb_from_obb(b)
    return all(min(amax[i], bmax[i]) - max(amin[i], bmin[i]) > margin for i in range(3))


def box_in_polygon(obb: dict[str, Any], polygon: list[list[float]], epsilon: float = 0.03) -> bool:
    return all(point_in_polygon(point, polygon, epsilon) for point in obb_corners(obb))


def ceiling_height(doc: dict[str, Any]) -> float:
    return max((
        float(row["center"][2]) + float(row["extent"][2]) / 2
        for row in doc.get("structure", []) if row.get("type") == "wall"
    ), default=2.6)


def role_family(role: str) -> str:
    if role.startswith("opening_"):
        return role
    if role in {"floor_against_wall", "floor_freestanding"}:
        return "floor_object"
    if role in {"supported_small", "desk_edge_attached", "attached_plumbing"}:
        return "supported"
    return role


def infer_slot_role(
    record: dict[str, Any],
    doc: dict[str, Any],
    rooms: list[list[list[float]]] | None = None,
) -> str:
    cls = str(record.get("class"))
    obb = record["obb"]
    bottom = float(obb["center"][2]) - float(obb["size"][2]) / 2
    top = float(obb["center"][2]) + float(obb["size"][2]) / 2
    height = float(obb["size"][2])
    ceiling = ceiling_height(doc)
    if cls in OPENINGS:
        return f"opening_{cls}"
    if cls in {"rug", "floor_mat"}:
        return "floor_covering"
    if cls == "pillow":
        return "soft_surface"
    if cls in WALL_SEMANTICS:
        return "wall_mounted"
    if cls == "mirror":
        return "floor_against_wall" if bottom < 0.15 and height > 1.15 else "wall_mounted"
    if cls == "lamp":
        if top >= ceiling - 0.18:
            return "ceiling_mounted"
        if bottom > 0.85 and height > 0.35:
            return "wall_mounted"
        if bottom > 0.25 and height < 1.05:
            return "supported_small"
        return "floor_against_wall"
    if cls == "clock":
        return "wall_mounted" if bottom > 0.75 else "supported_small"
    if cls in SUPPORTED_SEMANTICS and bottom > 0.18:
        return "supported_small"
    rooms = room_polygons(doc.get("structure", [])) if rooms is None else rooms
    center = obb["center"][:2]
    nearest = min((point_segment(center, poly[i], poly[(i + 1) % len(poly)])[1]
                   for poly in rooms for i in range(len(poly))), default=math.inf)
    return "floor_against_wall" if nearest <= min(0.9, max(obb["size"][:2]) / 2 + 0.3) else "floor_freestanding"


def compatible_role(slot_role: str, asset_role: str) -> bool:
    if slot_role == asset_role:
        return True
    if asset_role == "floor_against_wall" and slot_role == "floor_freestanding":
        return False
    return role_family(slot_role) == role_family(asset_role)


def normalized_target(size: list[float]) -> list[float]:
    return [max(float(size[0]), float(size[1])), min(float(size[0]), float(size[1])), float(size[2])]


def normalized_native(asset: dict[str, Any]) -> list[float]:
    size = asset["native_size"]
    return [max(float(size[0]), float(size[1])), min(float(size[0]), float(size[1])), float(size[2])]


def room_inward_yaw(center: list[float], rooms: list[list[list[float]]]) -> float | None:
    candidates = []
    for polygon in rooms:
        preferred = 0 if point_in_polygon(center[:2], polygon, 0.08) else 1
        room_center = polygon_center(polygon)
        for index in range(len(polygon)):
            closest, distance = point_segment(
                center[:2], polygon[index], polygon[(index + 1) % len(polygon)]
            )
            inward = [room_center[0] - closest[0], room_center[1] - closest[1]]
            length = math.hypot(inward[0], inward[1])
            if length > 1e-6:
                candidates.append((preferred, distance, math.atan2(inward[1], inward[0])))
    return min(candidates)[2] if candidates else None


@lru_cache(maxsize=1)
def visual_reject_asset_uids() -> frozenset[str]:
    override_path = Path(__file__).with_name("asset_visual_quality_overrides_v1.json")
    if not override_path.exists():
        return frozenset()
    return frozenset(json.loads(override_path.read_text()).get("reject", {}))


def asset_selection_usable(row: dict[str, Any]) -> bool:
    if row.get("status") != "accepted":
        return False
    if row.get("indoor_selection_eligible") is False:
        return False
    if row.get("asset_uid") in visual_reject_asset_uids():
        return False
    quality = row.get("quality", {})
    if not quality.get("metric_plausible", True):
        return False
    if int(quality.get("external_missing_images", 0) or 0) > 0:
        return False
    warnings = set(quality.get("warnings", []))
    evidence = quality.get("review_evidence") or {}
    reject_score = float((evidence.get("scores") or {}).get("__reject__", 0.0))
    visual_decision = str(evidence.get("visual_decision", ""))
    human_accept = bool(evidence.get("human_visual_review")) and visual_decision.startswith("accept:")
    if reject_score >= 0.90 and not human_accept:
        return False
    if "quota_fallback_not_confirmed_quality" in warnings and not evidence:
        return False
    size = [float(value) for value in row.get("native_size", [0, 0, 0])]
    if len(size) != 3 or min(size) <= 0:
        return False
    fine = str(row.get("fine_category"))
    if fine in {"picture_frame", "painting", "wall_art"} and max(size[:2]) > 3.0:
        return False
    if fine in {"display", "monitor", "computer_monitor", "television"}:
        if max(size[:2]) > 1.6 or size[2] > 1.4:
            return False
    return True


class AssetSelector:
    def __init__(self, catalog: dict[str, Any], floor: int, soft_cap: int, seed: int):
        self.assets = {
            uid: row for uid, row in catalog["assets"].items()
            if asset_selection_usable(row)
        }
        self.by_semantic: dict[str, list[str]] = defaultdict(list)
        for uid, row in self.assets.items():
            self.by_semantic[row["semantic_category"]].append(uid)
        for values in self.by_semantic.values():
            values.sort()
        self.floor = floor
        self.soft_cap = soft_cap
        self.seed = seed
        self.counts_train = Counter()
        self.counts_val = Counter()
        self.support_examples: dict[str, list[str]] = defaultdict(list)
        self.cache: dict[tuple[str, str, tuple[int, int, int]], list[tuple[str, float, float]]] = {}

    def candidates(self, semantic: str, role: str, target: list[float]) -> list[tuple[str, float, float]]:
        quantized = tuple(int(round(math.log(max(value, 0.01)) / 0.10)) for value in normalized_target(target))
        key = (semantic, role_family(role), quantized)
        if key in self.cache:
            return self.cache[key]
        rows = []
        for uid in self.by_semantic.get(semantic, []):
            asset = self.assets[uid]
            if not compatible_role(role, asset["placement_role"]):
                continue
            score, scale, residual = uniform_shape_fit(normalized_target(target), normalized_native(asset))
            maximum = max(abs(value) for value in residual)
            strict = score >= 0.60 and maximum <= 0.65 and 0.55 <= scale <= 1.80
            relaxed = score >= 0.45 and maximum <= 0.85 and 0.40 <= scale <= 2.25
            if strict or relaxed:
                rows.append((uid, score + (0.02 if strict else 0.0), scale))
        rows.sort(key=lambda row: (-row[1], row[0]))
        self.cache[key] = rows[:256]
        return self.cache[key]

    def choose(
        self,
        semantic: str,
        role: str,
        target: list[float],
        scene: str,
        scene_used: set[str],
        split: str,
        salt: str,
    ) -> tuple[dict[str, Any] | None, float | None, float | None]:
        rows = self.candidates(semantic, role, target)
        if not rows:
            return None, None, None
        counts = self.counts_train if split == "train" else self.counts_val
        unused = [row for row in rows if row[0] not in scene_used]
        pool = unused or rows
        best = min(
            pool,
            key=lambda row: (
                counts[row[0]],
                -row[1],
                stable_int(self.seed, scene, salt, row[0]),
            ),
        )
        exact_score, exact_scale, _ = uniform_shape_fit(
            normalized_target(target), normalized_native(self.assets[best[0]])
        )
        return self.assets[best[0]], exact_scale, exact_score

    def observe(self, uid: str, scene: str, split: str, scene_used: set[str]) -> None:
        if uid in scene_used:
            return
        scene_used.add(uid)
        if split == "train":
            self.counts_train[uid] += 1
            if len(self.support_examples[uid]) < self.floor:
                self.support_examples[uid].append(scene)
        else:
            self.counts_val[uid] += 1


def physical_asset_scale(asset: dict[str, Any], scale: float, *, fit_only: bool = False) -> float | None:
    scale = float(scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("asset scale must be finite and positive")
    policy = asset.get("physical_size_policy")
    if not policy:
        return scale
    low, high = float(policy["scale_min"]), float(policy["scale_max"])
    context_policy = asset.get("semantic_context_policy_v20")
    if isinstance(context_policy, dict):
        limits = context_policy.get("unknown_or_general_indoor_height_m")
        if limits:
            height = float(asset["native_size"][2])
            low = max(low, float(limits[0]) / height)
            high = min(high, float(limits[1]) / height)
    if not 0 < low <= high:
        raise ValueError("invalid physical size policy")
    if fit_only and scale < low - 1e-7:
        return None
    return min(high, max(low, scale))


def make_asset_record(asset: dict[str, Any], scale: float) -> dict[str, Any]:
    scale = physical_asset_scale(asset, scale)
    return {
        "asset_id": asset["asset_uid"],
        "path": asset["canonical_path"],
        "asset_source": asset["asset_source"],
        "asset_kind": asset.get("asset_kind", "static"),
        "source_category": asset["fine_category"],
        "semantic_category": asset["semantic_category"],
        "placement_role": asset["placement_role"],
        "native_size": asset["native_size"],
        "front_yaw": asset.get("front_yaw"),
        "uniform_scale": round(float(scale), 7),
    }


def resolved_for_asset(
    record: dict[str, Any], asset: dict[str, Any], scale: float,
    role: str | None = None, rooms: list[list[list[float]]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    scale = physical_asset_scale(asset, scale)
    original = record["obb"]
    native = [float(value) * scale for value in asset["native_size"]]
    local_long = 0.0 if native[0] >= native[1] else math.pi / 2
    target_front = original.get("front_yaw") if original.get("front_score", 0.0) >= 0.45 else None
    front_source = "recovered"
    if target_front is None and role in {"floor_against_wall", "wall_mounted"}:
        target_front = room_inward_yaw(original["center"], rooms or [])
        front_source = "room_inward_wall"
    if target_front is not None and asset.get("front_yaw") is not None:
        render_yaw = wrap_pi(float(target_front) - float(asset["front_yaw"]))
    else:
        render_yaw = wrap_pi(float(original["yaw"]) - local_long)
    box_yaw = wrap_box_yaw(render_yaw + local_long)
    bottom = float(record.get("aabb_min", [0, 0, original["center"][2] - original["size"][2] / 2])[2])
    resolved = copy.deepcopy(original)
    resolved["center"] = [float(original["center"][0]), float(original["center"][1]), bottom + native[2] / 2]
    resolved["size"] = [max(native[0], native[1]), min(native[0], native[1]), native[2]]
    resolved["yaw"] = box_yaw
    resolved["corners_xy"] = obb_corners(resolved)
    if target_front is not None:
        resolved["front_yaw"] = wrap_pi(float(target_front))
        resolved["front"] = [math.cos(float(target_front)), math.sin(float(target_front))]
        resolved["front_cue"] = front_source
        resolved["front_score"] = 1.0 if front_source == "room_inward_wall" else original.get("front_score", 0.0)
    pose = {
        "bottom_center": [resolved["center"][0], resolved["center"][1], bottom],
        "yaw": render_yaw,
        "scale_xyz": [round(float(scale), 7)] * 3,
    }
    return resolved, pose


def assign_recovered_scene(
    doc: dict[str, Any], selector: AssetSelector, split: str, stats: Counter
) -> tuple[dict[str, Any], set[str], set[str]]:
    scene = str(doc.get("scene"))
    output = copy.deepcopy(doc)
    output["version"] = 4
    output["layout_policy"] = "global_instance_balance_v4"
    output["split"] = split
    scene_used: set[str] = set()
    rooms = room_polygons(doc.get("structure", []))
    roles: set[str] = {"floor_freestanding", "floor_against_wall", "wall_mounted", "ceiling_mounted"}
    if any(row.get("type") == "door" for row in doc.get("structure", [])):
        roles.add("opening_door")
    if any(row.get("type") == "window" for row in doc.get("structure", [])):
        roles.add("opening_window")
    groups: dict[tuple[Any, ...], list[tuple[str, dict[str, Any], str]]] = defaultdict(list)
    for iid, record in output["instances"].items():
        cls = str(record.get("class"))
        record["provenance"] = {"origin": "recovered", "source_instance_id": str(iid)}
        record["resolved_obb"] = copy.deepcopy(record["obb"])
        record["resolved_aabb_min"], record["resolved_aabb_max"] = aabb_from_obb(record["resolved_obb"])
        record["relations"] = list(record.get("relations", []))
        if cls in STRUCTURAL or cls in OPENINGS:
            continue
        role = infer_slot_role(record, doc, rooms)
        roles.add(role)
        size = normalized_target(record["obb"]["size"])
        key = (cls, role_family(role), *(int(round(value / 0.05)) for value in size))
        groups[key].append((str(iid), record, role))

    render_id = 1
    for key in sorted(groups, key=str):
        group = groups[key]
        iid0, first, role = group[0]
        cls = str(first["class"])
        if float(first["obb"].get("fill_2d", 1.0)) < 0.35:
            stats["skipped_low_fill"] += len(group)
            continue
        asset, scale, shape_score = selector.choose(
            cls, role, first["obb"]["size"], scene, scene_used, split, f"recovered:{iid0}"
        )
        if asset is None or scale is None:
            stats[f"unassigned_semantic:{cls}"] += len(group)
            continue
        selector.observe(asset["asset_uid"], scene, split, scene_used)
        for iid, record, _ in group:
            resolved, pose = resolved_for_asset(record, asset, scale, role, rooms)
            record["resolved_obb"] = resolved
            record["resolved_aabb_min"], record["resolved_aabb_max"] = aabb_from_obb(resolved)
            record["asset"] = make_asset_record(asset, scale)
            record["render_pose"] = pose
            record["fine_class"] = asset["fine_category"]
            record["placement_role"] = asset["placement_role"]
            record["shape_score"] = round(float(shape_score), 6)
            record["render_instance_id"] = render_id
            render_id += 1
            stats["recovered_assigned"] += 1
    return output, scene_used, roles


def scene_split(scene: str, seed: int, val_fraction: float) -> str:
    value = stable_int(seed, "split", scene) / float(0xFFFFFFFFFFFFFFFF)
    return "val" if value < val_fraction else "train"


def room_contexts(doc: dict[str, Any], polygons: list[list[list[float]]]) -> list[set[str]]:
    contexts = [set() for _ in polygons]
    for record in doc.get("instances", {}).values():
        if record.get("class") in STRUCTURAL:
            continue
        point = record.get("resolved_obb", record.get("obb", {})).get("center", [math.inf, math.inf])[:2]
        index = next((i for i, polygon in enumerate(polygons) if point_in_polygon(point, polygon, 0.03)), None)
        if index is None:
            continue
        cls = record.get("class")
        if cls in {"bed", "mattress", "pillow"}:
            contexts[index].add("bedroom")
        if cls in {"sofa", "rug", "picture_frame_or_painting"}:
            contexts[index].add("living_room")
        if cls in {"table", "chair", "electronic_device"}:
            contexts[index].add("office")
        if cls in {"cabinet", "container", "kitchenware"}:
            contexts[index].add("kitchen")
    return contexts


def select_room(
    asset: dict[str, Any], polygons: list[list[list[float]]], contexts: list[set[str]], rng: random.Random
) -> list[list[float]] | None:
    if not polygons:
        return None
    allowed = set(asset.get("allowed_room_contexts", ["any"]))
    compatible = [poly for poly, ctx in zip(polygons, contexts) if "any" in allowed or not ctx or ctx & allowed]
    if "any" not in allowed and any(contexts) and not compatible:
        return None
    pool = compatible or polygons
    pool = sorted(pool, key=polygon_area, reverse=True)
    return pool[rng.randrange(min(len(pool), 3))]


def render_yaw_facing(asset: dict[str, Any], desired_front: float | None, fallback: float) -> float:
    if desired_front is not None and asset.get("front_yaw") is not None:
        return wrap_pi(desired_front - float(asset["front_yaw"]))
    return wrap_pi(fallback)


def generated_record(
    uid: str,
    asset: dict[str, Any],
    scale: float,
    bottom_center: list[float],
    render_yaw: float,
    relations: list[dict[str, Any]],
    method: str,
    render_instance_id: int,
) -> dict[str, Any]:
    scale = physical_asset_scale(asset, scale)
    native = [float(value) * scale for value in asset["native_size"]]
    local_long = 0.0 if native[0] >= native[1] else math.pi / 2
    box_yaw = wrap_box_yaw(render_yaw + local_long)
    obb = {
        "center": [bottom_center[0], bottom_center[1], bottom_center[2] + native[2] / 2],
        "yaw": box_yaw,
        "size": [max(native[0], native[1]), min(native[0], native[1]), native[2]],
        "front_yaw": None if asset.get("front_yaw") is None else wrap_pi(render_yaw + float(asset["front_yaw"])),
        "front_cue": "semantic_rule",
        "front_score": 1.0 if asset.get("front_yaw") is not None else 0.0,
        "front_conflict": False,
        "symmetry": asset.get("symmetry", "none"),
        "fill_2d": 1.0,
        "fill_3d": 1.0,
        "outside_frac": 0.0,
        "wall_snapped": method in {"wall_mounted", "floor_against_wall"},
        "kept_frac": 1.0,
    }
    obb["corners_xy"] = obb_corners(obb)
    aabb_min, aabb_max = aabb_from_obb(obb)
    return {
        "class": asset["semantic_category"],
        "fine_class": asset["fine_category"],
        "n_points": 0,
        "n_frames": 0,
        "obb": copy.deepcopy(obb),
        "resolved_obb": obb,
        "aabb_min": aabb_min,
        "aabb_max": aabb_max,
        "resolved_aabb_min": aabb_min,
        "resolved_aabb_max": aabb_max,
        "asset": make_asset_record(asset, scale),
        "render_pose": {
            "bottom_center": [round(float(value), 6) for value in bottom_center],
            "yaw": round(float(render_yaw), 7),
            "scale_xyz": [round(float(scale), 7)] * 3,
        },
        "placement_role": asset["placement_role"],
        "relations": relations,
        "provenance": {
            "origin": "generated",
            "generator": "ase_balance_layouts_v4",
            "placement_method": method,
            "target_asset_uid": uid,
        },
        "render_instance_id": render_instance_id,
    }


def existing_occupancy(doc: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return [
        (str(iid), record.get("resolved_obb", record["obb"]))
        for iid, record in doc.get("instances", {}).items()
        if record.get("class") not in STRUCTURAL
        and record.get("asset", {}).get("asset_id")
    ]


def collision_free(obb: dict[str, Any], occupancy: list[tuple[str, dict[str, Any]]], ignore: set[str] | None = None) -> bool:
    ignored = ignore or set()
    return all(iid in ignored or not boxes_overlap(obb, other) for iid, other in occupancy)


def placement_scale(asset: dict[str, Any], maximum_xy: tuple[float, float] | None = None) -> float | None:
    scale = 1.0
    if maximum_xy:
        native = normalized_native(asset)
        scale = min(scale, maximum_xy[0] / max(native[0], 1e-6), maximum_xy[1] / max(native[1], 1e-6))
    if scale < 0.45:
        return None
    return physical_asset_scale(asset, min(1.25, max(0.45, scale)), fit_only=bool(maximum_xy))


def try_supported(
    doc: dict[str, Any], asset: dict[str, Any], rng: random.Random, soft: bool = False,
    parent_classes: set[str] | None = None,
) -> tuple[float, list[float], float, list[dict[str, Any]], str] | None:
    parent_classes = parent_classes or (SOFT_PARENT_CLASSES if soft else FLOOR_PARENT_CLASSES)
    parents = [
        (str(iid), record) for iid, record in doc["instances"].items()
        if record.get("class") in parent_classes and record.get("resolved_obb", record.get("obb"))
        and record.get("asset", {}).get("asset_id")
    ]
    rng.shuffle(parents)
    occupancy = existing_occupancy(doc)
    for parent_id, parent in parents[:24]:
        obb = parent.get("resolved_obb", parent["obb"])
        parent_bottom = float(obb["center"][2]) - float(obb["size"][2]) / 2
        parent_top = float(obb["center"][2]) + float(obb["size"][2]) / 2
        if not soft and (
            parent.get("placement_role") in {"wall_mounted", "ceiling_mounted"}
            or not 0.25 <= parent_top <= 1.35
        ):
            continue
        scale = placement_scale(asset, (float(obb["size"][0]) * 0.72, float(obb["size"][1]) * 0.72))
        if scale is None:
            continue
        bottom = (
            parent_bottom + min(0.65, float(obb["size"][2]) * 0.55)
            if soft and parent.get("class") in {"bed", "sofa", "mattress"}
            else parent_top
        )
        parent_yaw = float(obb.get("yaw", 0.0))
        cosine, sine = math.cos(parent_yaw), math.sin(parent_yaw)
        for _ in range(32):
            local_x = rng.uniform(-0.38, 0.38) * float(obb["size"][0])
            local_y = rng.uniform(-0.38, 0.38) * float(obb["size"][1])
            x = float(obb["center"][0]) + cosine * local_x - sine * local_y
            y = float(obb["center"][1]) + sine * local_x + cosine * local_y
            yaw = rng.uniform(-math.pi, math.pi)
            candidate = generated_record("probe", asset, scale, [x, y, bottom], yaw, [], "probe", 0)

            fits = True
            for corner in obb_corners(candidate["resolved_obb"]):
                dx = corner[0] - float(obb["center"][0])
                dy = corner[1] - float(obb["center"][1])
                px = cosine * dx + sine * dy
                py = -sine * dx + cosine * dy
                if (
                    abs(px) > float(obb["size"][0]) / 2 - 0.01
                    or abs(py) > float(obb["size"][1]) / 2 - 0.01
                ):
                    fits = False
                    break
            if not fits:
                continue

            collision_margin = min(0.005, max(0.0005, float(candidate["resolved_obb"]["size"][2]) * 0.1))
            if any(
                iid != parent_id and boxes_overlap(candidate["resolved_obb"], other, margin=collision_margin)
                for iid, other in occupancy
            ):
                continue
            relation = [{
                "type": "supported_by",
                "parent": parent_id,
                "surface_id": "resolved_obb_top",
                "surface_uv": [
                    round(local_x / max(float(obb["size"][0]), 1e-6), 6),
                    round(local_y / max(float(obb["size"][1]), 1e-6), 6),
                ],
                "support_mode": "soft_surface" if soft else "horizontal_surface",
            }]
            return scale, [x, y, bottom], yaw, relation, "soft_surface" if soft else "supported_surface"
    return None


def wall_pose(
    doc: dict[str, Any], asset: dict[str, Any], rng: random.Random, mounted: bool
) -> tuple[float, list[float], float, list[dict[str, Any]], str] | None:
    segments = wall_segments(doc.get("structure", []))
    polygons = room_polygons(doc.get("structure", []))
    if not segments or not polygons:
        return None
    opening_boxes = [
        {
            "center": [float(value) for value in row["center"]],
            "size": [float(row["extent"][0]), max(float(row["extent"][1]), 0.50),
                     float(row["extent"][2])],
            "yaw": float(row.get("yaw", 0.0)),
        }
        for row in doc.get("structure", [])
        if row.get("type") in OPENINGS and row.get("center") and row.get("extent")
    ]
    rng.shuffle(segments)
    native = asset["native_size"]
    for a, b, wall_id in segments[:32]:
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        if length < 0.5:
            continue
        tangent = math.atan2(b[1] - a[1], b[0] - a[0])
        t = rng.uniform(0.2, 0.8)
        point = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
        direction = [(b[0] - a[0]) / length, (b[1] - a[1]) / length]
        normals = [[-direction[1], direction[0]], [direction[1], -direction[0]]]
        inward_options = [
            normal for normal in normals
            if any(
                point_in_polygon(
                    [point[0] + normal[0] * 0.12, point[1] + normal[1] * 0.12],
                    polygon,
                    0.01,
                )
                for polygon in polygons
            )
        ]
        if inward_options:
            inward = inward_options[rng.randrange(len(inward_options))]
        else:
            room_center = min(
                (polygon_center(polygon) for polygon in polygons),
                key=lambda center: math.hypot(center[0] - point[0], center[1] - point[1]),
            )
            inward = [room_center[0] - point[0], room_center[1] - point[1]]
            norm = max(math.hypot(inward[0], inward[1]), 1e-6)
            inward = [inward[0] / norm, inward[1] / norm]
        yaw = tangent if native[0] >= native[1] else tangent - math.pi / 2
        front_yaw = asset.get('front_yaw')
        local_front = rotate([math.cos(front_yaw), math.sin(front_yaw)], yaw) if front_yaw is not None else rotate([0.0, -1.0], yaw)
        if asset.get("front_yaw") is not None and local_front[0] * inward[0] + local_front[1] * inward[1] < 0:
            yaw += math.pi
        along = max(float(native[0]), float(native[1]))
        scale = min(1.0, (length * 0.7) / max(along, 1e-6), (ceiling_height(doc) * 0.7) / max(float(native[2]), 1e-6))
        scale = physical_asset_scale(asset, scale, fit_only=True)
        if scale is None:
            continue
        if scale < 0.45:
            continue
        depth = min(float(native[0]), float(native[1])) * scale
        wall = next(row for row in doc['structure'] if row.get('type') == 'wall' and row.get('id') == wall_id)
        wall_half = float(wall['extent'][1]) / 2
        offset = wall_half + depth / 2 + (0.008 if mounted else 0.04)
        xy = [point[0] + inward[0] * offset, point[1] + inward[1] * offset]
        z = max(0.35, min(ceiling_height(doc) - float(native[2]) * scale - 0.18, 1.25 - float(native[2]) * scale / 2)) if mounted else 0.0
        bottom = [xy[0], xy[1], z]
        relation = [{"type": "mounted_on" if mounted else "against_wall", "structure_id": wall_id}]
        probe = generated_record(
            "probe", asset, scale, bottom, wrap_pi(yaw), relation,
            "wall_mounted" if mounted else "floor_against_wall", 0,
        )
        if any(boxes_overlap(probe["resolved_obb"], opening, margin=0.0)
               for opening in opening_boxes):
            continue
        if collision_free(probe["resolved_obb"], existing_occupancy(doc)):
            return scale, bottom, wrap_pi(yaw), relation, "wall_mounted" if mounted else "floor_against_wall"
    return None


def floor_pose(
    doc: dict[str, Any], asset: dict[str, Any], rng: random.Random, covering: bool = False
) -> tuple[float, list[float], float, list[dict[str, Any]], str] | None:
    polygons = room_polygons(doc.get("structure", []))
    contexts = room_contexts(doc, polygons)
    polygon = select_room(asset, polygons, contexts, rng)
    if polygon is None:
        return None
    xs, ys = [p[0] for p in polygon], [p[1] for p in polygon]
    occupancy = existing_occupancy(doc)
    maximum = (max(xs) - min(xs), max(ys) - min(ys))
    scale = placement_scale(asset, (maximum[0] * 0.65, maximum[1] * 0.65))
    if scale is None:
        return None
    for _ in range(64):
        point = [rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys))]
        yaw = rng.uniform(-math.pi, math.pi)
        probe = generated_record("probe", asset, scale, [point[0], point[1], 0.01 if covering else 0.0], yaw, [], "probe", 0)
        if not box_in_polygon(probe["resolved_obb"], polygon):
            continue
        if covering or collision_free(probe["resolved_obb"], occupancy):
            return scale, [point[0], point[1], 0.01 if covering else 0.0], yaw, [], "floor_covering_random" if covering else "floor_random_collision_free"
    return None


def opening_pose(
    doc: dict[str, Any], asset: dict[str, Any], opening_type: str, rng: random.Random
) -> tuple[float, list[float], float, list[dict[str, Any]], str] | None:
    occupied_opening_ids = {
        str(relation.get("structure_id"))
        for record in doc.get("instances", {}).values()
        if record.get("asset", {}).get("asset_id")
        for relation in record.get("relations", [])
        if relation.get("type") == "fills_opening" and relation.get("structure_id") is not None
    }
    openings = [
        row for row in doc.get("structure", [])
        if row.get("type") == opening_type
        and str(row.get("id")) not in occupied_opening_ids
    ]
    if not openings:
        return None
    native = normalized_native(asset)
    rng.shuffle(openings)
    for row in openings:
        width_ratio = float(row["extent"][0]) / max(native[0], 1e-6)
        height_ratio = float(row["extent"][2]) / max(native[2], 1e-6)
        aspect_residual = abs(math.log(max(width_ratio, 1e-12) / max(height_ratio, 1e-12)))
        scale = min(width_ratio, height_ratio)
        scale = physical_asset_scale(asset, scale, fit_only=True)
        if scale is None:
            continue
        if aspect_residual > 1.2 or not 0.35 <= scale <= 3.0:
            continue
        bottom_z = (
            float(row["center"][2]) - float(row["extent"][2]) / 2
            if opening_type == "door"
            else float(row["center"][2]) - float(native[2]) * scale / 2
        )
        bottom = [
            float(row["center"][0]),
            float(row["center"][1]),
            bottom_z,
        ]
        relation = [{"type": "fills_opening", "structure_id": row.get("id"), "opening_type": opening_type}]
        return scale, bottom, float(row.get("yaw", 0.0)), relation, f"opening_{opening_type}"
    return None


def ceiling_pose(
    doc: dict[str, Any], asset: dict[str, Any], rng: random.Random
) -> tuple[float, list[float], float, list[dict[str, Any]], str] | None:
    polygons = room_polygons(doc.get("structure", []))
    if not polygons:
        return None
    polygon = sorted(polygons, key=polygon_area, reverse=True)[rng.randrange(min(3, len(polygons)))]
    center = polygon_center(polygon)
    scale = placement_scale(asset)
    if scale is None or float(asset["native_size"][2]) * scale >= ceiling_height(doc) - 0.2:
        return None
    z = ceiling_height(doc) - float(asset["native_size"][2]) * scale
    return scale, [center[0], center[1], z], rng.uniform(-math.pi, math.pi), [{"type": "mounted_on_ceiling"}], "ceiling_mounted"


def find_asset_pose(
    doc: dict[str, Any], asset: dict[str, Any], seed: int, salt: str,
) -> tuple[float, list[float], float, list[dict[str, Any]], str] | None:
    scene = str(doc.get("scene"))
    rng = random.Random(stable_int(seed, "placement", scene, salt))
    role = asset["placement_role"]
    if role == "supported_small":
        pose = try_supported(doc, asset, rng, soft=False)
    elif role == "desk_edge_attached":
        pose = try_supported(doc, asset, rng, soft=False, parent_classes={"table"})
    elif role == "attached_plumbing":
        pose = try_supported(doc, asset, rng, soft=False, parent_classes={"cabinet"})
    elif role == "soft_surface":
        pose = try_supported(doc, asset, rng, soft=True)
    elif role == "wall_mounted":
        pose = wall_pose(doc, asset, rng, mounted=True)
    elif role == "floor_against_wall":
        pose = wall_pose(doc, asset, rng, mounted=False)
    elif role == "floor_covering":
        pose = floor_pose(doc, asset, rng, covering=True)
    elif role == "ceiling_mounted":
        pose = ceiling_pose(doc, asset, rng)
    elif role.startswith("opening_"):
        pose = opening_pose(doc, asset, role.split("_", 1)[1], rng)
    else:
        pose = floor_pose(doc, asset, rng, covering=False)
    return pose


def place_asset(
    doc: dict[str, Any], uid: str, asset: dict[str, Any], seed: int,
    placement_salt: str | None = None,
) -> tuple[str, dict[str, Any]] | tuple[None, str]:
    role = asset["placement_role"]
    pose = find_asset_pose(doc, asset, seed, placement_salt or f"augment:{uid}")
    if pose is None:
        return None, f"no_valid_{role}_anchor"
    scale, bottom, yaw, relations, method = pose
    ordinal = 0
    while f"balanced:{uid}:{ordinal}" in doc["instances"]:
        ordinal += 1
    iid = f"balanced:{uid}:{ordinal}"
    next_render_id = max((int(row.get("render_instance_id") or 0) for row in doc["instances"].values()), default=0) + 1
    record = generated_record(uid, asset, scale, bottom, yaw, relations, method, next_render_id)
    doc["instances"][iid] = record
    return iid, method


def coverage_stats(selector: AssetSelector, floor: int, cap: int) -> dict[str, Any]:
    counts = [selector.counts_train[uid] for uid in selector.assets]
    ordered = sorted(counts)
    percentile = lambda p: ordered[min(len(ordered) - 1, int(p * (len(ordered) - 1)))] if ordered else 0
    return {
        "assets": len(counts),
        "minimum": min(counts, default=0),
        "p10": percentile(0.10),
        "median": percentile(0.50),
        "p90": percentile(0.90),
        "maximum": max(counts, default=0),
        "below_floor": sum(value < floor for value in counts),
        "at_or_above_floor": sum(value >= floor for value in counts),
        "above_soft_cap": sum(value > cap for value in counts),
        "floor_deficit": sum(max(0, floor - value) for value in counts),
        "soft_cap_excess": sum(max(0, value - cap) for value in counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout-root", type=Path, default=DEFAULT_LAYOUT_ROOT)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--input-name", default="layout_3d_v2.json")
    parser.add_argument("--output-name", default="layout_3d_v4_balanced.json")
    parser.add_argument("--report-root", type=Path, default=ROOT / "balance_v4")
    parser.add_argument("--floor", type=int, default=20)
    parser.add_argument("--soft-cap", type=int, default=50)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=20260831)
    parser.add_argument("--max-generated-per-scene", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--augmentation-mode", choices=("none", "insert"), default="none",
        help=("Direct random insertion is legacy behavior. Keep the default 'none' "
              "and use build_same_slot_variants_v4.py for frequency deficits."),
    )
    parser.add_argument("--no-augment", action="store_true")
    args = parser.parse_args()

    catalog_path = args.catalog.resolve()
    catalog = json.loads(catalog_path.read_text())
    catalog_sha256 = sha256_file(catalog_path)
    selector = AssetSelector(catalog, args.floor, args.soft_cap, args.seed)
    paths = sorted(args.layout_root.resolve().glob(f"*/{args.input_name}"), key=lambda path: stable_int(args.seed, path.parent.name))
    if args.limit is not None:
        paths = paths[: args.limit]
    report_root = args.report_root.resolve()
    stats = Counter()
    manifest = []
    role_scenes: dict[str, list[str]] = defaultdict(list)
    output_paths: dict[str, Path] = {}

    for ordinal, path in enumerate(paths, 1):
        doc = json.loads(path.read_text())
        scene = str(doc.get("scene", path.parent.name))
        split = scene_split(scene, args.seed, args.val_fraction)
        output, scene_used, roles = assign_recovered_scene(doc, selector, split, stats)
        output["asset_catalog"] = {"path": str(catalog_path), "sha256": catalog_sha256}
        output["balance_config"] = {
            "count_unit": "distinct_train_scene",
            "floor": args.floor,
            "soft_cap": args.soft_cap,
            "uniform_scale_only": True,
            "camera_constraints": "disabled_at_layout_stage",
        }
        out_path = path.parent / args.output_name
        atomic_json(out_path, output, compact=True)
        output_paths[scene] = out_path
        manifest.append({
            "scene": scene,
            "split": split,
            "input": str(path),
            "output": str(out_path),
            "recovered_assets": len(scene_used),
            "generated_assets": 0,
        })
        if split == "train":
            for role in roles:
                role_scenes[role_family(role)].append(scene)
        if ordinal % 1000 == 0 or ordinal == len(paths):
            print(f"[base] {ordinal}/{len(paths)} assigned={stats['recovered_assigned']} below_floor={coverage_stats(selector, args.floor, args.soft_cap)['below_floor']}", flush=True)

    base_coverage = coverage_stats(selector, args.floor, args.soft_cap)
    failures = []
    generated_by_method = Counter()
    generated_by_scene = Counter()
    manifest_by_scene = {row["scene"]: row for row in manifest}
    if not args.no_augment and args.augmentation_mode == "insert":
        deficits = sorted(
            (
                selector.counts_train[uid],
                len(role_scenes.get(role_family(asset["placement_role"]), [])),
                uid,
            )
            for uid, asset in selector.assets.items() if selector.counts_train[uid] < args.floor
        )
        for prior_count, _, uid in deficits:
            asset = selector.assets[uid]
            family = role_family(asset["placement_role"])
            candidate_scenes = role_scenes.get(family, [])
            if not candidate_scenes and family == "supported":
                candidate_scenes = role_scenes.get("floor_object", [])
            existing = set(selector.support_examples.get(uid, []))
            attempts = 0
            n_candidates = len(candidate_scenes)
            start = stable_int(args.seed, "candidate_start", uid) % max(n_candidates, 1)
            step = max(1, stable_int(args.seed, "candidate_step", uid) % max(n_candidates, 1))
            while n_candidates and math.gcd(step, n_candidates) != 1:
                step += 1
            while selector.counts_train[uid] < args.floor:
                scene = None
                while attempts < n_candidates:
                    candidate = candidate_scenes[(start + attempts * step) % n_candidates]
                    attempts += 1
                    if candidate not in existing and generated_by_scene[candidate] < args.max_generated_per_scene:
                        scene = candidate
                        break
                if scene is None:
                    failures.append({
                        "asset_uid": uid,
                        "semantic_category": asset["semantic_category"],
                        "fine_category": asset["fine_category"],
                        "placement_role": asset["placement_role"],
                        "coverage": selector.counts_train[uid],
                        "reason": "compatible_scene_capacity_exhausted",
                    })
                    break
                existing.add(scene)
                out_path = output_paths[scene]
                doc = json.loads(out_path.read_text())
                iid, reason = place_asset(doc, uid, asset, args.seed)
                if iid is None:
                    if attempts >= n_candidates:
                        failures.append({
                            "asset_uid": uid,
                            "semantic_category": asset["semantic_category"],
                            "fine_category": asset["fine_category"],
                            "placement_role": asset["placement_role"],
                            "coverage": selector.counts_train[uid],
                            "reason": reason,
                        })
                        break
                    continue
                atomic_json(out_path, doc, compact=True)
                selector.counts_train[uid] += 1
                if len(selector.support_examples[uid]) < args.floor:
                    selector.support_examples[uid].append(scene)
                generated_by_scene[scene] += 1
                generated_by_method[reason] += 1
                manifest_by_scene[scene]["generated_assets"] += 1
            if len(generated_by_method) and sum(generated_by_method.values()) % 1000 == 0:
                print(f"[augment] generated={sum(generated_by_method.values())} unresolved={len(failures)}", flush=True)

    final_coverage = coverage_stats(selector, args.floor, args.soft_cap)
    coverage_rows = []
    for uid, asset in sorted(selector.assets.items()):
        coverage_rows.append({
            "asset_uid": uid,
            "asset_source": asset["asset_source"],
            "semantic_category": asset["semantic_category"],
            "fine_category": asset["fine_category"],
            "placement_role": asset["placement_role"],
            "train_scene_count": selector.counts_train[uid],
            "val_scene_count": selector.counts_val[uid],
            "train_scene_examples": selector.support_examples.get(uid, []),
            "below_floor": selector.counts_train[uid] < args.floor,
            "above_soft_cap": selector.counts_train[uid] > args.soft_cap,
        })
    split_counts = Counter(row["split"] for row in manifest)
    report = {
        "schema": "ase-instance-balanced-layout-report-v4",
        "layout_root": str(args.layout_root.resolve()),
        "input_name": args.input_name,
        "output_name": args.output_name,
        "catalog": str(catalog_path),
        "catalog_sha256": catalog_sha256,
        "scenes": len(paths),
        "split_counts": dict(split_counts),
        "seed": args.seed,
        "floor": args.floor,
        "soft_cap": args.soft_cap,
        "base_coverage": base_coverage,
        "final_nominal_coverage": final_coverage,
        "recovered_assignment": dict(sorted(stats.items())),
        "generated": sum(generated_by_method.values()),
        "generated_by_method": dict(sorted(generated_by_method.items())),
        "augmentation_failures": len(failures),
        "notes": [
            "Coverage is nominal distinct-scene support; visibility audit is required after rendering.",
            "Low-frequency production augmentation uses copied-scene same-slot variants; direct insertion is disabled by default.",
            "The raw layout soft cap is intentionally not forced when slot volume exceeds catalog capacity.",
            "A capped asset-uniform training index should enforce the final U=50 sampling cap.",
        ],
    }
    atomic_json(report_root / "balance_report.json", report)
    atomic_json(report_root / "split.json", {row["scene"]: row["split"] for row in manifest})
    atomic_jsonl(report_root / "scene_manifest.jsonl", sorted(manifest, key=lambda row: int(row["scene"])))
    atomic_jsonl(report_root / "asset_coverage.jsonl", coverage_rows)
    atomic_json(report_root / "augmentation_failures.json", failures)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
