from functools import lru_cache
import random

import numpy as np


def select_wide_covisible_views(reader, scene, reference, chosen_ids, count,
                                edge_margin, min_pixels, min_visible):
    order = reader._get_camera_order(scene)
    if reference not in order or len(order) < count or count < 2:
        return None
    chosen = list(map(int, chosen_ids))
    needed = count - 1
    minimum = max(1, min(int(min_visible), len(chosen)))
    override = reader.instance_edge_override_pixels
    valid, patterns = [], []
    for frame in order:
        if frame == reference:
            continue
        visible = reader._get_mask_visible_ids(
            scene=scene, frame_idx=frame, edge_margin=edge_margin,
            min_pixels=min_pixels, edge_override_pixels=override)
        if visible is None:
            mask = reader._load_seg_mask(scene, frame)
            if mask is None:
                continue
            visible = []
            for iid in chosen:
                area = int((mask == iid).sum())
                if area >= min_pixels and (
                    not reader._instance_touches_edge(mask, iid, margin=edge_margin)
                    or (override > 0 and area >= override)
                ):
                    visible.append(iid)
        visible = set(map(int, visible))
        pattern = sum(1 << j for j, iid in enumerate(chosen) if iid in visible)
        if pattern.bit_count() >= minimum:
            valid.append(frame)
            patterns.append(pattern)
    if len(valid) < needed:
        return None
    full = (1 << len(chosen)) - 1
    distinct = tuple(sorted(set(patterns)))
    by_bit = {1 << j: tuple(p for p in distinct if p & (1 << j))
              for j in range(len(chosen))}

    @lru_cache(None)
    def min_cover(remaining):
        if not remaining:
            return 0
        bit = min((b for b in by_bit if b & remaining), key=lambda b: len(by_bit[b]))
        return min((1 + min_cover(remaining & ~p) for p in by_bit[bit]), default=needed + 1)

    if min_cover(full) > needed:
        return None

    frames = [reference, *valid]
    records = reader._get_scene_frames(scene)
    centers, directions = [], []
    geometry_valid = True
    for frame in frames:
        w2c = np.asarray(records.get(frame, {}).get("w2c"), dtype=np.float64)
        if w2c.shape not in ((3, 4), (4, 4)) or not np.isfinite(w2c).all():
            geometry_valid = False
            break
        rotation, translation = w2c[:3, :3], w2c[:3, 3]
        centers.append(-rotation.T @ translation)
        directions.append(rotation[2])
    positions = {frame: i for i, frame in enumerate(order)}
    trajectory = np.array([positions[f] for f in frames], dtype=np.float64)
    trajectory /= max(len(order) - 1, 1)
    if geometry_valid:
        centers, directions = np.array(centers), np.array(directions)
        directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-9)
        extent = max(float(np.linalg.norm(np.ptp(centers, axis=0))), 1e-6)

    def distances(index):
        fallback = np.abs(trajectory - trajectory[index])
        if not geometry_valid:
            return fallback
        translation = np.linalg.norm(centers - centers[index], axis=1) / extent
        angle = np.arccos(np.clip(directions @ directions[index], -1., 1.)) / np.pi
        return translation + angle + 1e-3 * fallback

    nearest = distances(0)
    remaining, selected = full, []
    available = set(range(1, len(frames)))
    for step in range(needed):
        slots_left = needed - step - 1
        feasible = [i for i in sorted(available)
                    if min_cover(remaining & ~patterns[i - 1]) <= slots_left]
        if not feasible:
            return None
        if getattr(reader,'support_view_sampling','wide_covisible')=='random_covisible':
            scale=max(float(nearest[feasible].max()),1e-9)
            index=random.choices(feasible,weights=[.25+nearest[i]/scale for i in feasible],k=1)[0]
        else:
            index = max(feasible, key=lambda i: nearest[i] + random.random() * 1e-6)
        selected.append(frames[index])
        remaining &= ~patterns[index - 1]
        available.remove(index)
        nearest = np.minimum(nearest, distances(index))
    assert remaining == 0 and len(set(selected)) == needed
    if getattr(reader,'support_view_sampling','wide_covisible')=='random_covisible':
        random.shuffle(selected)
        return [reference,*selected]
    return [reference, *sorted(selected)]

