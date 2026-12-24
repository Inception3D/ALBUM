from __future__ import annotations

import math
import re
import unicodedata
from typing import Any


ARTIVERSE_TO_SEMANTIC = {
    "aerosol_can": "container",
    "armoire": "storage_furniture",
    "bar_stool": "chair",
    "blender": "appliance",
    "bookcase": "shelf",
    "bottle": "container",
    "bucket": "container",
    "camera": "electronic_device",
    "cap_pen": "small_object",
    "ceiling_fan": "fan",
    "chest_of_drawers": "dresser",
    "clasp_knife": "tool",
    "coffee_table": "table",
    "desk": "table",
    "digital_piano": "musical_instrument",
    "dishwasher": "appliance",
    "display": "electronic_device",
    "display_cabinet": "cabinet",
    "divider": "decoration",
    "door": "door",
    "dumpster": "container_or_basket",
    "electric_clock": "clock",
    "electric_fan": "fan",
    "electric_kettle": "kitchenware",
    "eyeglasses": "personal_item",
    "faucet": "faucet",
    "flashlight": "electronic_device",
    "floor_clock": "clock",
    "floor_lamp": "lamp",
    "game_controller": "electronic_device",
    "grill": "appliance",
    "jewelry_box": "container",
    "kitchen_pot": "kitchenware",
    "laptop": "electronic_device",
    "lidded_bin": "container_or_basket",
    "lighter": "small_object",
    "locker": "storage_furniture",
    "makeup_mirror": "mirror",
    "mechanical_pen": "small_object",
    "memory_stick": "electronic_device",
    "microwave": "appliance",
    "moka_pot": "kitchenware",
    "monitor_arm": "electronic_device",
    "nightstand": "cabinet",
    "oven": "appliance",
    "pedal_bin": "container_or_basket",
    "piano": "musical_instrument",
    "picture_frame": "picture_frame_or_painting",
    "pliers": "tool",
    "recliner_chair": "chair",
    "refrigerator": "appliance",
    "remote": "electronic_device",
    "safe": "storage_furniture",
    "scissors": "tool",
    "shopping_cart": "cart",
    "sideboard": "cabinet",
    "sink_cabinet": "cabinet",
    "skateboard": "exercise_equipment",
    "soap_dispenser": "container",
    "spray_bottle": "container",
    "standing_mirror": "mirror",
    "stapler": "small_object",
    "storage_bench": "bench",
    "storage_box": "container",
    "storage_chest": "cabinet",
    "stroller": "cart",
    "suitcase": "container_or_basket",
    "switch": "utilities",
    "swivel_chair": "chair",
    "table_lamp": "lamp",
    "tabletop_clock": "clock",
    "telescoping_ladder": "ladder",
    "toaster": "appliance",
    "toilet": "toilet",
    "tool_box": "container",
    "tool_cabinet": "cabinet",
    "towel_ring": "utilities",
    "tv_stand": "cabinet",
    "wall_cabinet": "cabinet",
    "wall_clock": "clock",
    "washing_machine": "appliance",
    "wheelie_bin": "container_or_basket",
    "window": "window",
    "wrench": "tool",
}


WALL_FINE = {
    "wall_lamp", "picture_frame", "painting", "wall_decor", "wall_mirror",
    "wall_clock", "switch", "towel_ring", "air_conditioner", "wall_cabinet",
}
CEILING_FINE = {"ceiling_fan", "pendant_lamp", "ceiling_lamp", "spotlight"}
OPENING_FINE = {"door", "window"}
SUPPORTED_FINE = {
    "aerosol_can", "blender", "bottle", "camera", "cap_pen", "clasp_knife",
    "display", "electric_clock", "electric_kettle", "eyeglasses",
    "flashlight", "game_controller", "jewelry_box", "kitchen_pot", "laptop",
    "lighter", "makeup_mirror", "mechanical_pen", "memory_stick", "microwave",
    "moka_pot", "monitor_arm", "remote", "scissors", "soap_dispenser",
    "spray_bottle", "stapler", "table_lamp", "tabletop_clock", "toaster",
    "tool_box", "wrench", "pliers", "vase", "small_plant", "headphones",
    "microphone", "audio_equipment", "record_player",
}
SOFT_FINE = {"pillow", "cushion", "blanket"}
FLOOR_COVERING_FINE = {"rug", "floor_mat"}
AGAINST_WALL_FINE = {
    "armoire", "bookcase", "chest_of_drawers", "desk", "display_cabinet",
    "dishwasher", "floor_clock", "floor_lamp", "locker", "nightstand", "oven",
    "refrigerator", "safe", "sideboard", "sink_cabinet", "standing_mirror",
    "storage_chest", "tool_cabinet", "tv_stand", "wall_cabinet", "washing_machine",
    "cabinet", "wardrobe", "dresser", "shelf", "console_table", "bed",
}

SYMMETRIC_FINE = {
    "bottle", "bucket", "coffee_table", "dining_table", "round_table",
    "kitchen_pot", "moka_pot", "pedal_bin", "plant", "small_plant", "rug",
    "floor_mat", "table_lamp", "vase", "ottoman", "stool", "pet_bed",
}

KITCHEN_FINE = {
    "blender", "dishwasher", "electric_kettle", "faucet", "grill", "kitchen_pot",
    "microwave", "moka_pot", "oven", "refrigerator", "sink_cabinet", "toaster",
}
BATHROOM_FINE = {"faucet", "makeup_mirror", "soap_dispenser", "toilet", "towel_ring"}
BEDROOM_FINE = {"bed", "mattress", "nightstand", "pillow", "wardrobe"}
UTILITY_FINE = {"wheelie_bin", "pedal_bin"}
OFFICE_FINE = {
    "desk", "office_chair", "display", "laptop", "monitor_arm", "printer",
    "table_lamp",
}


def norm(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).lower()
    text = text.replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", text).strip()


def _has(text: str, *tokens: str) -> bool:
    return any(token in text for token in tokens)


def semantic_for_fine(fine: str) -> str:
    if fine in ARTIVERSE_TO_SEMANTIC:
        return ARTIVERSE_TO_SEMANTIC[fine]
    explicit = {
        "air_conditioner": "air_conditioner",
        "armchair": "chair",
        "bed": "bed",
        "bench": "bench",
        "blanket": "blanket",
        "cabinet": "cabinet",
        "chaise_lounge": "sofa",
        "console_table": "table",
        "cushion": "pillow",
        "dining_chair": "chair",
        "dining_table": "table",
        "dresser": "dresser",
        "drum": "musical_instrument",
        "exercise_bike": "exercise_equipment",
        "exercise_equipment": "exercise_equipment",
        "exercise_weight": "exercise_weight",
        "floor_mat": "floor_mat",
        "game_table": "table",
        "guitar": "musical_instrument",
        "hanging_chair": "chair",
        "headphones": "electronic_device",
        "loveseat": "sofa",
        "mattress": "mattress",
        "microphone": "electronic_device",
        "office_chair": "chair",
        "ottoman": "ottoman",
        "audio_equipment": "electronic_device",
        "painting": "picture_frame_or_painting",
        "pet_bed": "pet_bed",
        "pendant_lamp": "lamp",
        "pillow": "pillow",
        "plant": "plant_or_flower_pot",
        "round_table": "table",
        "rug": "rug",
        "record_player": "electronic_device",
        "sectional_sofa": "sofa",
        "shelf": "shelf",
        "side_table": "table",
        "single_seat_sofa": "sofa",
        "small_plant": "plant_or_flower_pot",
        "sofa": "sofa",
        "speaker": "electronic_device",
        "spotlight": "lamp",
        "stepper": "exercise_equipment",
        "stool": "chair",
        "swing": "exercise_equipment",
        "table": "table",
        "treadmill": "exercise_equipment",
        "wall_decor": "decoration",
        "wall_lamp": "lamp",
        "wall_mirror": "mirror",
        "wardrobe": "storage_furniture",
    }
    return explicit.get(fine, fine)


def placement_metadata(fine: str, native_size: list[float] | None = None) -> dict[str, Any]:
    semantic = semantic_for_fine(fine)
    if fine in OPENING_FINE:
        role, support = f"opening_{fine}", "opening"
    elif fine in WALL_FINE:
        role, support = "wall_mounted", "wall"
    elif fine in CEILING_FINE:
        role, support = "ceiling_mounted", "ceiling"
    elif fine in SOFT_FINE:
        role, support = "soft_surface", "soft_surface"
    elif fine in FLOOR_COVERING_FINE:
        role, support = "floor_covering", "floor"
    elif fine == "faucet":
        role, support = "attached_plumbing", "sink_or_counter"
    elif fine == "monitor_arm":
        role, support = "desk_edge_attached", "desk_edge"
    elif fine == "speaker":
        size = native_size or [1.0, 1.0, 1.0]
        if max(size) <= 0.65:
            role, support = "supported_small", "horizontal_surface"
        else:
            role, support = "floor_against_wall", "floor"
    elif fine in SUPPORTED_FINE:
        role, support = "supported_small", "horizontal_surface"
    elif fine in AGAINST_WALL_FINE:
        role, support = "floor_against_wall", "floor"
    else:
        role, support = "floor_freestanding", "floor"

    if fine in KITCHEN_FINE:
        rooms = ["kitchen"]
    elif fine in BATHROOM_FINE:
        rooms = ["bathroom"]
    elif fine in BEDROOM_FINE:
        rooms = ["bedroom"]
    elif fine in UTILITY_FINE:
        rooms = ["kitchen", "bathroom", "utility"]
    elif fine in OFFICE_FINE:
        rooms = ["office", "bedroom", "living_room"]
    elif semantic in {"musical_instrument", "exercise_equipment", "exercise_weight"}:
        rooms = ["living_room", "office", "utility"]
    else:
        rooms = ["any"]

    front_axis = None if fine in SYMMETRIC_FINE else "-Y"
    return {
        "semantic_category": semantic,
        "fine_category": fine,
        "placement_role": role,
        "support_mode": support,
        "allowed_room_contexts": rooms,
        "front_axis": front_axis,
        "symmetry": "rotational" if fine in SYMMETRIC_FINE else "none",
        "native_size_m": native_size,
    }


def classify_instance3d(record: dict[str, Any], component: dict[str, Any]) -> dict[str, Any]:
    broad = str(record.get("category") or "")
    names = list(record.get("selected_asset_names") or [])
    names += list(record.get("node_names") or [])
    names += list(component.get("source_object_names") or [])
    text = norm(" ".join(names))
    size = [float(x) for x in component.get("native_size_m") or record.get("geometry", {}).get("bbox_dims_m") or [1, 1, 1]]
    x, y, z = size
    long_side, short_side = max(x, y), min(x, y)
    fine = None
    confidence = 0.9
    reasons: list[str] = [f"broad:{broad}"]

    if broad == "Bar Chairs":
        fine = "bar_stool"
    elif broad == "Beds":
        fine = "mattress" if _has(text, "mattress", "床垫") or z < 0.35 else "bed"
    elif broad == "Cabinets":
        if _has(text, "nightstand", "bedside", "床头"):
            fine = "nightstand"
        elif _has(text, "wardrobe", "armoire", "closet", "衣柜"):
            fine = "wardrobe"
        elif _has(text, "bookcase", "bookshelf", "shelf", "书架", "层架"):
            fine = "shelf"
        elif _has(text, "dresser", "chest of drawer", "drawers", "斗柜", "梳妆"):
            fine = "dresser"
        elif _has(text, "tv stand", "tv cabinet", "media cabinet", "电视柜"):
            fine = "tv_stand"
        elif _has(text, "sideboard", "buffet", "credenza"):
            fine = "sideboard"
        elif _has(text, "display cabinet", "showcase", "展示柜"):
            fine = "display_cabinet"
        else:
            fine = "cabinet"
            confidence = 0.72
    elif broad == "Desks and Office Chairs":
        chair_word = _has(text, "chair", "seat", "fauteuil", "armchair", "gaming", "座椅", "椅")
        table_word = _has(text, "desk", "table", "console", "workstation", "书桌", "办公桌", "工作台")
        if chair_word and not table_word:
            fine = "office_chair"
        elif table_word and not chair_word:
            fine = "console_table" if "console" in text else "desk"
        elif long_side >= 1.0 and short_side <= 1.1 and z <= 1.15:
            fine = "desk"
            confidence = 0.78
            reasons.append("dimension:desk")
        else:
            fine = "office_chair"
            confidence = 0.68
            reasons.append("dimension:chair")
    elif broad == "Fitness Equipment and Instruments":
        if _has(text, "piano", "yamaha", "roland", "keyboard", "钢琴"):
            fine = "digital_piano" if _has(text, "digital", "keyboard", "roland", "yamaha") else "piano"
        elif _has(text, "guitar", "吉他"):
            fine = "guitar"
        elif _has(text, "drum", "鼓"):
            fine = "drum"
        elif _has(text, "treadmill", "跑步机"):
            fine = "treadmill"
        elif _has(text, "dumbbell", "barbell", "weight", "哑铃", "杠铃"):
            fine = "exercise_weight"
        elif _has(text, "bike", "bicycle", "cycle", "单车"):
            fine = "exercise_bike"
        elif _has(text, "stepper"):
            fine = "stepper"
        elif _has(text, "swing", "秋千"):
            fine = "swing"
        else:
            fine = "exercise_equipment"
            confidence = 0.55
    elif broad == "Mirrors":
        if _has(text, "makeup", "vanity", "化妆") or max(x, y) < 0.5:
            fine = "makeup_mirror"
        elif z > 1.2 and short_side > 0.12:
            fine = "standing_mirror"
        else:
            fine = "wall_mirror"
    elif broad == "Plants":
        fine = "small_plant" if max(size) < 0.65 else "plant"
    elif broad == "Rugs":
        fine = "floor_mat" if _has(text, "door mat", "doormat", "mat ", "地垫") or long_side < 1.15 else "rug"
    elif broad == "Single Chairs":
        if _has(text, "hanging", "swing chair", "吊椅"):
            fine = "hanging_chair"
        elif _has(text, "office", "task chair", "gaming"):
            fine = "office_chair"
        elif _has(text, "armchair", "lounge", "easy chair", "休闲椅", "扶手椅") or long_side > 0.82:
            fine = "armchair"
        else:
            fine = "dining_chair"
    elif broad == "Sofas":
        if _has(text, "sectional", "corner", "l shape", "l-shape", "组合沙发") or long_side > 3.0:
            fine = "sectional_sofa"
        elif _has(text, "chaise", "daybed", "贵妃"):
            fine = "chaise_lounge"
        elif long_side < 1.35:
            fine = "single_seat_sofa"
        elif long_side < 1.9:
            fine = "loveseat"
        else:
            fine = "sofa"
    elif broad == "Stools Ottomans and Chaise Lounges":
        if _has(text, "chaise", "daybed", "longue", "贵妃") or long_side > 1.45:
            fine = "chaise_lounge"
        elif _has(text, "bench", "长凳"):
            fine = "bench"
        elif _has(text, "stool", "凳") and not _has(text, "footstool", "ottoman"):
            fine = "stool"
        elif _has(text, "ottoman", "pouf", "footstool", "脚凳"):
            fine = "ottoman"
        else:
            fine = "ottoman" if long_side > 0.72 else "stool"
            confidence = 0.68
    elif broad == "Table Lights":
        fine = "table_lamp"
    elif broad == "Tables and Table Chair Sets":
        chair_word = _has(text, "chair", "armchair", "stool", "椅", "凳")
        table_word = _has(text, "table", "desk", "console", "桌", "台")
        if chair_word and not table_word:
            fine = "dining_chair"
        elif table_word and not chair_word:
            if _has(text, "coffee", "cocktail", "茶几") or z < 0.6:
                fine = "coffee_table"
            elif _has(text, "console", "玄关"):
                fine = "console_table"
            elif _has(text, "desk", "writing", "书桌"):
                fine = "desk"
            elif long_side < 0.85:
                fine = "side_table"
            else:
                fine = "dining_table"
        elif long_side >= 0.9 and z <= 0.9:
            fine = "coffee_table" if z < 0.6 else "dining_table"
            confidence = 0.8
            reasons.append("mixed_name_dimension:table")
        else:
            fine = "dining_chair"
            confidence = 0.65
            reasons.append("mixed_name_dimension:chair")
    elif broad == "Wall Art":
        fine = "painting" if _has(text, "painting", "canvas", "poster", "画", "油画") else "picture_frame"
    elif broad == "Wall Lights":
        fine = "wall_lamp"
    else:
        fine = norm(broad).replace(" ", "_") or "unknown"
        confidence = 0.25

    metadata = placement_metadata(fine, size)
    metadata.update({
        "classification_confidence": round(float(confidence), 3),
        "classification_reasons": reasons,
        "requires_review": bool(confidence < 0.75 or component.get("split_uncertain")),
    })
    return metadata


def artiverse_metadata(category: str, native_size: list[float]) -> dict[str, Any]:
    fine = str(category).strip().lower().replace("-", "_").replace(" ", "_")
    metadata = placement_metadata(fine, native_size)
    metadata.update({
        "classification_confidence": 1.0,
        "classification_reasons": ["artiverse_directory_taxonomy"],
        "requires_review": False,
    })
    return metadata


def uniform_shape_fit(target: list[float], source: list[float]) -> tuple[float, float, list[float]]:
    ratios = [math.log(max(target[i], 1e-6) / max(source[i], 1e-6)) for i in range(3)]
    log_scale = sum(ratios) / 3.0
    residual = [value - log_scale for value in ratios]
    score = math.exp(-1.75 * sum(abs(value) for value in residual) / 3.0)
    return score, math.exp(log_scale), residual


def taxonomy_registry() -> dict[str, Any]:
    fine = set(ARTIVERSE_TO_SEMANTIC)
    fine.update(WALL_FINE | CEILING_FINE | OPENING_FINE | SUPPORTED_FINE | SOFT_FINE)
    fine.update(FLOOR_COVERING_FINE | AGAINST_WALL_FINE)
    fine.update({
        "armchair", "audio_equipment", "bed", "bench", "blanket", "cabinet",
        "chaise_lounge", "console_table", "cushion", "dining_chair",
        "dining_table", "dresser", "drum",
        "exercise_bike", "exercise_equipment", "exercise_weight", "floor_mat",
        "game_table", "guitar", "hanging_chair", "headphones", "loveseat",
        "mattress", "microphone", "office_chair", "ottoman", "painting",
        "pet_bed", "pillow", "plant", "record_player", "rug", "sectional_sofa",
        "shelf", "side_table", "single_seat_sofa", "sofa", "stepper", "stool",
        "swing", "speaker", "table", "treadmill", "wall_decor", "wall_lamp",
        "wall_mirror", "wardrobe",
    })
    return {name: placement_metadata(name) for name in sorted(fine)}
