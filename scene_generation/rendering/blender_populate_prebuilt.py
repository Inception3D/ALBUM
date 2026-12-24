from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector


ROOT = Path(__file__).resolve().parent
DEFAULT_WAI = Path("/home/share/public_nas/Dataset/mapanything/wai_data/ase")
DEFAULT_CATALOG = ROOT / "instance3d_prepare_v1" / "instance3d_catalog.json"
CV2BL = Matrix(((1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (0, 0, 0, 1)))
_ASSET_PATH_MAP: dict[str, str] | None = None


def arguments() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True)
    parser.add_argument("--base-blend")
    parser.add_argument("--layout")
    parser.add_argument("--out", required=True)
    parser.add_argument("--wai-root", default=str(DEFAULT_WAI))
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG))
    parser.add_argument("--views", type=int, default=3)
    parser.add_argument("--res", type=int, default=640)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--min-view-gap", type=int, default=12)
    parser.add_argument("--engine", choices=("BLENDER_EEVEE", "CYCLES"), default="CYCLES")
    parser.add_argument("--compute-device", choices=("auto", "optix", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--gpu-index", type=int, default=-1,
        help="physical GPU index; -1 selects the GPU with the most free memory",
    )
    parser.add_argument(
        "--lighting", choices=("natural", "bright_natural", "shell", "natural_balanced", "daylight_detail", "natural_practical"), default="natural",
        help="Published v10 shells keep their approved natural_practical settings; natural_balanced/daylight_detail are opt-in trials",
    )
    parser.add_argument("--look", default="AgX - Medium High Contrast")
    parser.add_argument("--exposure", type=float, default=-0.35)
    parser.add_argument("--save-blend", action="store_true", default=True)
    parser.add_argument("--no-save-blend", dest="save_blend", action="store_false")
    parser.add_argument("--strict-materials", action="store_true", default=True)
    parser.add_argument("--no-strict-materials", dest="strict_materials", action="store_false")
    return parser.parse_args(argv)


def walk_node_tree(tree, images: set, visited: set[int]) -> None:
    if tree is None or tree.as_pointer() in visited:
        return
    visited.add(tree.as_pointer())
    for node in tree.nodes:
        image = getattr(node, "image", None)
        if image is not None and image.source == "FILE":
            images.add(image)
        nested = getattr(node, "node_tree", None)
        if nested is not None:
            walk_node_tree(nested, images, visited)


def material_audit(objects: list[bpy.types.Object]) -> dict:
    materials = {
        slot.material
        for obj in objects if obj.type == "MESH"
        for slot in obj.material_slots if slot.material is not None
    }
    images: set[bpy.types.Image] = set()
    visited: set[int] = set()
    for material in materials:
        if material.use_nodes:
            walk_node_tree(material.node_tree, images, visited)

    image_rows = []
    missing = []
    for image in sorted(images, key=lambda row: row.name):
        packed = bool(image.packed_file)
        resolved = ""
        exists = False
        if image.filepath:
            try:
                resolved = bpy.path.abspath(image.filepath, library=image.library)
            except TypeError:
                resolved = bpy.path.abspath(image.filepath)
            exists = os.path.isfile(resolved)
        if not packed and not exists:
            missing.append(image.name)
        image_rows.append({
            "name": image.name,
            "filepath": image.filepath,
            "resolved_path": resolved,
            "packed": packed,
            "external_exists": exists,
            "colorspace": image.colorspace_settings.name,
            "size": [int(image.size[0]), int(image.size[1])],
        })

    signature_rows = []
    for material in sorted(materials, key=lambda row: row.name):
        nodes = []
        links = []
        if material.use_nodes and material.node_tree is not None:
            for node in material.node_tree.nodes:
                nodes.append((node.bl_idname, getattr(getattr(node, "image", None), "name", None)))
            for link in material.node_tree.links:
                links.append((link.from_node.bl_idname, link.from_socket.name,
                              link.to_node.bl_idname, link.to_socket.name))
        signature_rows.append((material.name, sorted(nodes), sorted(links)))
    signature = hashlib.sha256(
        json.dumps(signature_rows, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    return {
        "materials": len(materials),
        "material_names": sorted(row.name for row in materials),
        "material_graph_sha256": signature,
        "images": len(images),
        "packed_images": sum(row["packed"] for row in image_rows),
        "missing_images": missing,
        "image_records": image_rows,
    }


def asset_deployment_path(source_path: str) -> str:
    global _ASSET_PATH_MAP
    if _ASSET_PATH_MAP is None:
        mapping_file = os.environ.get("ASE_ASSET_PATH_MAP")
        _ASSET_PATH_MAP = (
            json.loads(Path(mapping_file).read_text(encoding="utf-8"))
            if mapping_file else {}
        )
    source = os.path.realpath(source_path)
    for prefix, replacement in sorted(_ASSET_PATH_MAP.items(), key=lambda row: -len(row[0])):
        canonical_prefix = os.path.realpath(prefix).rstrip(os.sep)
        if source == canonical_prefix or source.startswith(canonical_prefix + os.sep):
            suffix = source[len(canonical_prefix):].lstrip(os.sep)
            deployed = os.path.join(replacement, suffix) if suffix else replacement
            if not os.path.isfile(deployed):
                raise FileNotFoundError(f"mapped asset missing: {source} -> {deployed}")
            return deployed
    return source_path


def append_asset(path: str) -> list[bpy.types.Object]:
    before = {obj.as_pointer() for obj in bpy.data.objects}
    if path.lower().endswith(".blend"):
        with bpy.data.libraries.load(path, link=False) as (source, target):
            target.objects = list(source.objects)
        for obj in target.objects:
            if obj is not None and not obj.users_collection:
                bpy.context.scene.collection.objects.link(obj)
    else:
        bpy.ops.import_scene.gltf(filepath=path)
    return [obj for obj in bpy.data.objects if obj.as_pointer() not in before]


def world_bounds(objects: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    lo = np.full(3, math.inf)
    hi = np.full(3, -math.inf)
    found = False
    for obj in objects:
        if obj.type != "MESH":
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            if not mesh.vertices:
                continue
            vertices = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
            mesh.vertices.foreach_get("co", vertices)
            matrix = np.asarray(evaluated.matrix_world, dtype=np.float64)
            points = vertices.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
            lo = np.minimum(lo, points.min(axis=0))
            hi = np.maximum(hi, points.max(axis=0))
            found = True
        finally:
            evaluated.to_mesh_clear()
    if not found:
        raise RuntimeError("appended asset contains no mesh")
    return Vector(lo), Vector(hi)


def place_asset(instance_id: str, record: dict, ordinal: int, catalog_by_path: dict) -> dict:
    asset = record["asset"]
    path = str(asset["path"])
    deployed_path = asset_deployment_path(path)
    if not os.path.isfile(deployed_path):
        raise FileNotFoundError(deployed_path)
    pose = record.get("render_pose")
    if not pose:
        raise ValueError(f"v4 fixed asset {instance_id} has no render_pose")

    imported = append_asset(deployed_path)
    meshes = [obj for obj in imported if obj.type == "MESH"]
    lo, hi = world_bounds(imported)
    pivot = Vector(((lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5, lo.z))

    root = bpy.data.objects.new(f"balanced_{ordinal:03d}_{record['class']}", None)
    root["layout_instance_id"] = instance_id
    root["fine_class"] = record.get("fine_class", record["class"])
    root["asset_source"] = asset.get("asset_source", "unknown")
    root["source_asset_path"] = path
    root["deployed_asset_path"] = deployed_path
    bpy.context.scene.collection.objects.link(root)
    for obj in imported:
        if obj.parent is None:
            obj.parent = root
            obj.matrix_parent_inverse = Matrix.Translation(-pivot)
    root.scale = tuple(float(value) for value in pose["scale_xyz"])
    root.rotation_euler = Euler((0.0, 0.0, float(pose["yaw"])))
    root.location = Vector(tuple(float(value) for value in pose["bottom_center"]))

    audit = material_audit(meshes)
    expected = catalog_by_path.get(os.path.realpath(path))
    checks = {"no_missing_images": not audit["missing_images"]}
    if expected is not None:
        quality = expected.get("quality", {})
        checks["material_count_matches_catalog"] = (
            audit["materials"] == int(quality.get("materials", audit["materials"]))
        )
        checks["packed_images_preserved"] = (
            audit["packed_images"] >= int(quality.get("packed_images", 0))
        )
    else:
        checks["material_count_matches_catalog"] = True
        checks["packed_images_preserved"] = True

    obb = record.get("resolved_obb", record.get("obb", {}))
    target_size = obb.get("size", obb.get("extent"))
    native_size = hi - lo
    scale = root.scale
    actual_size = [
        max(float(native_size.x * scale.x), float(native_size.y * scale.y)),
        min(float(native_size.x * scale.x), float(native_size.y * scale.y)),
        float(native_size.z * scale.z),
    ]
    fit_error = None
    if target_size:
        fit_error = max(
            abs(actual_size[index] - float(target_size[index])) / max(float(target_size[index]), 1e-6)
            for index in range(3)
        )

    return {
        "instance_id": instance_id,
        "class": record["class"],
        "fine_class": record.get("fine_class", record["class"]),
        "asset_source": asset.get("asset_source", "unknown"),
        "asset_path": path,
        "deployed_asset_path": deployed_path,
        "root_object": root.name,
        "imported_objects": len(imported),
        "mesh_objects": len(meshes),
        "target_size": target_size,
        "actual_size": [round(value, 6) for value in actual_size],
        "catalog_fit_error": None if fit_error is None else round(fit_error, 7),
        "material_audit": audit,
        "material_checks": checks,
    }


def box_corners(record: dict) -> list[Vector]:
    obb = record.get("resolved_obb", record["obb"])
    center = Vector(tuple(float(value) for value in obb["center"]))
    raw_size = obb["size"] if "size" in obb else obb["extent"]
    size = [float(value) for value in raw_size]
    yaw = float(obb.get("yaw", 0.0))
    cosine, sine = math.cos(yaw), math.sin(yaw)
    points = []
    for sx in (-0.5, 0.5):
        for sy in (-0.5, 0.5):
            for sz in (-0.5, 0.5):
                x, y, z = sx * size[0], sy * size[1], sz * size[2]
                points.append(Vector((center.x + cosine*x - sine*y,
                                      center.y + sine*x + cosine*y,
                                      center.z + z, 1.0)))
    return points


def projected_visibility(frame: dict, items: list, meta: dict) -> dict:
    world_to_camera = Matrix(frame["transform_matrix"]).inverted()
    width, height = int(meta["w"]), int(meta["h"])
    fx, fy, cx, cy = (float(meta[key]) for key in ("fl_x", "fl_y", "cx", "cy"))
    visible = {}
    for instance_id, record, corners in items:
        camera_points = [world_to_camera @ point for point in corners]
        camera_points = [point for point in camera_points if point.z > 0.08]
        if len(camera_points) < 4:
            continue
        us = [fx * point.x / point.z + cx for point in camera_points]
        vs = [fy * point.y / point.z + cy for point in camera_points]
        raw = max(1.0, (max(us) - min(us)) * (max(vs) - min(vs)))
        x0, x1 = max(0.0, min(us)), min(float(width), max(us))
        y0, y1 = max(0.0, min(vs)), min(float(height), max(vs))
        if x1 - x0 < 20 or y1 - y0 < 20:
            continue
        area = (x1 - x0) * (y1 - y0)
        if area / raw < 0.2:
            continue
        visible[instance_id] = {
            "fine_class": record.get("fine_class", record["class"]),
            "area": round(area, 1),
            "bbox2d": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
        }
    return visible


def choose_views(meta: dict, layout: dict, count: int, min_gap: int) -> list[dict]:
    items = [
        (instance_id, record, box_corners(record))
        for instance_id, record in layout["instances"].items()
        if record.get("asset", {}).get("path")
    ]
    candidates = []
    for index, frame in enumerate(meta["frames"]):
        visible = projected_visibility(frame, items, meta)
        if visible:
            candidates.append({"index": index, "frame": frame, "visible": visible})

    selected = []
    covered = set()
    while len(selected) < min(count, len(candidates)):
        best = None
        for candidate in candidates:
            if candidate in selected:
                continue
            if selected and min(abs(candidate["index"] - row["index"]) for row in selected) < min_gap:
                continue
            newly_visible = set(candidate["visible"]) - covered
            area_score = sum(math.log1p(row["area"]) for row in candidate["visible"].values())
            score = 1000 * len(newly_visible) + 25 * len(candidate["visible"]) + area_score
            key = (score, -candidate["index"])
            if best is None or key > best[0]:
                best = (key, candidate)
        if best is None:
            break
        selected.append(best[1])
        covered.update(best[1]["visible"])
    return sorted(selected, key=lambda row: row["index"])


def configure_camera(scene: bpy.types.Scene, meta: dict) -> bpy.types.Object:
    data = bpy.data.cameras.new("balanced_preview_camera")
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = 36.0
    data.lens = float(meta["fl_x"]) * data.sensor_width / float(meta["w"])
    data.shift_x = (float(meta["w"]) / 2.0 - float(meta["cx"])) / float(meta["w"])
    data.shift_y = (float(meta["cy"]) - float(meta["h"]) / 2.0) / float(meta["w"])
    camera = bpy.data.objects.new("balanced_preview_camera", data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    return camera


def least_loaded_gpu_index() -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        return 0
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=5,
        )
        free_mib = [int(line.strip()) for line in result.stdout.splitlines() if line.strip()]
        return max(range(len(free_mib)), key=free_mib.__getitem__) if free_mib else 0
    except Exception as error:
        print(f"[render] could not query free GPU memory: {error}; using GPU 0", flush=True)
        return 0


def configure_cycles_device(scene: bpy.types.Scene, requested: str, gpu_index: int) -> str:
    if requested == "cpu":
        scene.cycles.device = "CPU"
        return "CPU"
    order = {
        "auto": ("CUDA", "OPTIX"),
        "optix": ("OPTIX",),
        "cuda": ("CUDA",),
    }[requested]
    try:
        preferences = bpy.context.preferences.addons["cycles"].preferences
    except (KeyError, AttributeError):
        scene.cycles.device = "CPU"
        return "CPU"
    for backend in order:
        try:
            preferences.compute_device_type = backend
            preferences.get_devices()
            devices = [device for device in preferences.devices if device.type == backend]
            if not devices:
                continue
            selected_index = gpu_index if gpu_index >= 0 else least_loaded_gpu_index()
            if selected_index >= len(devices):
                selected_index = 0
            selected = devices[selected_index]
            for device in preferences.devices:
                device.use = device == selected
            scene.cycles.device = "GPU"
            return f"{backend}:gpu{selected_index}:{selected.name}"
        except Exception as error:
            print(f"[render] {backend} unavailable: {type(error).__name__}: {error}", flush=True)
    scene.cycles.device = "CPU"
    return "CPU"


def light_snapshot(scene: bpy.types.Scene) -> dict:
    rows = []
    for obj in scene.objects:
        if obj.type != "LIGHT":
            continue
        rows.append({
            "name": obj.name,
            "type": obj.data.type,
            "energy": round(float(obj.data.energy), 6),
            "color": [round(float(value), 6) for value in obj.data.color],
        })
    background_strength = None
    sky_sun_intensity = None
    world = scene.world
    if world and world.use_nodes:
        background = world.node_tree.nodes.get("Background")
        if background is not None:
            background_strength = round(float(background.inputs["Strength"].default_value), 6)
        for node in world.node_tree.nodes:
            if node.bl_idname == "ShaderNodeTexSky" and hasattr(node, "sun_intensity"):
                sky_sun_intensity = round(float(node.sun_intensity), 6)
                break
    return {
        "lights": rows,
        "world_background_strength": background_strength,
        "sky_sun_intensity": sky_sun_intensity,
    }


def add_practical_lights(
    scene: bpy.types.Scene,
    placed: list[dict],
    energy: float = 32.0,
    color: tuple[float, float, float] = (1.0, 0.72, 0.50),
    fit_to_asset: bool = False,
) -> int:
    count = 0
    for row in placed:
        label = f"{row.get('class', '')} {row.get('fine_class', '')}".lower()
        if "lamp" not in label and "light" not in label:
            continue
        root = scene.objects.get(row.get("root_object", ""))
        if root is None:
            continue
        height = max(float(row.get("actual_size", [0.0, 0.0, 1.2])[2]), 0.25)
        data = bpy.data.lights.new(f"practical_{count}", "POINT")
        data.energy = energy
        data.color = color
        data.shadow_soft_size = 0.16
        obj = bpy.data.objects.new(f"practical_light_{count}", data)
        if fit_to_asset:
            meshes = [o for o in root.children_recursive if o.type == "MESH"]
            if not meshes:
                raise ValueError(f"No lamp meshes for {root.name}")
            lo, hi = world_bounds(meshes)
            obj.location = ((lo.x + hi.x) / 2, (lo.y + hi.y) / 2,
                            lo.z + (hi.z - lo.z) * 0.74)
            obj["ase_practical_placement"] = "actual_lamp_bounds_74pct_height"
            obj["ase_practical_asset"] = root.name
        else:
            obj.location = (root.location.x, root.location.y,
                            root.location.z + min(max(height * 0.72, 0.45), 1.8))
        scene.collection.objects.link(obj)
        count += 1
    return count


def configure_lighting(scene: bpy.types.Scene, preset: str, placed: list[dict]) -> dict:
    before = light_snapshot(scene)
    version = int(scene.get("ase_lighting_version", 1))
    from ase_natural_lighting import APPROVED_RELEASE, apply_approved_lighting
    if (scene.get("ase_lighting_release") == APPROVED_RELEASE
            and preset in {"natural", "bright_natural", "shell", "natural_practical"}):
        authored = apply_approved_lighting(scene)
        existing = [o for o in scene.objects
                    if o.type == "LIGHT" and o.name.startswith("practical_light_")]
        practical = 0 if existing or preset == "shell" else add_practical_lights(
            scene, placed, energy=55.0, color=(1.0, 0.86, 0.72), fit_to_asset=True)
        return {"preset": "natural_practical", "requested_preset": preset,
                "lighting_release": APPROVED_RELEASE, "shell_lighting_version": version,
                "authored_exposure": float(scene.view_settings.exposure),
                "gains": {"world": 1.0, "window": 0.0, "ceiling": "per_room_area_budget"},
                "practical_lights": practical, "before": before, "after": light_snapshot(scene),
                "authored": authored}
    selected_profile = scene.get("ase_natural_lighting_profile")
    if selected_profile and preset == "bright_natural":
        raise ValueError("This shell has a natural-lighting trial profile. Use --lighting shell "
                         "or its explicit profile; bright_natural would brighten it a second time.")
    if preset in {"natural_balanced", "daylight_detail", "natural_practical"} or (selected_profile and preset == "natural"):
        from ase_natural_lighting import PROFILES, apply_lighting_profile
        profile = preset if preset in PROFILES else selected_profile
        trial = apply_lighting_profile(scene, profile)
        existing = [o for o in scene.objects if o.type == "LIGHT" and o.name.startswith("practical_light_")]
        practical = 0 if existing else add_practical_lights(
            scene, placed, energy=PROFILES[profile]["practical_w"], color=(1.0, 0.86, 0.72),
            fit_to_asset=profile == "natural_practical")
        return {"preset": profile, "shell_lighting_version": version,
                "gains": {"world": 1.0, "window": 0.0, "ceiling": "per_room_area_budget"},
                "practical_lights": practical, "before": before, "after": light_snapshot(scene),
                "trial": trial}
    practical = 0
    gains = {
        "world": 1.0,
        "sky_sun": 1.0,
        "daylight_sun": 1.0,
        "ceiling": 1.0,
        "window": 1.0,
        "practical": 1.0,
    }
    if preset in {"natural", "bright_natural"}:
        if version < 2:
            world = scene.world
            if world and world.use_nodes:
                for node in world.node_tree.nodes:
                    if node.bl_idname == "ShaderNodeTexSky" and hasattr(node, "sun_intensity"):
                        node.sun_intensity *= 0.60
            for obj in scene.objects:
                if obj.type != "LIGHT":
                    continue
                if obj.name.startswith("ceil_light_"):
                    obj.data.energy *= 0.70
                    obj.data.color = (1.0, 0.86, 0.72)
                elif obj.name.startswith("win_light_"):
                    obj.data.energy *= 1.5
                    obj.data.color = (0.94, 0.975, 1.0)
                elif obj.name.startswith("fill_light_"):
                    obj.data.energy = 0.0
        if preset == "bright_natural":
            gains = {
                "world": 1.55,
                "sky_sun": 1.15,
                "daylight_sun": 1.50,
                "ceiling": 1.75,
                "window": 1.50,
                "practical": 1.40,
            }
            world = scene.world
            if world and world.use_nodes:
                background = world.node_tree.nodes.get("Background")
                if background is not None:
                    background.inputs["Strength"].default_value *= gains["world"]
                for node in world.node_tree.nodes:
                    if node.bl_idname == "ShaderNodeTexSky" and hasattr(node, "sun_intensity"):
                        node.sun_intensity *= gains["sky_sun"]
            for obj in scene.objects:
                if obj.type != "LIGHT":
                    continue
                if obj.name == "daylight_sun":
                    obj.data.energy *= gains["daylight_sun"]
                elif obj.name.startswith("ceil_light_"):
                    obj.data.energy *= gains["ceiling"]
                    obj.data.color = (1.0, 0.92, 0.84)
                elif obj.name.startswith("win_light_"):
                    obj.data.energy *= gains["window"]
            practical = add_practical_lights(
                scene, placed,
                energy=32.0 * gains["practical"],
                color=(1.0, 0.80, 0.66),
            )
        else:
            practical = add_practical_lights(scene, placed)
    return {"preset": preset, "shell_lighting_version": version,
            "gains": gains, "practical_lights": practical, "before": before,
            "after": light_snapshot(scene)}


def main() -> None:
    args = arguments()
    scene_id = str(args.scene)
    base_blend = Path(args.base_blend or ROOT / "shells" / scene_id / "shell.blend").resolve()
    layout_path = Path(args.layout or ROOT / "layouts" / scene_id / "layout_3d_v4_balanced.json").resolve()
    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not base_blend.is_file():
        raise FileNotFoundError(base_blend)
    if not layout_path.is_file():
        raise FileNotFoundError(layout_path)

    layout = json.loads(layout_path.read_text())
    meta = json.loads((Path(args.wai_root) / scene_id / "scene_meta.json").read_text())
    catalog_payload = json.loads(Path(args.catalog).read_text())
    catalog_by_path = {
        os.path.realpath(record["canonical_path"]): record
        for record in catalog_payload["assets"].values()
        if record.get("canonical_path")
    }

    bpy.ops.wm.open_mainfile(filepath=str(base_blend), load_ui=False)
    scene = bpy.context.scene
    placed = []
    fixed = [
        (instance_id, record)
        for instance_id, record in layout["instances"].items()
        if record.get("asset", {}).get("path")
    ]
    for ordinal, (instance_id, record) in enumerate(fixed):
        row = place_asset(instance_id, record, ordinal, catalog_by_path)
        placed.append(row)
        print(
            f"[asset] {ordinal + 1}/{len(fixed)} {row['fine_class']} "
            f"materials={row['material_audit']['materials']} images={row['material_audit']['images']} "
            f"packed={row['material_audit']['packed_images']} missing={len(row['material_audit']['missing_images'])}",
            flush=True,
        )

    failed = [
        {"instance_id": row["instance_id"], "checks": row["material_checks"]}
        for row in placed if not all(row["material_checks"].values())
    ]
    if failed and args.strict_materials:
        raise RuntimeError(f"material-preservation audit failed: {failed}")

    scene.render.engine = args.engine
    scene.render.resolution_x = args.res
    scene.render.resolution_y = args.res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = args.look
    except TypeError:
        print(f"[render] unsupported look {args.look!r}; falling back to None", flush=True)
        scene.view_settings.look = "None"
    scene.view_settings.exposure = args.exposure
    lighting_report = configure_lighting(scene, args.lighting, placed)
    compute_device = "not_applicable"
    if args.engine == "CYCLES":
        scene.cycles.samples = args.samples
        scene.cycles.use_denoising = True
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.01
        scene.cycles.max_bounces = 8
        scene.cycles.diffuse_bounces = (6 if scene.get("ase_natural_lighting_profile") == "natural_practical" else 4)
        scene.cycles.glossy_bounces = 4
        scene.cycles.transmission_bounces = 8
        scene.cycles.transparent_max_bounces = 8
        scene.render.use_persistent_data = True
        compute_device = configure_cycles_device(scene, args.compute_device, args.gpu_index)
    else:
        scene.eevee.taa_render_samples = args.samples

    camera = configure_camera(scene, meta)
    views = choose_views(meta, layout, args.views, args.min_view_gap)
    if not views:
        raise RuntimeError("no trajectory view sees any fixed layout asset")
    render_rows = []
    for ordinal, selected in enumerate(views):
        frame = selected["frame"]
        camera.matrix_world = Matrix(frame["transform_matrix"]) @ CV2BL
        path = output / f"view_{ordinal:02d}_{frame['frame_name']}.png"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        render_rows.append({
            "index": selected["index"],
            "frame_name": frame["frame_name"],
            "path": str(path),
            "visible_instances": selected["visible"],
        })
        print(f"[render] {ordinal + 1}/{len(views)} {path.name}", flush=True)

    pack_error = None
    packed_blend = output / f"scene_{scene_id}_populated.blend"
    if args.save_blend:
        try:
            bpy.ops.file.pack_all()
        except Exception as error:
            pack_error = f"{type(error).__name__}: {error}"
        if pack_error and args.strict_materials:
            raise RuntimeError(f"could not pack final populated blend: {pack_error}")
        bpy.ops.wm.save_as_mainfile(filepath=str(packed_blend), compress=True)

    report = {
        "schema": "ase-prebuilt-populated-preview-v1",
        "scene": scene_id,
        "base_blend": str(base_blend),
        "layout": str(layout_path),
        "layout_version": layout.get("version"),
        "fixed_assets": len(fixed),
        "instance3d_assets": sum(row["asset_source"] == "instance3d" for row in placed),
        "artiverse_assets": sum(row["asset_source"] == "artiverse" for row in placed),
        "material_audit_failures": failed,
        "final_pack_error": pack_error,
        "populated_blend": str(packed_blend) if args.save_blend else None,
        "placed": placed,
        "renders": render_rows,
        "render_settings": {
            "engine": args.engine,
            "resolution": args.res,
            "samples": args.samples,
            "denoising": bool(args.engine == "CYCLES" and scene.cycles.use_denoising),
            "adaptive_sampling": bool(args.engine == "CYCLES" and scene.cycles.use_adaptive_sampling),
            "adaptive_threshold": float(scene.cycles.adaptive_threshold) if args.engine == "CYCLES" else None,
            "compute_device": compute_device,
            "view_transform": scene.view_settings.view_transform,
            "look": scene.view_settings.look,
            "exposure": scene.view_settings.exposure,
            "lighting": lighting_report,
        },
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(
        f"[done] scene={scene_id} assets={len(placed)} material_failures={len(failed)} "
        f"views={len(render_rows)} output={output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
