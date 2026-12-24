from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
import tempfile
import socket
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix


HERE = Path(__file__).resolve().parent
HELPER_ROOT = Path(os.environ.get(
    "ASE_RENDER_HELPER_ROOT", str(HERE)
)).resolve()
sys.path.insert(0, str(HELPER_ROOT))

from blender_populate_prebuilt import (
    CV2BL,
    configure_camera,
    configure_cycles_device,
    configure_lighting,
    place_asset,
)


SCHEMA = "ase-internscenes-blender-direct-perspective-v1"

from frame_sampling import add_frame_arguments, policy_from_args, sampling_plan, uniform_frame_indices
from depth_half import ensure_half, read_depth, write_half
from normal_png import from_exr as write_normal_png, CONTRACT as NORMAL_CONTRACT


def arguments() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-key", required=True)
    parser.add_argument("--base-scene", required=True)
    parser.add_argument("--base-blend", type=Path, required=True)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--scene-meta", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    add_frame_arguments(parser)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument("--engine", choices=("CYCLES", "BLENDER_EEVEE"), default="CYCLES")
    parser.add_argument("--compute-device", choices=("auto", "cuda", "optix", "cpu"), default="cuda")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--projection", choices=("perspective", "equirectangular"), default="perspective")
    parser.add_argument(
        "--lighting",
        choices=("natural", "bright_natural", "shell", "natural_balanced", "daylight_detail", "natural_practical"),
        default="natural_practical",
    )
    parser.add_argument("--look", default="AgX - Medium High Contrast")
    parser.add_argument("--exposure", type=float, default=-0.35)
    parser.add_argument("--strict-materials", action="store_true", default=True)
    parser.add_argument("--no-strict-materials", dest="strict_materials", action="store_false")
    parser.add_argument("--save-populated-blend", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument('--window-depth-schedule', choices=('interleaved', 'prepass'))
    parser.add_argument('--local-output-staging', action='store_true', default=None)
    args = parser.parse_args(argv)
    if args.window_depth_schedule is None:
        profile_path = HELPER_ROOT.parent / 'control' / 'renderer_performance.json'
        profile = json.loads(profile_path.read_text()) if profile_path.is_file() else {}
        host_profile = profile.get('hosts', {}).get(socket.gethostname().split('.')[0], {})
        allowed = host_profile.get('allowed_gpus', [])
        gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        active = not allowed or gpu in [str(index) for index in allowed]
        args.window_depth_schedule = host_profile.get('window_depth_schedule', 'interleaved') if active else 'interleaved'
    if args.local_output_staging is None:
        profile_path = HELPER_ROOT.parent / 'control' / 'renderer_performance.json'
        profile = json.loads(profile_path.read_text()) if profile_path.is_file() else {}
        host_profile = profile.get('hosts', {}).get(socket.gethostname().split('.')[0], {})
        allowed = host_profile.get('allowed_gpus', [])
        active = not allowed or os.environ.get('CUDA_VISIBLE_DEVICES', '') in [str(i) for i in allowed]
        args.local_output_staging = active and host_profile.get('local_output_staging', False)
    if args.window_depth_schedule not in {'interleaved', 'prepass'}:
        raise ValueError('Invalid window depth schedule')
    return args


def atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def safe_label(value: str, maximum: int = 38) -> str:
    label = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_") or "object"
    return label[:maximum]


def stable_instance_name(ordinal: int, semantic: str, uid: str) -> str:
    leaf = uid.rstrip("/").split("/")[-1]
    digest = hashlib.sha1(uid.encode("utf-8")).hexdigest()[:10]
    return f"{ordinal:04d}_{safe_label(semantic)}__{safe_label(leaf, 28)}_{digest}"


def matrix_array(matrix: Matrix) -> np.ndarray:
    return np.asarray([[float(matrix[row][col]) for col in range(4)] for row in range(4)], dtype=np.float32)


def compositor_tree(scene: bpy.types.Scene):
    if hasattr(scene, "compositing_node_group"):
        tree = scene.compositing_node_group
        if tree is None:
            tree = bpy.data.node_groups.new("ASEProductionCompositor", "CompositorNodeTree")
            scene.compositing_node_group = tree
        return tree
    scene.use_nodes = True
    return scene.node_tree


def window_meshes(scene: bpy.types.Scene) -> list[bpy.types.Object]:
    meshes = []
    for obj in scene.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        name = obj.name.lower()
        if name.startswith("window_") or str(obj.get("ase_class", "")).lower() == "window":
            meshes.append(obj)
    return meshes


def prepare_window_depth_layer(scene: bpy.types.Scene, isolate_root: bool = False) -> tuple[str, int]:
    windows = window_meshes(scene)
    if not windows:
        return "", 0
    collection = bpy.data.collections.get("ASE_WindowDepthGeometry")
    if collection is not None:
        bpy.data.collections.remove(collection)
    collection = bpy.data.collections.new("ASE_WindowDepthGeometry")
    scene.collection.children.link(collection)
    main_layer = scene.view_layers[0]
    for layer_collection in main_layer.layer_collection.children:
        if layer_collection.collection == collection:
            layer_collection.exclude = True
    material = bpy.data.materials.get("ASE_WindowDepthOpaque")
    if material is None:
        material = bpy.data.materials.new("ASE_WindowDepthOpaque")
        material.use_nodes = True
        material.node_tree.nodes.clear()
        output = material.node_tree.nodes.new("ShaderNodeOutputMaterial")
        shader = material.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
        shader.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        shader.inputs["Roughness"].default_value = 1.0
        material.node_tree.links.new(shader.outputs["BSDF"], output.inputs["Surface"])
    for source in windows:
        duplicate = source.copy()
        duplicate.data = source.data.copy()
        duplicate.name = f"ASE_WindowDepth_{source.name}"
        duplicate.hide_render = False
        duplicate.data.materials.clear()
        duplicate.data.materials.append(material)
        collection.objects.link(duplicate)
    if scene.camera is not None:
        collection.objects.link(scene.camera)
    for duplicate in collection.objects:
        if duplicate.type == "MESH":
            for polygon in duplicate.data.polygons:
                polygon.material_index = 0
    if isolate_root:
        excluded_root = bpy.data.collections.new("ASE_WindowDepthExcludedRoot")
        scene.collection.children.link(excluded_root)
        for root_object in list(scene.collection.objects):
            if root_object != scene.camera:
                excluded_root.objects.link(root_object)
                scene.collection.objects.unlink(root_object)
    layer = scene.view_layers.new("ASE_WindowDepth")
    layer.use_pass_z = True
    layer.samples = 1
    if hasattr(layer, "cycles"):
        layer.cycles.use_denoising = False
    for layer_collection in layer.layer_collection.children:
        layer_collection.exclude = layer_collection.collection != collection
    if isolate_root:
        layer.update()
        unexpected = [obj.name for obj in layer.objects
                      if obj.type == 'MESH' and obj.name not in collection.objects]
        if unexpected:
            raise RuntimeError(f'Unexpected objects in window-only depth layer: {unexpected[:10]}')
    return layer.name, len(windows)


def configure_index_and_depth_outputs(
    scene: bpy.types.Scene, directory: Path, window_layer_name: str = "", main_layer_name: str = ""
):
    if scene.render.engine != "CYCLES":
        raise ValueError(
            "the exact Object Index pass is only available in Cycles; "
            "production instance-map rendering requires --engine CYCLES"
        )
    view_layer = scene.view_layers[main_layer_name] if main_layer_name else scene.view_layers[0]
    view_layer.use_pass_object_index = True
    view_layer.use_pass_z = True
    tree = compositor_tree(scene)
    tree.nodes.clear()
    layers = tree.nodes.new("CompositorNodeRLayers")
    layers.layer = view_layer.name
    group_output = tree.nodes.new("NodeGroupOutput")
    try:
        tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    except Exception:
        pass
    tree.links.new(layers.outputs["Image"], group_output.inputs["Image"])

    normalize = tree.nodes.new("ShaderNodeMath")
    normalize.operation = "DIVIDE"
    normalize.inputs[1].default_value = 65535.0
    object_index_socket = layers.outputs.get("Object Index") or layers.outputs.get("IndexOB")
    if object_index_socket is None:
        raise RuntimeError("Cycles Render Layers node did not expose the Object Index pass")
    tree.links.new(object_index_socket, normalize.inputs[0])

    output = tree.nodes.new("CompositorNodeOutputFile")
    if hasattr(output.format, "media_type"):
        output.format.media_type = "IMAGE"
    if hasattr(output, "directory"):
        output.directory = str(directory)
        output.file_name = "instance_####"
        output.save_as_render = False
        item = output.file_output_items.new("FLOAT", "ID")
        input_socket = output.inputs[item.name]
    else:
        output.base_path = str(directory)
        output.file_slots[0].path = "instance_"
        input_socket = output.inputs[0]
    output.format.file_format = "PNG"
    output.format.color_mode = "BW"
    output.format.color_depth = "16"
    output.format.compression = 15
    if hasattr(output.format, "color_management"):
        output.format.color_management = "OVERRIDE"
        try:
            output.format.view_settings.view_transform = "Raw"
            output.format.view_settings.look = "None"
            output.format.view_settings.exposure = 0.0
            output.format.view_settings.gamma = 1.0
        except (AttributeError, TypeError):
            pass
    tree.links.new(normalize.outputs[0], input_socket)

    depth_socket = layers.outputs.get("Depth") or layers.outputs.get("Z")
    if depth_socket is None:
        raise RuntimeError("Cycles Render Layers node did not expose the Depth/Z pass")
    if window_layer_name:
        window_layers = tree.nodes.new("CompositorNodeRLayers")
        window_layers.layer = window_layer_name
        window_depth = window_layers.outputs.get("Depth") or window_layers.outputs.get("Z")
        if window_depth is None:
            raise RuntimeError("Window depth view layer did not expose the Depth/Z pass")
        depth_minimum = tree.nodes.new("ShaderNodeMath")
        depth_minimum.operation = "MINIMUM"
        tree.links.new(depth_socket, depth_minimum.inputs[0])
        tree.links.new(window_depth, depth_minimum.inputs[1])
        depth_socket = depth_minimum.outputs[0]
    depth_output = tree.nodes.new("CompositorNodeOutputFile")
    if hasattr(depth_output.format, "media_type"):
        depth_output.format.media_type = "IMAGE"
    if hasattr(depth_output, "directory"):
        depth_output.directory = str(directory)
        depth_output.file_name = "depth_####"
        depth_output.save_as_render = False
        depth_item = depth_output.file_output_items.new("FLOAT", "Depth")
        depth_item.override_node_format = True
        depth_input = depth_output.inputs[depth_item.name]
    else:
        depth_output.base_path = str(directory)
        depth_output.file_slots[0].path = "depth_"
        depth_input = depth_output.inputs[0]
    depth_output.format.file_format = "OPEN_EXR"
    depth_output.format.color_mode = "BW"
    depth_output.format.color_depth = "16"
    depth_output.format.exr_codec = "ZIP"
    if hasattr(depth_output, "file_output_items"):
        depth_item.format.file_format = "OPEN_EXR"
        depth_item.format.color_mode = "BW"
        depth_item.format.color_depth = "16"
        depth_item.format.exr_codec = "ZIP"
        if hasattr(depth_item.format, "color_management"):
            depth_item.format.color_management = "OVERRIDE"
            try:
                depth_item.format.view_settings.view_transform = "Raw"
                depth_item.format.view_settings.look = "None"
                depth_item.format.view_settings.exposure = 0.0
                depth_item.format.view_settings.gamma = 1.0
            except (AttributeError, TypeError):
                pass
    if hasattr(depth_output.format, "color_management"):
        depth_output.format.color_management = "OVERRIDE"
        try:
            depth_output.format.view_settings.view_transform = "Raw"
            depth_output.format.view_settings.look = "None"
            depth_output.format.view_settings.exposure = 0.0
            depth_output.format.view_settings.gamma = 1.0
        except (AttributeError, TypeError):
            pass
    tree.links.new(depth_socket, depth_input)
    return output, depth_output


def configure_normal_output(scene, directory):
    tree = compositor_tree(scene)
    layers = next(n for n in tree.nodes if n.bl_idname == 'CompositorNodeRLayers' and n.layer == scene.view_layers[0].name)
    normal_output = tree.nodes.new('CompositorNodeOutputFile')
    normal_output.format.media_type = 'IMAGE'
    normal_output.directory = str(directory)
    normal_output.file_name = 'normal_####'
    normal_output.save_as_render = False
    normal_output.format.file_format = 'OPEN_EXR'
    normal_output.format.color_depth = '16'
    normal_output.format.exr_codec = 'ZIP'
    normal_output.format.color_mode = 'RGB'
    item = normal_output.file_output_items.new('VECTOR', 'Normal')
    tree.links.new(layers.outputs['Normal'], normal_output.inputs[item.name])
    return normal_output


def set_index_output_prefix(output, prefix: str) -> None:
    if hasattr(output, "file_name"):
        output.file_name = f"{prefix}####"
    else:
        output.file_slots[0].path = prefix


def descendant_meshes(root: bpy.types.Object) -> list[bpy.types.Object]:
    return [obj for obj in root.children_recursive if obj.type == "MESH"]


def compact_material_row(row: dict) -> dict:
    audit = row["material_audit"]
    return {
        "instance_id": row["instance_id"],
        "class": row["class"],
        "fine_class": row["fine_class"],
        "asset_source": row["asset_source"],
        "asset_path": row["asset_path"],
        "deployed_asset_path": row.get("deployed_asset_path", row["asset_path"]),
        "mesh_objects": row["mesh_objects"],
        "materials": audit["materials"],
        "material_graph_sha256": audit["material_graph_sha256"],
        "images": audit["images"],
        "packed_images": audit["packed_images"],
        "missing_images": audit["missing_images"],
        "checks": row["material_checks"],
        "target_size": row["target_size"],
        "actual_size": row["actual_size"],
        "catalog_fit_error": row["catalog_fit_error"],
    }


def remove_previous_outputs(output: Path) -> None:
    patterns = ("r_*.png", "r_*.npz", "r_*Depth.exr", "r_*Normal.exr", "*.json", "*.blend")
    for pattern in patterns:
        for path in output.glob(pattern):
            if path.is_file():
                path.unlink()
    for name in ("clean_canonical_instances", "_id_tmp"):
        path = output / name
        if path.exists():
            shutil.rmtree(path)


def render_window_prepass(scene, camera, meta, frame_indices, layer_name):
    cache_root = Path('/home/huachen/.cache/ase_window_depth')
    cache_root.mkdir(parents=True, exist_ok=True)
    cache = tempfile.TemporaryDirectory(prefix="scene_", dir=cache_root)
    directory = Path(cache.name)
    layer = scene.view_layers[layer_name]
    enabled = {v.name: v.use for v in scene.view_layers}
    for v in scene.view_layers:
        v.use = v == layer
    scene.view_layers[0].use_pass_normal = True
    index_output, depth_output = configure_index_and_depth_outputs(
        scene, directory, main_layer_name=layer_name)
    compositor_tree(scene).nodes.remove(index_output)
    depth_output.format.color_depth = "32"
    if hasattr(depth_output, "file_output_items"):
        for item in depth_output.file_output_items:
            item.format.color_depth = "32"
    paths = {}
    started = time.perf_counter()
    try:
        for ordinal, source_index in enumerate(frame_indices):
            camera.matrix_world = Matrix(meta["frames"][source_index]["transform_matrix"]) @ CV2BL
            scene.frame_set(source_index)
            prefix = f"window_{source_index}_"
            set_index_output_prefix(depth_output, prefix)
            bpy.ops.render.render(write_still=False)
            candidates = list(directory.glob(prefix + "*.exr"))
            if len(candidates) != 1:
                raise RuntimeError(f"Expected one window depth: {candidates}")
            paths[source_index] = candidates[0]
            print(f"[window-prepass] {ordinal + 1}/{len(frame_indices)}", flush=True)
    finally:
        for v in scene.view_layers:
            v.use = enabled[v.name]
    scene.view_layers.remove(layer)
    print(f"[profile] window_prepass={time.perf_counter()-started:.4f}", flush=True)
    return cache, paths, time.perf_counter() - started

def configure_render(scene: bpy.types.Scene, args: argparse.Namespace, placed: list[dict]) -> tuple[str, dict]:
    if args.threads < 1:
        raise ValueError('threads must be positive')
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = args.threads
    scene.render.engine = args.engine
    scene.render.resolution_x = args.resolution
    scene.render.resolution_y = args.resolution if args.projection == "perspective" else args.resolution // 2
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 15
    scene.render.film_transparent = False
    scene.render.use_file_extension = True
    scene.render.use_overwrite = True
    scene.render.use_placeholder = False
    scene.render.use_persistent_data = True
    scene.render.use_compositing = True
    scene.render.use_sequencer = False
    scene.render.image_settings.color_management = "FOLLOW_SCENE"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = args.look
    except TypeError:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = args.exposure
    scene.view_settings.gamma = 1.0
    lighting = configure_lighting(scene, args.lighting, placed)
    compute_device = "not_applicable"
    if args.engine == "CYCLES":
        scene.cycles.samples = args.samples
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = 'OPENIMAGEDENOISE'
        if hasattr(scene.cycles, 'denoising_use_gpu'):
            scene.cycles.denoising_use_gpu = False
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.01
        scene.cycles.max_bounces = 8
        scene.cycles.diffuse_bounces = (
            6 if scene.get("ase_lighting_release") == "natural_practical_r2_20260907" else 4
        )
        scene.cycles.glossy_bounces = 4
        scene.cycles.transmission_bounces = 8
        scene.cycles.transparent_max_bounces = 8
        compute_device = configure_cycles_device(scene, args.compute_device, args.gpu_index)
        if args.compute_device in {'cuda', 'optix'} and compute_device == 'CPU':
            raise RuntimeError('Requested GPU backend unavailable; refusing silent CPU rendering')
    else:
        scene.eevee.taa_render_samples = args.samples
        if hasattr(scene.eevee, "use_taa_reprojection"):
            scene.eevee.use_taa_reprojection = True
    return compute_device, lighting


def main() -> None:
    args = arguments()
    started = time.time()
    args.base_blend = args.base_blend.resolve()
    args.layout = args.layout.resolve()
    args.scene_meta = args.scene_meta.resolve()
    args.catalog = args.catalog.resolve()
    args.out = args.out.resolve()
    for path in (args.base_blend, args.layout, args.scene_meta, args.catalog):
        if not path.is_file():
            raise FileNotFoundError(path)
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / ".done.json").exists() and not args.overwrite:
        raise FileExistsError(f"completed output already exists: {args.out}")
    if args.overwrite:
        remove_previous_outputs(args.out)

    published_staging = args.out
    local_staging = None
    if args.local_output_staging:
        if args.save_populated_blend:
            raise ValueError('Local output staging does not support saved populated blend paths')
        cache = Path('/home/huachen/.cache/ase_local_scene_staging')
        cache.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(cache).free < 8 * 1024**3:
            raise OSError('Insufficient local staging disk space (8 GiB reserve)')
        local_staging = Path(tempfile.mkdtemp(prefix=f'{args.scene_key}_', dir=cache))
        args.out = local_staging
        print(f'[local-staging] {local_staging} -> {published_staging}', flush=True)

    layout = json.loads(args.layout.read_text(encoding="utf-8"))
    meta = json.loads(args.scene_meta.read_text(encoding="utf-8"))
    catalog_doc = json.loads(args.catalog.read_text(encoding="utf-8"))
    if str(meta.get('camera_convention', 'opencv')).lower() != 'opencv':
        raise ValueError('Only explicitly OpenCV source camera poses are supported')
    if layout.get('version') != 25 or not layout.get('rebuild_v25', {}).get('asset_scope_complete'):
        raise ValueError('Not a scope-complete V25 layout')
    active = {u for pool in catalog_doc['by_fine'].values() for u in pool}
    bound = [r for r in layout['instances'].values() if r.get('asset', {}).get('path')]
    if not bound:
        raise ValueError('Empty layout')
    for r in bound:
        u = r['asset']['asset_id']
        if u not in active or r.get('fine_class') in {'door', 'window'}:
            raise ValueError('Excluded or duplicate opening asset: ' + u)
        if os.path.realpath(r['asset']['path']) != os.path.realpath(catalog_doc['assets'][u]['canonical_path']):
            raise ValueError('Asset path differs from frozen catalog: ' + u)
    catalog_by_path = {
        os.path.realpath(str(record["canonical_path"])): record
        for record in catalog_doc["assets"].values()
        if record.get("canonical_path")
    }

    bpy.ops.wm.open_mainfile(filepath=str(args.base_blend), load_ui=False)
    map_path = os.environ.get('ASE_IMAGE_PATH_MAP')
    image_map = json.loads(Path(map_path).read_text()) if map_path else {}
    shell_images = []
    for image in bpy.data.images:
        if image.source != 'FILE' or image.packed_file:
            continue
        original = bpy.path.abspath(image.filepath, library=image.library)
        resolved = original
        for prefix, replacement in sorted(image_map.items(), key=lambda kv: -len(kv[0])):
            if original.startswith(prefix.rstrip('/') + '/'):
                resolved = replacement.rstrip('/') + original[len(prefix.rstrip('/')):]
                break
        if not Path(resolved).is_file():
            raise FileNotFoundError(f'shell image missing: {image.name}: {resolved}')
        if resolved != original:
            image.filepath = resolved
            image.reload()
        shell_images.append({'image': image.name, 'source': original, 'resolved': resolved})
    atomic_json(args.out / 'shell_image_audit.json', {'path_map': map_path, 'images': shell_images, 'missing': []})
    scene = bpy.context.scene
    if scene.get("ase_lighting_release") != "natural_practical_r2_20260907":
        raise ValueError(
            "The random-20K release requires the published V10 natural_practical_r2_20260907 shell"
        )
    for obj in scene.objects:
        obj.pass_index = 0

    fixed = [
        (str(instance_id), record)
        for instance_id, record in layout["instances"].items()
        if record.get("asset", {}).get("path")
    ]
    fixed.sort(key=lambda row: (int(row[1].get("render_instance_id", 1 << 30)), row[0]))
    if len(fixed) > 65534:
        raise ValueError(f"too many rendered instances for uint16 IDs: {len(fixed)}")

    canonical_dir = args.out / "clean_canonical_instances"
    canonical_dir.mkdir(parents=True, exist_ok=True)
    id_to_obj: dict[str, int] = {}
    instance_rows = []
    material_rows = []
    placed = []
    rx_minus_90 = Matrix.Rotation(-math.pi / 2.0, 4, "X")

    for ordinal, (layout_iid, record) in enumerate(fixed, start=1):
        placement = place_asset(layout_iid, record, ordinal, catalog_by_path)
        root = scene.objects[placement["root_object"]]
        bpy.context.view_layer.update()
        meshes = descendant_meshes(root)
        if len(meshes) != placement["mesh_objects"]:
            raise RuntimeError(
                f"asset {layout_iid} descendant mesh mismatch: "
                f"{len(meshes)} != {placement['mesh_objects']}"
            )
        for obj in root.children_recursive:
            if obj.type == "MESH":
                obj.pass_index = ordinal
            elif obj.type in {"LIGHT", "CAMERA"}:
                obj.hide_render = True
        root["render_instance_id"] = ordinal
        uid = str(record["asset"]["asset_id"])
        layout_semantic = str(
            record.get("class", record["asset"].get("semantic_category", "object"))
        )
        semantic = str(
            record.get(
                "training_semantic",
                record.get("fine_class", record["asset"].get("source_category", layout_semantic)),
            )
        )
        name = stable_instance_name(ordinal, semantic, uid)
        id_to_obj[name] = ordinal

        canonical_to_world_zup = root.matrix_world.copy()
        pose = record["render_pose"]
        expected_location = np.asarray(pose["bottom_center"], dtype=np.float64)
        exported_location = np.asarray(canonical_to_world_zup.translation, dtype=np.float64)
        exported_scale = np.asarray(
            [canonical_to_world_zup.col[index].to_3d().length for index in range(3)],
            dtype=np.float64,
        )
        expected_scale = np.asarray(pose["scale_xyz"], dtype=np.float64)
        location_error = float(np.max(np.abs(exported_location - expected_location)))
        scale_error = float(np.max(np.abs(exported_scale - expected_scale)))
        if location_error > 1e-5 or scale_error > 1e-5:
            raise RuntimeError(
                f"stale canonical transform for {layout_iid}: "
                f"location_error={location_error:.8g} scale_error={scale_error:.8g}"
            )
        stored_transform = rx_minus_90 @ canonical_to_world_zup
        np.savez(
            canonical_dir / f"{name}.npz",
            transform_matrix=matrix_array(stored_transform),
        )
        instance_rows.append({
            "instance_name": name,
            "render_id": ordinal,
            "layout_instance_id": layout_iid,
            "asset_uid": uid,
            "asset_path": str(record["asset"]["path"]),
            "asset_source": record["asset"].get("asset_source"),
            "semantic_category": semantic,
            "fine_category": semantic,
            "training_semantic": semantic,
            "layout_semantic_category": layout_semantic,
            "placement_role": record.get("placement_role"),
            "render_pose": record.get("render_pose"),
            "stored_transform_convention": "Rx(-90deg) @ blender_zup_canonical_to_world",
            "canonical_transform_export_version": 2,
            "transform_pose_check": {
                "max_location_error": location_error,
                "max_scale_error": scale_error,
            },
            "canonical_npz": f"clean_canonical_instances/{name}.npz",
        })
        material_rows.append(compact_material_row(placement))
        placed.append(placement)
        print(
            f"[asset] {ordinal}/{len(fixed)} id={ordinal} class={semantic} "
            f"meshes={len(meshes)} materials={placement['material_audit']['materials']} "
            f"images={placement['material_audit']['images']} "
            f"missing={len(placement['material_audit']['missing_images'])}",
            flush=True,
        )

    material_failures = [row for row in material_rows if not all(row["checks"].values())]
    atomic_json(args.out / "material_audit.json", {
        "schema": SCHEMA,
        "scene_key": args.scene_key,
        "assets": len(material_rows),
        "failures": material_failures,
        "records": material_rows,
    })
    if material_failures and args.strict_materials:
        raise RuntimeError(f"material-preservation audit failed for {len(material_failures)} assets")

    atomic_json(args.out / "id_to_obj.json", id_to_obj)
    atomic_json(args.out / "instance_manifest.json", {
        "schema": SCHEMA,
        "scene_key": args.scene_key,
        "base_scene": args.base_scene,
        "layout": str(args.layout),
        "canonical_transform_export": {
            "version": 2,
            "formula": "Rx(-90deg) @ blender_zup_canonical_to_world",
            "dependency_graph_evaluated": True,
        },
        "instances": instance_rows,
    })
    shutil.copy2(args.layout, args.out / "scene_layout.json")

    compute_device, lighting = configure_render(scene, args, placed)
    camera = configure_camera(scene, meta)
    if args.projection == "equirectangular":
        camera.data.type = "PANO"
        camera.data.panorama_type = "EQUIRECTANGULAR"
        camera.data.longitude_min = -math.pi
        camera.data.longitude_max = math.pi
        camera.data.latitude_min = -math.pi / 2
        camera.data.latitude_max = math.pi / 2
    camera_angle_x = 2.0 * math.atan(float(meta["w"]) / (2.0 * float(meta["fl_x"])))
    if args.projection == "equirectangular":
        camera_angle_x = 2.0 * math.pi
    frame_plan, frame_indices = sampling_plan(len(meta['frames']), policy_from_args(args))
    id_tmp = args.out / "_id_tmp"
    id_tmp.mkdir(parents=True, exist_ok=True)
    window_layer_name, window_object_count = prepare_window_depth_layer(
        scene, isolate_root=args.window_depth_schedule == 'prepass')
    window_cache, window_depth_paths, window_prepass_seconds = None, {}, 0.0
    batched_window_depth = bool(window_layer_name and args.window_depth_schedule == 'prepass')
    if batched_window_depth:
        window_cache, window_depth_paths, window_prepass_seconds = render_window_prepass(
            scene, camera, meta, frame_indices, window_layer_name)
    scene.view_layers[0].use_pass_normal = True
    index_output, depth_output = configure_index_and_depth_outputs(
        scene, id_tmp, '' if batched_window_depth else window_layer_name)
    normal_output = configure_normal_output(scene, id_tmp)
    progress_interval = max(1, int(os.environ.get("ASE_PROGRESS_INTERVAL", "16")))

    render_rows = []
    for output_ordinal, source_index in enumerate(frame_indices):
        frame_started = time.time()
        frame = meta["frames"][source_index]
        frame_id = str(source_index)
        camera.matrix_world = Matrix(frame["transform_matrix"]) @ CV2BL
        scene.frame_set(source_index)
        rgb_path = args.out / f"r_{frame_id}.png"
        camera_path = args.out / f"r_{frame_id}.npz"
        scene.render.filepath = str(rgb_path)
        prefix = f"r_{frame_id}ID_"
        normal_prefix = f"r_{frame_id}Normal_"
        set_index_output_prefix(normal_output, normal_prefix)
        depth_prefix = f"r_{frame_id}Depth_"
        set_index_output_prefix(index_output, prefix)
        set_index_output_prefix(depth_output, depth_prefix)
        for stale in id_tmp.glob(f"{prefix}*.png"):
            stale.unlink()
        for stale in id_tmp.glob(f"{depth_prefix}*.exr"):
            stale.unlink()
        _t = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        render_operator_seconds = time.perf_counter() - _t
        _t = time.perf_counter()
        candidates = list(id_tmp.glob(f"{prefix}*.png"))
        if len(candidates) != 1:
            raise RuntimeError(f"expected one Object Index PNG for frame {frame_id}, found {candidates}")
        id_path = args.out / f"r_{frame_id}ID.png"
        os.replace(candidates[0], id_path)
        depth_candidates = list(id_tmp.glob(f"{depth_prefix}*.exr"))
        if len(depth_candidates) != 1:
            raise RuntimeError(
                f"expected one metric Depth EXR for frame {frame_id}, found {depth_candidates}"
            )
        depth_path = args.out / f"r_{frame_id}Depth.exr"
        os.replace(depth_candidates[0], depth_path)
        if window_depth_paths:
            main_depth, depth_attrs, _ = read_depth(depth_path)
            window_depth, _, _ = read_depth(window_depth_paths[source_index])
            temporary_depth = depth_path.with_suffix('.half.tmp')
            write_half(temporary_depth, np.minimum(main_depth, window_depth), depth_attrs)
            os.replace(temporary_depth, depth_path)
        else:
            ensure_half(depth_path)
        normal_candidates = list(id_tmp.glob(f'{normal_prefix}*.exr'))
        if len(normal_candidates) != 1:
            raise RuntimeError(f'Expected one raw Normal EXR, found {normal_candidates}')
        normal_path = args.out / f'r_{frame_id}Normal.png'
        normal_stats = write_normal_png(normal_candidates[0], normal_path)
        normal_candidates[0].unlink()
        np.savez(
            camera_path,
            transform_matrix=matrix_array(camera.matrix_world),
            camera_angle_x=np.asarray(camera_angle_x, dtype=np.float32),
            projection_code=np.asarray(1 if args.projection == "equirectangular" else 0, dtype=np.int32),
            image_size=np.asarray([scene.render.resolution_x, scene.render.resolution_y], dtype=np.int32),
            angular_range=np.asarray([-math.pi, math.pi, -math.pi / 2, math.pi / 2], dtype=np.float32),
        )
        postprocess_seconds = time.perf_counter() - _t
        elapsed = time.time() - frame_started
        render_rows.append({
            "output_ordinal": output_ordinal,
            "source_frame_index": source_index,
            "source_frame_name": frame.get("frame_name"),
            "rgb": rgb_path.name,
            "instance": id_path.name,
            "depth": depth_path.name,
            "normal": normal_path.name,
            "normal_stats": normal_stats,
            "camera": camera_path.name,
            "elapsed_seconds": round(elapsed, 4),
            "render_operator_seconds": round(render_operator_seconds, 4),
            "postprocess_seconds": round(postprocess_seconds, 4),
        })
        if (output_ordinal + 1) % progress_interval == 0 or output_ordinal + 1 == len(frame_indices):
            atomic_json(args.out / "render_progress.json", {
                "scene_key": args.scene_key,
                "completed_frames": output_ordinal + 1,
                "requested_frames": len(frame_indices),
                'frame_sampling': frame_plan,
                "last_source_frame_index": source_index,
                "progress_write_interval": progress_interval,
                "updated_unix": time.time(),
            })
        if local_staging is not None and ((output_ordinal + 1) % progress_interval == 0 or output_ordinal + 1 == len(frame_indices)):
            atomic_json(published_staging / 'render_progress.json',
                        json.loads((args.out / 'render_progress.json').read_text()))
        print(
            f"[render] {output_ordinal + 1}/{len(frame_indices)} source={source_index} "
            f"elapsed={elapsed:.2f}s",
            flush=True,
        )

    if window_cache is not None:
        window_cache.cleanup()
    shutil.rmtree(id_tmp)
    populated_blend = None
    if args.save_populated_blend:
        bpy.ops.file.pack_all()
        populated_blend = args.out / "populated_scene.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(populated_blend), compress=True)

    elapsed_total = time.time() - started
    summary = {
        "schema": SCHEMA,
        "scene_key": args.scene_key,
        "base_scene": args.base_scene,
        "base_blend": str(args.base_blend),
        "shell_lighting_release": scene.get("ase_lighting_release"),
        "shell_lighting_version": scene.get("ase_lighting_version"),
        "layout": str(args.layout),
        "scene_meta": str(args.scene_meta),
        "fixed_assets": len(fixed),
        "material_audit_failures": len(material_failures),
        "trajectory_frames": len(meta["frames"]),
        "rendered_frames": len(render_rows),
        "uniform_source_indices": frame_indices,
        'frame_sampling': frame_plan,
        "camera_angle_x": camera_angle_x,
        "camera_model": args.projection,
        "normal": NORMAL_CONTRACT,
        "depth_distance": "radial_meters",
        "depth_invalid": "positive_infinity",
        "canonical_transform_export": {
            "version": 2,
            "formula": "Rx(-90deg) @ blender_zup_canonical_to_world",
            "dependency_graph_evaluated": True,
        },
        "camera_conventions": {
            "source_pose": str(meta.get("camera_convention", "opencv")).lower() + "_c2w",
            "saved_transform_matrix": "opengl_c2w_blender_camera_x_right_y_up_z_back",
            "source_opencv_to_saved_opengl": [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            "image_pixels": "opencv_raster_u_right_v_down",
            "world": "right_handed_blender_z_up_metric",
        },
        "renders": render_rows,
        "render_settings": {
            "engine": args.engine,
            "resolution": [args.resolution, args.resolution if args.projection == "perspective" else args.resolution // 2],
            "projection": args.projection,
            "samples": args.samples,
            "denoising": bool(scene.cycles.use_denoising),
            "denoiser": scene.cycles.denoiser,
            "denoising_use_gpu": bool(getattr(scene.cycles, 'denoising_use_gpu', False)),
            "adaptive_sampling": bool(scene.cycles.use_adaptive_sampling),
            "adaptive_threshold": scene.cycles.adaptive_threshold,
            "persistent_data": bool(scene.render.use_persistent_data),
            "threads": scene.render.threads,
            "compute_device": compute_device,
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'cuda_device_order': os.environ.get('CUDA_DEVICE_ORDER'),
            'selected_cycles_devices': [
                {'id': d.id, 'type': d.type, 'name': d.name}
                for d in bpy.context.preferences.addons['cycles'].preferences.devices if d.use
            ] if args.engine == 'CYCLES' else [],
            "view_transform": scene.view_settings.view_transform,
            "look": scene.view_settings.look,
            "exposure": scene.view_settings.exposure,
            "lighting": lighting,
            "rgb_color_depth": 8,
            "instance_color_depth": 16,
            "instance_encoding": "Object Index / 65535 -> uint16 grayscale PNG",
            "depth_enabled": True,
            "depth_pass": "Cycles Z",
            "depth_units": "meters",
            "depth_semantics": (
                "distance to nearest foreground surface, capped at the opaque V10 window surface "
                "for rays that otherwise continue outside"
            ),
            "depth_encoding": "single-channel float16 OpenEXR with ZIP compression",
            "depth_window_policy": (
                "outside-window pixels use opaque V10 window geometry depth via MIN(main_z, window_z); "
                "foreground geometry keeps its normal Z depth"
            ),
            "depth_window_layer": window_layer_name or None,
            "depth_window_schedule": args.window_depth_schedule,
            "depth_window_root_isolated": args.window_depth_schedule == 'prepass',
            "window_prepass_seconds": round(window_prepass_seconds, 4),
            "depth_window_objects": window_object_count,
            "depth_antialiasing": False,
        },
        "populated_blend": str(populated_blend) if populated_blend else None,
        "elapsed_seconds": round(elapsed_total, 3),
        "render_pipeline_seconds_per_frame": round((window_prepass_seconds + sum(row["elapsed_seconds"] for row in render_rows)) / len(render_rows), 4),
        "mean_seconds_per_frame": round(sum(row["elapsed_seconds"] for row in render_rows) / len(render_rows), 4),
    }
    atomic_json(args.out / "direct_render_summary.json", summary)
    atomic_json(args.out / ".done.json", {
        "schema": SCHEMA,
        "scene_key": args.scene_key,
        "base_scene": args.base_scene,
        "frames": len(render_rows),
        "instances": len(fixed),
        "depth": "float16_openexr_cycles_z_meters",
        "depth_window_policy": (
            "outside-window pixels use opaque V10 window geometry depth via MIN(main_z, window_z); "
            "foreground geometry keeps its normal Z depth"
        ),
        "canonical_transform_export_version": 2,
        "valid": None,
        "completed_unix": time.time(),
    })
    if local_staging is not None:
        transfer_started = time.time()
        shutil.copytree(local_staging, published_staging, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('.done.json'))
        summary['local_output_staging'] = True
        summary['output_transfer_seconds'] = round(time.time() - transfer_started, 3)
        atomic_json(published_staging / 'direct_render_summary.json', summary)
        atomic_json(published_staging / '.done.json',
                    json.loads((local_staging / '.done.json').read_text()))
        args.out = published_staging
        shutil.rmtree(local_staging)
        print(f'[output-transfer] seconds={summary["output_transfer_seconds"]}', flush=True)
    print(
        f"[done] scene={args.scene_key} frames={len(render_rows)} assets={len(fixed)} "
        f"elapsed={elapsed_total:.1f}s output={args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
