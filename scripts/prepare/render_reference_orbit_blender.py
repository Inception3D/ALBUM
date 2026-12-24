import argparse
import json
import math
from pathlib import Path
import sys
import time
import traceback

import bpy
import numpy as np
from mathutils import Matrix, Vector
from bpy_extras.object_utils import world_to_camera_view

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / 'scene_generation' / 'rendering')]

from metric_reference_camera import plan_cameras, VIEW_NAMES, POLICY_VERSION
from blender_populate_prebuilt import append_asset, world_bounds, material_audit


def atomic_json(path, value):
    temp = path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def add_light(scene, name, offset, center, extent, energy):
    data = bpy.data.lights.new(name, 'AREA')
    data.energy, data.shape, data.size = energy * extent ** 2, 'DISK', 2 * extent
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.location = Vector(center) + Vector(offset) * extent
    obj.rotation_euler = (Vector(center) - obj.location).to_track_quat('-Z', 'Y').to_euler()


def run(task):
    started = time.time()
    output = Path(task['output'])
    output.mkdir(parents=True, exist_ok=True)
    complete = output / 'result.json'
    if complete.exists():
        old = json.loads(complete.read_text())
        if old['signature'] != task['signature']:
            raise ValueError('Different renderer recipe already exists at output')
        return
    bpy.ops.wm.read_factory_settings(use_empty=True)
    objects = append_asset(task['source_path'])
    display_shapes = {
        bone.custom_shape
        for obj in objects if obj.type == 'ARMATURE'
        for bone in obj.pose.bones if bone.custom_shape is not None
    }
    objects = [obj for obj in objects if obj not in display_shapes]
    if task.get('source_to_z_up_minus_y') is not None:
        transform = Matrix(task['source_to_z_up_minus_y']) @ Matrix.Rotation(-math.pi / 2, 4, 'X')
        for obj in objects:
            if obj.parent is None:
                obj.matrix_world = transform @ obj.matrix_world
        bpy.context.view_layer.update()
        lo, hi = world_bounds(objects)
        raw_extent = max(hi - lo)
        if raw_extent <= 1e-9:
            raise ValueError('Empty source geometry')
        factor = task.get('uniform_scale')
        if factor is None:
            factor = task['target_extent_m'] / raw_extent
        for obj in objects:
            if obj.parent is None:
                obj.matrix_world = Matrix.Scale(factor, 4) @ obj.matrix_world
        bpy.context.view_layer.update()
    else:
        factor, raw_extent = 1., None
    audit = material_audit(objects)
    if audit['missing_images']:
        raise ValueError('Missing original material images: ' + str(audit['missing_images']))
    lo, hi = world_bounds(objects)
    lo, hi = np.asarray(lo), np.asarray(hi)
    dims = hi - lo
    extent, center = float(dims.max()), (lo + hi) / 2
    if not np.isfinite(dims).all() or extent <= 1e-6:
        raise ValueError('Invalid metric bounds')
    is_small = bool(task.get('allow_tabletop', True)) and extent < .65
    support, eye_height = (.75, 1.20) if is_small else (0., 1.60)
    offset = np.array([center[0], center[1], lo[2] - support])
    cameras = plan_cameras(
        np.stack([lo - offset, hi - offset]),
        dict(support_height_m=support, eye_height_m=eye_height),
        task.get('resolution', 256),
    )
    resolution = int(task.get('resolution', 256))
    scene = bpy.context.scene
    scene.render.engine, scene.cycles.device = 'CYCLES', 'CPU'
    scene.cycles.samples = int(task.get('samples', 64))
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = .01
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = 'OPENIMAGEDENOISE'
    if hasattr(scene.cycles, 'denoising_use_gpu'):
        scene.cycles.denoising_use_gpu = False
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 6
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 8
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.seed = 42
    scene.render.threads_mode, scene.render.threads = 'FIXED', int(task.get('threads', 2))
    scene.render.resolution_x = scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '8'
    scene.render.film_transparent = True
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
    scene.view_settings.exposure, scene.view_settings.gamma = -.45, 1.
    scene.world = bpy.data.worlds.new('Metric reference neutral studio')
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get('Background')
    bg.inputs['Color'].default_value = (.5, .5, .5, 1.)
    bg.inputs['Strength'].default_value = .8
    add_light(scene, 'reference_key', (1, -2, 3), center, extent, 200)
    add_light(scene, 'reference_fill', (-2, -1, 1), center, extent, 100)
    add_light(scene, 'reference_rear', (1, 2, 2), center, extent, 100)
    data = bpy.data.cameras.new('Classification perspective reference')
    data.type, data.sensor_fit, data.sensor_width = 'PERSP', 'HORIZONTAL', 36.
    data.clip_start, data.clip_end = max(.00001, extent * .001), max(100., extent * 100.)
    camera = bpy.data.objects.new('Classification perspective reference', data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    checks = []
    for i, spec in enumerate(cameras):
        data.lens = 36. / (2 * math.tan(math.radians(spec['effective_fov_deg']) / 2))
        camera.location = Vector(np.array(spec['eye_xyz_m']) + offset)
        target = Vector(np.array(spec['target_xyz_m']) + offset)
        camera.rotation_euler = (target - camera.location).to_track_quat('-Z', 'Y').to_euler()
        bpy.context.view_layer.update()
        center_uv = world_to_camera_view(scene, camera, target)
        aim_error_pixels = max(abs(center_uv[0] - .5), abs(center_uv[1] - .5)) * resolution
        if not math.isfinite(aim_error_pixels) or aim_error_pixels > .1:
            raise ValueError(f'Blender camera misses the metric center by {aim_error_pixels:.6f} pixels')
        path = output / f'{VIEW_NAMES[i]}.png'
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(str(path), check_existing=False)
        pixels = np.empty(len(image.pixels), np.float32)
        image.pixels.foreach_get(pixels)
        alpha = pixels.reshape(resolution, resolution, 4)[..., 3]
        bpy.data.images.remove(image)
        if not np.isfinite(alpha).all() or not (alpha > .05).any():
            raise ValueError(f'Empty/nonfinite foreground in {VIEW_NAMES[i]}')
        border = max(float(alpha[[0, -1], :].max()), float(alpha[:, [0, -1]].max()))
        if border > .05:
            raise ValueError(f'Clipped silhouette in {VIEW_NAMES[i]}: {border}')
        checks.append(dict(
            foreground_fraction=float((alpha > .05).mean()),
            border_alpha=border,
            aim_error_pixels=aim_error_pixels,
        ))
    result = dict(
        signature=task['signature'], bank=task['bank'], code_id=task['code_id'],
        asset_uid=task['asset_uid'], source_path=task['source_path'],
        category=task.get('category', ''), dimensions_xyz_m=dims.tolist(),
        metric_bounds=[lo.tolist(), hi.tolist()],
        source_to_render_uniform_scale=float(factor), source_extent=raw_extent,
        support_height_m=support, eye_height_m=eye_height,
        cameras=cameras, render_world_offset_m=offset.tolist(), checks=checks,
        material_audit=audit, elapsed_s=time.time() - started,
        camera_policy=POLICY_VERSION, blender_version=bpy.app.version_string,
        usage='classification_reference_only',
    )
    atomic_json(complete, result)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', type=Path, required=True)
    args = ap.parse_args(sys.argv[sys.argv.index('--') + 1:])
    failures = []
    for task in json.loads(args.tasks.read_text()):
        try:
            run(task)
        except Exception:
            err = traceback.format_exc()
            print(err, flush=True)
            failures.append(dict(code_id=task.get('code_id'), error=err))
    if failures:
        raise SystemExit(f'{len(failures)} failed reference tasks')


if __name__ == '__main__':
    main()
