from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
import traceback
import zlib

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scene_generation' / 'rendering')]

from album.model.canonical64_protocol import (
    COORDINATES, CAMERA_POLICY, LIGHTS,
    cameras, normalization, pixel_rays, transform_points,
    similarity_parts, validate_rasters, render_policy,
)
from blender_populate_prebuilt import append_asset, material_audit


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def evaluated_geometry(objects):
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    vertices, faces, offset = [], [], 0
    for obj in objects:
        if obj.type != 'MESH' or obj.hide_render:
            continue
        evaluated = obj.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        try:
            mesh.calc_loop_triangles()
            if not len(mesh.loop_triangles):
                continue
            v = np.empty((len(mesh.vertices), 3), np.float64)
            mesh.vertices.foreach_get('co', v.ravel())
            v = transform_points(v, np.asarray(evaluated.matrix_world, np.float64))
            f = np.empty((len(mesh.loop_triangles), 3), np.int32)
            mesh.loop_triangles.foreach_get('vertices', f.ravel())
            vertices.append(v)
            faces.append(f + offset)
            offset += len(v)
        finally:
            evaluated.to_mesh_clear()
    if not vertices:
        raise ValueError('No evaluated renderable mesh')
    return np.concatenate(vertices), np.concatenate(faces)


def exact_geometry(tree, resolution, vertices, faces):
    xyz = np.zeros((3, resolution, resolution, 3), np.float32)
    depth = np.zeros((3, resolution, resolution), np.float32)
    valid = np.zeros((3, resolution, resolution), bool)
    for i, cam in enumerate(cameras()):
        origins, directions = pixel_rays(cam, resolution)
        hit_ids = np.full(resolution * resolution, -1, np.int32)
        for j, (origin, direction) in enumerate(zip(origins, directions)):
            location, _, primitive, _ = tree.ray_cast(Vector(origin), Vector(direction), 4.)
            if location is not None:
                z = float(np.dot(np.asarray(location) - origin, direction))
                depth[i].reshape(-1)[j] = z
                xyz[i].reshape(-1, 3)[j] = origin + z * direction
                valid[i].reshape(-1)[j] = True
                hit_ids[j] = primitive
        selected = np.flatnonzero(hit_ids >= 0)
        if len(selected):
            tri = np.asarray(vertices)[np.asarray(faces)[hit_ids[selected]]]
            a = tri[:, 0]
            e1, e2 = tri[:, 1] - a, tri[:, 2] - a
            o, d = origins[selected], directions[selected]
            h = np.cross(d, e2)
            det = np.einsum('ij,ij->i', e1, h)
            with np.errstate(divide='ignore', invalid='ignore'):
                inv = 1 / det
                s = o - a
                u = np.einsum('ij,ij->i', s, h) * inv
                q = np.cross(s, e1)
                v = np.einsum('ij,ij->i', d, q) * inv
                t = np.einsum('ij,ij->i', e2, q) * inv
            correct = np.isfinite(t) & (t > 0) & (t < 4) & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
            for index in np.flatnonzero(~correct):
                all_tri = np.asarray(vertices)[faces]
                aa = all_tri[:, 0]
                ee1, ee2 = all_tri[:, 1] - aa, all_tri[:, 2] - aa
                hh = np.cross(d[index], ee2)
                dd = np.einsum('ij,ij->i', ee1, hh)
                with np.errstate(divide='ignore', invalid='ignore'):
                    ii = 1 / dd
                    ss = o[index] - aa
                    uu = np.einsum('ij,ij->i', ss, hh) * ii
                    qq = np.cross(ss, ee1)
                    vv = qq @ d[index] * ii
                    tt = np.einsum('ij,ij->i', ee2, qq) * ii
                    ok = np.isfinite(tt) & (tt > 0) & (tt < 4) & (uu >= 0) & (vv >= 0) & (uu + vv <= 1)
                if ok.any():
                    t[index] = tt[ok].min()
                    correct[index] = True
            accepted, rejected = selected[correct], selected[~correct]
            depth[i].reshape(-1)[accepted] = t[correct]
            xyz[i].reshape(-1, 3)[accepted] = origins[accepted] + t[correct, None] * directions[accepted]
            valid[i].reshape(-1)[rejected] = False
            depth[i].reshape(-1)[rejected] = 0
            xyz[i].reshape(-1, 3)[rejected] = 0
    return xyz, depth, valid


def configure_studio(native_from_q, samples, resolution):
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    if os.environ.get('ALBUM_CANONICAL_DEVICE', 'CUDA') == 'CUDA':
        prefs = bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type = 'CUDA'
        prefs.get_devices()
        devices = [d for d in prefs.devices if d.type == 'CUDA']
        if devices:
            for d in prefs.devices:
                d.use = d == devices[0]
            scene.cycles.device = 'GPU'
        else:
            scene.cycles.device = 'CPU'
    else:
        scene.cycles.device = 'CPU'
    scene.cycles.samples = samples
    scene.cycles.seed = 42
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = .01
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = 'OPENIMAGEDENOISE'
    if hasattr(scene.cycles, 'denoising_use_gpu'):
        scene.cycles.denoising_use_gpu = False
    scene.cycles.max_bounces = 12
    scene.cycles.diffuse_bounces = 6
    scene.cycles.glossy_bounces = 8
    scene.cycles.transmission_bounces = 12
    scene.cycles.transparent_max_bounces = 16
    scene.render.threads_mode, scene.render.threads = 'FIXED', 2
    scene.render.resolution_x = scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '8'
    scene.render.film_transparent = True
    scene.render.use_persistent_data = True
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
    scene.view_settings.exposure, scene.view_settings.gamma = -.45, 1.
    scene.world = bpy.data.worlds.new('Canonical neutral studio')
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes['Background']
    bg.inputs['Color'].default_value = (.5, .5, .5, 1.)
    bg.inputs['Strength'].default_value = .8
    center, scale, rotation = similarity_parts(native_from_q)
    for index, (offset, energy) in enumerate(LIGHTS):
        data = bpy.data.lights.new(f'Canonical area {index}', 'AREA')
        data.energy, data.shape, data.size = energy * scale ** 2, 'DISK', 2 * scale
        light = bpy.data.objects.new(data.name, data)
        scene.collection.objects.link(light)
        light.location = Vector(transform_points(np.asarray(offset)[None], native_from_q)[0])
        light.rotation_euler = (Vector(center) - light.location).to_track_quat('-Z', 'Y').to_euler()
    data = bpy.data.cameras.new('Fixed normalized-space camera')
    data.type = 'ORTHO'
    data.ortho_scale = CAMERA_POLICY['window'] * scale
    data.clip_start, data.clip_end = scale * .001, scale * 10
    camera = bpy.data.objects.new(data.name, data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    white = bpy.data.materials.new('Canonical opaque white')
    white.use_nodes = True
    bsdf = white.node_tree.nodes.get('Principled BSDF')
    bsdf.inputs['Base Color'].default_value = (.78, .78, .78, 1.)
    bsdf.inputs['Roughness'].default_value = .55
    bsdf.inputs['Metallic'].default_value = 0.
    bsdf.inputs['Emission Color'].default_value = (.78, .78, .78, 1.)
    bsdf.inputs['Emission Strength'].default_value = 0.
    return scene, camera, white, scale, rotation


def png_pixels(path, resolution, background='white'):
    raw = Path(path).read_bytes()
    assert raw[:8] == b'\x89PNG\r\n\x1a\n'
    pos, packed, channels = 8, [], None
    while pos < len(raw):
        n = struct.unpack('>I', raw[pos:pos + 4])[0]
        kind = raw[pos + 4:pos + 8]
        chunk = raw[pos + 8:pos + 8 + n]
        if kind == b'IHDR':
            w, h, bits, color, _, _, interlace = struct.unpack('>IIBBBBB', chunk)
            assert (w, h, bits, color, interlace) == (resolution, resolution, 8, 6, 0)
            channels = 4
        if kind == b'IDAT':
            packed.append(chunk)
        pos += n + 12
    data = np.frombuffer(zlib.decompress(b''.join(packed)), np.uint8).reshape(h, w * channels + 1)
    image = np.zeros((h, w * channels), np.uint8)
    for y in range(h):
        kind = int(data[y, 0])
        for x in range(w * channels):
            a = int(image[y, x - channels]) if x >= channels else 0
            b = int(image[y - 1, x]) if y else 0
            c = int(image[y - 1, x - channels]) if y and x >= channels else 0
            if kind == 0:
                predict = 0
            elif kind == 1:
                predict = a
            elif kind == 2:
                predict = b
            elif kind == 3:
                predict = (a + b) // 2
            elif kind == 4:
                p = a + b - c
                distances = [abs(p - a), abs(p - b), abs(p - c)]
                predict = [a, b, c][distances.index(min(distances))]
            else:
                raise ValueError('Unknown PNG filter')
            image[y, x] = (int(data[y, x + 1]) + predict) & 255
    rgba = image.reshape(h, w, 4)
    alpha = rgba[..., 3:4].astype(np.float32) / 255
    backdrop = 255. if background == 'white' else 0.
    rgb = np.rint(rgba[..., :3].astype(np.float32) * alpha + backdrop * (1 - alpha)).astype(np.uint8)
    return rgb, rgba[..., 3].copy()


def render_asset(row, samples=64, resolution=256, background='white'):
    started = time.monotonic()
    policy = render_policy(resolution, background, False)
    output = Path(row['output'])
    code = int(row['code_id'])
    complete = output / 'rows' / f'{code:05d}.json'
    if complete.exists():
        return
    source = Path(row['source'])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    objects = append_asset(str(source))
    displays = {b.custom_shape for o in objects if o.type == 'ARMATURE' for b in o.pose.bones if b.custom_shape}
    for o in objects:
        if o in displays or o.type in ('LIGHT', 'CAMERA'):
            o.hide_render = True
    objects = [o for o in objects if o not in displays]
    native, faces = evaluated_geometry(objects)
    used = np.unique(faces)
    if 'old_from_q' in row and 'q_from_native' in row:
        old_from_q = np.asarray(row['old_from_q'], np.float64)
        q_from_native = np.asarray(row['q_from_native'], np.float64)
    else:
        old_from_q, _ = normalization(native[used])
        q_from_native = np.linalg.inv(old_from_q)
    vertices_q = transform_points(native, q_from_native)
    tree = BVHTree.FromPolygons(vertices_q.tolist(), faces.tolist(), all_triangles=True, epsilon=0.)
    xyz, depth, valid = exact_geometry(tree, resolution, vertices_q, faces)
    raster_audit = validate_rasters(xyz, depth, valid, resolution)
    native_from_q = np.linalg.inv(q_from_native)
    scene, camera, white, scale, rotation = configure_studio(native_from_q, samples, resolution)
    white.node_tree.nodes['Principled BSDF'].inputs['Emission Strength'].default_value = policy['white_emission_strength']
    appearances, alphas = {}, {}
    with tempfile.TemporaryDirectory(prefix='album_canonical_') as scratch:
        for kind in ('rgb', 'white'):
            scene.view_layers[0].material_override = white if kind == 'white' or row.get('textureless') else None
            images, masks = [], []
            for index, q_camera in enumerate(cameras()):
                matrix = native_from_q @ q_camera
                matrix[:3, :3] = rotation @ q_camera[:3, :3] @ np.diag([1., -1., -1.])
                camera.matrix_world = Matrix(matrix)
                bpy.context.view_layer.update()
                filename = Path(scratch) / f'{kind}_{index}.png'
                scene.render.filepath = str(filename)
                bpy.ops.render.render(write_still=True)
                rgb, alpha = png_pixels(filename, resolution, background)
                images.append(rgb)
                masks.append(alpha)
            appearances[kind], alphas[kind] = np.stack(images), np.stack(masks)
    scene.view_layers[0].material_override = None
    if not valid.any() or not (alphas['white'] > 0).any():
        raise ValueError('No pixel-center geometry in any fixed view')
    directory = output / 'rows'
    directory.mkdir(exist_ok=True, parents=True)
    filename = directory / f'{code:05d}.npz'
    temp = directory / f'{code:05d}.tmp.npz'
    np.savez_compressed(
        temp, xyz=xyz, depth=depth, valid=valid,
        rgb=appearances['rgb'], white=appearances['white'],
        alpha_rgb=alphas['rgb'], alpha_white=alphas['white'],
    )
    temp.replace(filename)
    result = dict(
        status='passed', schema=policy['schema'], coordinates=COORDINATES,
        render_policy=policy, camera=dict(CAMERA_POLICY, resolution=resolution),
        bank=row['bank'], code_id=code, name=row['name'],
        raster=raster_audit, old_from_q=old_from_q.tolist(),
        source_sha256=file_sha(source), row_sha256=file_sha(filename),
        samples=samples, elapsed_s=time.monotonic() - started,
    )
    write_json(complete, result)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', type=Path, required=True)
    ap.add_argument('--samples', type=int, default=64)
    ap.add_argument('--resolution', type=int, choices=(64, 128, 256), default=256)
    ap.add_argument('--background', choices=('black', 'white'), default='white')
    args = ap.parse_args(sys.argv[sys.argv.index('--') + 1:])
    failures = []
    for item in json.loads(args.tasks.read_text()):
        row = json.loads(Path(item).read_text()) if isinstance(item, str) else item
        try:
            render_asset(row, args.samples, args.resolution, args.background)
        except Exception:
            error = traceback.format_exc()
            print(error, flush=True)
            failures.append(dict(code_id=row.get('code_id'), error=error))
    if failures:
        raise SystemExit(f'{len(failures)} failed canonical render rows')


if __name__ == '__main__':
    main()
