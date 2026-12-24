import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import numpy as np
np.infty = np.inf
import pyrender
import trimesh
from PIL import Image, ImageDraw, ImageFont

import PIL.Image
import yaw_geometry

PIL.Image.MAX_IMAGE_PIXELS = None
MAX_TEXTURE = 1024
_pil_open = PIL.Image.open


def _open_small(fp, *args, **kwargs):
    image = _pil_open(fp, *args, **kwargs)
    if max(image.size) > MAX_TEXTURE:
        if image.format == 'JPEG':
            image.draft(image.mode, (MAX_TEXTURE, MAX_TEXTURE))
        image.thumbnail((MAX_TEXTURE, MAX_TEXTURE))
    return image


PIL.Image.open = _open_small

BANK = Path('/home/huachen/projects/Instant3D-codebook/ASE_V26_DepthEXR_Random20K_20260908')
TILE = 256
ELEVATION = np.radians(20.0)
DISTANCE = 2.4
DIRS = {'A': (0, -1), 'B': (1, 0), 'C': (0, 1), 'D': (-1, 0)}
try:
    FONT = ImageFont.load_default(size=20)
except TypeError:
    FONT = ImageFont.load_default()


def look_at(eye, target=(0, 0, 0), up=(0, 0, 1)):
    eye, target, up = map(np.asarray, (eye, target, up))
    f = target - eye
    f = f / np.linalg.norm(f)
    s = np.cross(f, up)
    if np.linalg.norm(s) < 1e-6:
        s = np.array([1.0, 0, 0])
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = s, u, -f, eye
    return m


def rz(deg):
    a = np.radians(deg)
    m = np.eye(4)
    m[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return m


def plain_visuals(tm, every_texture=False):
    for g in tm.geometry.values():
        visual = getattr(g, 'visual', None)
        if visual is None or getattr(visual, 'kind', None) != 'texture':
            continue
        if visual.uv is not None and not every_texture:
            continue
        try:
            color = visual.material.main_color
        except Exception:
            color = [180, 180, 180, 255]
        g.visual = trimesh.visual.ColorVisuals(g, vertex_colors=color)


def needs_plain(tm):
    return any(getattr(g.visual, 'kind', None) == 'texture' and g.visual.uv is None
               for g in tm.geometry.values() if hasattr(g, 'visual'))


def build_scene(code, yaw_deg, geometry=None, plain=False):
    tm = trimesh.load(BANK / 'canonical_meshes' / f'{code:05d}.glb', force='scene', process=False)
    if geometry is not None:
        geometry.update(yaw_geometry.analyse_mesh(yaw_geometry.plain_mesh(tm), code))
    if plain or needs_plain(tm):
        plain_visuals(tm, every_texture=plain)
    tm.apply_transform(rz(yaw_deg))
    scene = pyrender.Scene.from_trimesh_scene(tm, bg_color=[0.86, 0.88, 0.91, 1.0], ambient_light=[0.35] * 3)
    return scene


def render(code, yaw_deg, renderer, geometry=None, plain=False):
    scene = build_scene(code, yaw_deg, geometry, plain)
    cam = pyrender.PerspectiveCamera(yfov=np.radians(32.0))
    cam_node = scene.add(cam, pose=np.eye(4))
    key = pyrender.DirectionalLight(color=np.ones(3), intensity=3.0)
    key_node = scene.add(key, pose=np.eye(4))
    tiles = {}
    for name, (dx, dy) in list(DIRS.items()) + [('T', (None, None))]:
        if dx is None:
            eye = np.array([0.0, -0.05, DISTANCE * 1.05])
        else:
            eye = np.array([dx * np.cos(ELEVATION), dy * np.cos(ELEVATION), np.sin(ELEVATION)]) * DISTANCE
        pose = look_at(eye, up=(0, 0, 1) if dx is not None else (0, 1, 0))
        scene.set_pose(cam_node, pose)
        scene.set_pose(key_node, look_at(eye + np.array([0.6, 0.3, 1.2]), up=(0, 0, 1)))
        color, _ = renderer.render(scene, flags=pyrender.RenderFlags.SHADOWS_DIRECTIONAL)
        tiles[name] = color
    return tiles


def compose(tiles, code, title):
    legend = Image.new('RGB', (TILE, TILE), (255, 255, 255))
    d = ImageDraw.Draw(legend)
    d.text((8, 8), f'#{code}', fill=(0, 0, 0), font=FONT)
    for i, line in enumerate(title):
        d.text((8, 40 + 26 * i), line, fill=(0, 0, 0), font=FONT)
    labelled = {}
    for name, img in tiles.items():
        im = Image.fromarray(img)
        dd = ImageDraw.Draw(im)
        dd.rectangle((0, 0, 28, 28), fill=(255, 220, 0))
        dd.text((7, 3), name, fill=(0, 0, 0), font=FONT)
        labelled[name] = np.asarray(im)
    row0 = np.concatenate([labelled['A'], labelled['B'], labelled['C']], 1)
    row1 = np.concatenate([labelled['D'], labelled['T'], np.asarray(legend)], 1)
    return Image.fromarray(np.concatenate([row0, row1], 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--codes', type=int, nargs='*')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--count', type=int, default=6961)
    ap.add_argument('--yaw-table', type=Path, help='json {code: yaw_deg} pre-applied about +Z')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--geometry-out', type=Path, help='also append yaw_geometry rows (original frame) here')
    ap.add_argument('--plain', action='store_true', help='flat material colors for every textured mesh (retry mode)')
    ap.add_argument('--no-skip', action='store_true', help='ignore the failed-codes list (retry mode)')
    args = ap.parse_args()
    names = {a['code_id']: a['training_semantic'] for a in json.loads((BANK / 'assets.json').read_text())}
    yaw = {int(k): float(v) for k, v in json.loads(args.yaw_table.read_text()).items()} if args.yaw_table else {}
    codes = args.codes if args.codes else list(range(args.count))[args.shard::args.num_shards]
    args.out.mkdir(parents=True, exist_ok=True)
    geo_stream = None
    if args.geometry_out:
        args.geometry_out.parent.mkdir(parents=True, exist_ok=True)
        geo_stream = args.geometry_out.open('a')
    renderer = pyrender.OffscreenRenderer(TILE, TILE)
    failures = []
    failed_file = args.out.parent / f'{args.out.name}_failed.txt'
    skip = set(map(int, failed_file.read_text().split())) if failed_file.exists() and not args.no_skip else set()
    for n, code in enumerate(codes):
        path = args.out / f'{code:05d}.png'
        if path.exists() or code in skip:
            continue
        if n and n % 100 == 0:
            renderer.delete()
            renderer = pyrender.OffscreenRenderer(TILE, TILE)
        try:
            geometry = {} if geo_stream else None
            tiles = render(code, yaw.get(code, 0.0), renderer, geometry, plain=args.plain)
            compose(tiles, code, [names[code], f'yaw {yaw.get(code, 0.0):+.1f}']).save(path)
            if geo_stream:
                geo_stream.write(json.dumps(geometry) + '\n')
                geo_stream.flush()
        except Exception as error:
            failures.append((code, repr(error)))
            print(f'FAIL {code}: {error!r}'[:300], flush=True)
            with open(args.out.parent / f'{args.out.name}_failed.txt', 'a') as stream:
                stream.write(f'{code}\n')
            if 'GLError' in repr(error) or 'Shader compile' in repr(error):
                sys.exit(3)
        if n % 200 == 0:
            print(f'shard {args.shard}: {n}/{len(codes)}', flush=True)
    renderer.delete()
    print(f'RENDER_DONE shard={args.shard} failures={len(failures)}', flush=True)


if __name__ == '__main__':
    main()
