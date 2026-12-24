import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

BANK = Path('/home/huachen/projects/Instant3D-codebook/ASE_V26_DepthEXR_Random20K_20260908')


def fold(deg):
    return (deg + 45.0) % 90.0 - 45.0


def plain_mesh(scene):
    vertices, faces, offset = [], [], 0
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        g = scene.geometry[name]
        if not hasattr(g, 'faces') or len(g.faces) == 0:
            continue
        vertices.append(trimesh.transform_points(np.asarray(g.vertices, dtype=np.float64), transform))
        faces.append(np.asarray(g.faces) + offset)
        offset += len(g.vertices)
    return trimesh.Trimesh(np.concatenate(vertices), np.concatenate(faces), process=False)


def load_mesh(code):
    scene = trimesh.load(BANK / 'canonical_meshes' / f'{code:05d}.glb', force='scene', process=False)
    return plain_mesh(scene)


def min_area_rect(xy):
    hull = xy[ConvexHull(xy).vertices]
    edges = np.diff(np.vstack([hull, hull[:1]]), axis=0)
    angles = np.unique(np.round(np.arctan2(edges[:, 1], edges[:, 0]) % (np.pi / 2), 9))
    best = None
    for a in angles:
        c, s = np.cos(a), np.sin(a)
        r = hull @ np.array([[c, -s], [s, c]])
        span = r.max(0) - r.min(0)
        area = span[0] * span[1]
        if best is None or area < best[0]:
            best = (area, a, span)
    span0 = hull.max(0) - hull.min(0)
    return dict(rect_deg=float(fold(np.degrees(best[1]))), rect_ratio=float(best[0] / (span0[0] * span0[1])),
                rect_span=best[2].tolist(), span0=span0.tolist())


def normal_mode(mesh):
    normals = mesh.face_normals
    area = mesh.area_faces
    keep = np.abs(normals[:, 2]) < 0.2
    if not keep.any():
        return dict(normal_deg=0.0, normal_conc=0.0, normal_peak_deg=0.0, normal_peak_frac=0.0, vertical_area=0.0)
    phi = np.arctan2(normals[keep, 1], normals[keep, 0])
    w = area[keep]
    z = np.sum(w * np.exp(4j * phi)) / w.sum()
    hist, _ = np.histogram(np.degrees(phi) % 90.0, bins=180, range=(0, 90), weights=w)
    kernel = np.exp(-0.5 * (np.arange(-8, 9) / 4.0) ** 2)
    smooth = np.convolve(np.concatenate([hist[-8:], hist, hist[:8]]), kernel, mode='valid')
    peak = int(np.argmax(smooth))
    return dict(normal_deg=float(fold(np.degrees(np.angle(z)) / 4.0)), normal_conc=float(np.abs(z)),
                normal_peak_deg=float(fold(peak * 0.5 + 0.25)), normal_peak_frac=float(smooth[peak] / smooth.sum()),
                vertical_area=float(w.sum() / area.sum()))


def upper_centroid(mesh):
    pts, _ = trimesh.sample.sample_surface(mesh, 4096, seed=0)
    z0, z1 = pts[:, 2].min(), pts[:, 2].max()
    upper = pts[pts[:, 2] > z0 + (z1 - z0) * 0.67]
    return dict(upper_xy=(upper[:, :2].mean(0) if len(upper) else np.zeros(2)).round(4).tolist())


def analyse_mesh(mesh, code):
    xy = np.asarray(mesh.vertices[:, :2], dtype=np.float64)
    out = dict(code=code, bounds=np.asarray(mesh.bounds).round(5).tolist())
    out.update(min_area_rect(xy))
    out.update(normal_mode(mesh))
    out.update(upper_centroid(mesh))
    return out


def analyse(code):
    return analyse_mesh(load_mesh(code), code)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--codes', type=int, nargs='*')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--count', type=int, default=6961)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    codes = args.codes if args.codes else list(range(args.count))[args.shard::args.num_shards]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        done = {json.loads(line)['code'] for line in args.out.read_text().splitlines() if line.strip()}
    with args.out.open('a') as stream:
        for n, code in enumerate(codes):
            if code in done:
                continue
            try:
                row = analyse(code)
            except Exception as error:
                row = dict(code=code, error=repr(error))
            stream.write(json.dumps(row) + '\n')
            stream.flush()
            if n % 200 == 0:
                print(f'shard {args.shard}: {n}/{len(codes)}', flush=True)
    print(f'YAW_DONE shard={args.shard}', flush=True)


if __name__ == '__main__':
    main()
