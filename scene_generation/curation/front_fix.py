from pathlib import Path

import numpy as np
import trimesh

from yaw_geometry import plain_mesh

BANK = Path('/home/huachen/projects/Instant3D-codebook/ASE_V26_DepthEXR_Random20K_20260908')


def rz3(deg):
    q = deg / 90.0
    if abs(q - round(q)) < 1e-9:
        c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][int(round(q)) % 4]
    else:
        a = np.radians(deg)
        c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def is_quarter(deg):
    q = deg / 90.0
    return abs(q - round(q)) < 1e-9


def canonical_vertices(code):
    scene = trimesh.load(BANK / 'canonical_meshes' / f'{code:05d}.glb', force='scene', process=False)
    return np.asarray(plain_mesh(scene).vertices, dtype=np.float64)


def compute_fix(code, yaw_deg, vertices=None):
    rot = rz3(yaw_deg)
    if vertices is None:
        vertices = canonical_vertices(code)
    lo0, hi0 = vertices.min(0), vertices.max(0)
    rotated = vertices @ rot.T
    lo, hi = rotated.min(0), rotated.max(0)
    if is_quarter(yaw_deg):
        center, extent = np.zeros(3), 1.0
        assert np.allclose((lo + hi) / 2, 0, atol=2e-4) and abs(max(hi - lo) - 1) < 2e-4, (code, lo, hi)
    else:
        center, extent = (lo + hi) / 2, float(max(hi - lo))
    cfix = np.eye(4)
    cfix[:3, :3] = rot / extent
    cfix[:3, 3] = -center / extent
    return dict(code=int(code), yaw_deg=float(yaw_deg), cfix=cfix, rotation=rot, center=center, extent=extent,
                bounds_old=np.stack([lo0, hi0]), bounds_new=np.stack([(lo - center) / extent, (hi - center) / extent]))


def apply_points(cfix, points):
    return points @ cfix[:3, :3].T + cfix[:3, 3]
