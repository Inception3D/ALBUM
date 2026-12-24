from __future__ import annotations

import numpy as np

SCHEMA = 'canonical64_rgb_white_xyz_v1'
COORDINATES = 'bbox_center_longest_extent_meters_v1'
CAMERA_POLICY = dict(projection='orthographic', resolution=64,
                     azimuths_deg=[20., 140., 260.], elevation_deg=30.,
                     distance=2., window=1.9, front_axis='-Y', up_axis='+Z',
                     pixel_center=.5, units='normalized_q', adaptive_framing=False)
LIGHTS = [([1., -2., 3.], 200.), ([-2., -1., 1.], 100.), ([1., 2., 2.], 100.)]


def transform_points(points, matrix):
    matrix = np.asarray(matrix, np.float64)
    return np.asarray(points, np.float64) @ matrix[:3, :3].T + matrix[:3, 3]


def normalization(vertices):
    v = np.asarray(vertices, np.float64)
    if v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all():
        raise ValueError('Expected nonempty finite full geometry')
    bounds = np.stack([v.min(0), v.max(0)])
    center = bounds.mean(0)
    extent = float(np.ptp(bounds, axis=0).max())
    if extent <= 1e-10:
        raise ValueError('Degenerate full-geometry extent')
    old_from_q = np.eye(4)
    old_from_q[:3, :3] *= extent
    old_from_q[:3, 3] = center
    return old_from_q, bounds


def similarity_parts(matrix, tolerance=2e-5):
    m = np.asarray(matrix, np.float64)
    if m.shape != (4, 4) or not np.isfinite(m).all() or not np.allclose(m[3], [0, 0, 0, 1]):
        raise ValueError('Invalid affine placement')
    singular = np.linalg.svd(m[:3, :3], compute_uv=False)
    scale = float(singular[0])
    if scale <= 0 or np.max(np.abs(singular / scale - 1)) > tolerance:
        raise ValueError(f'Nonuniform scale/shear cannot be represented by scalar layout: {singular}')
    rotation = m[:3, :3] / scale
    if np.linalg.det(rotation) <= 0 or not np.allclose(rotation.T @ rotation, np.eye(3), atol=2*tolerance):
        raise ValueError('Placement must contain a proper rotation')
    return m[:3, 3].copy(), scale, rotation


def layout_matrix(layout):
    v = np.asarray(layout, np.float64)
    if v.shape != (10,) or not np.isfinite(v).all() or v[3] <= 0:
        raise ValueError('Invalid scalar-scale layout')
    rotation = np.stack([v[4:7], v[7:10], np.cross(v[4:7], v[7:10])], axis=1)
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = v[3] * rotation, v[:3]
    similarity_parts(m)
    return m


def convert_layout(layout, old_from_q):
    t, s, r = similarity_parts(layout_matrix(layout) @ old_from_q)
    return np.r_[t, s, r[:, 0], r[:, 1]].astype(np.asarray(layout).dtype)


def cameras():
    views = []
    pitch = np.deg2rad(CAMERA_POLICY['elevation_deg'])
    for angle in CAMERA_POLICY['azimuths_deg']:
        yaw = np.deg2rad(angle)
        eye = CAMERA_POLICY['distance'] * np.array(
            [np.sin(yaw)*np.cos(pitch), -np.cos(yaw)*np.cos(pitch), np.sin(pitch)])
        forward = -eye / np.linalg.norm(eye)
        right = np.cross(forward, [0., 0., 1.]); right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        cv = np.eye(4); cv[:3, :3] = np.stack([right, down, forward], axis=1)
        cv[:3, 3] = eye
        views.append(cv)
    return np.stack(views)


def pixel_rays(camera, resolution=64):
    y, x = np.mgrid[:resolution, :resolution]
    local = np.stack([(x+.5-resolution/2)*CAMERA_POLICY['window']/resolution,
                      (y+.5-resolution/2)*CAMERA_POLICY['window']/resolution,
                      np.zeros_like(x)], axis=-1)
    origins = transform_points(local.reshape(-1, 3), camera)
    directions = np.broadcast_to(camera[:3, 2], origins.shape).copy()
    return origins, directions


def validate_rasters(xyz, depth, valid, resolution=64):
    if resolution not in (64, 128, 256):
        raise ValueError('Unsupported canonical raster resolution')
    if xyz.shape != (3, resolution, resolution, 3) or depth.shape != (3, resolution, resolution) or valid.shape != depth.shape:
        raise ValueError(f'Unexpected canonical{resolution} raster shape')
    if xyz.dtype != np.float32 or depth.dtype != np.float32 or valid.dtype != np.bool_:
        raise ValueError('XYZ/depth must be float32 and valid must be bool')
    if not np.isfinite(xyz).all() or not np.isfinite(depth).all():
        raise ValueError('Nonfinite canonical64 geometry')
    if np.any(xyz[~valid]) or np.any(depth[~valid]) or np.any(depth[valid] <= 0):
        raise ValueError('Invalid background or depth')
    if valid.any() and np.abs(xyz[valid]).max() > .50005:
        raise ValueError('XYZ exceeds the full-geometry normalized bounding box')
    errors = []
    for i, cam in enumerate(cameras()):
        origins, directions = pixel_rays(cam, resolution)
        expected = origins.reshape(resolution, resolution, 3) + depth[i, ..., None]*directions.reshape(resolution, resolution, 3)
        errors.append(float(np.abs(expected[valid[i]]-xyz[i][valid[i]]).max()) if valid[i].any() else 0.)
    if max(errors) > 2e-6:
        raise ValueError(f'XYZ is not an intersection of the pixel-center orthographic ray: {errors}')
    return dict(ray_intersection_max_error=max(errors), valid_pixels=valid.sum((1, 2)).tolist(),
                xyz_abs_max=float(np.abs(xyz).max()))


def render_policy(resolution=64, background='black', surface_repair=False):
    if resolution not in (64, 128, 256) or background not in ('black', 'white'):
        raise ValueError('Unsupported render policy')
    return dict(schema=f'canonical{resolution}_rgb_white_xyz_v'+('2' if background=='white' else '1'),
                camera=dict(CAMERA_POLICY, resolution=resolution), background=background,
                rgb_background=[255,255,255] if background=='white' else [0,0,0],
                alpha_composite='straight_display_rgb_over_background',
                surface_repair='coincident_front_back_shader_v1' if surface_repair else None,
                white_emission_strength=0. if background=='white' else .15)
