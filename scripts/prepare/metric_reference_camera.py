import itertools
import math
import numpy as np

ANGLES = (20., 140., 260.)
VIEW_NAMES = ('orbit_020', 'orbit_140', 'orbit_260')
POLICY_VERSION = 'metric_orbit_20261008_v2'


def camera_axes(eye, target):
    def normalize(v):
        return v / (np.linalg.norm(v) + 1e-8)
    forward = normalize(np.asarray(target) - eye)
    right = normalize(np.cross(forward, [0., 0., 1.]))
    up = normalize(np.cross(right, forward))
    return np.stack([right, up, forward], axis=1)


def plan_cameras(bounds, info, resolution):
    bounds = np.asarray(bounds, dtype=float)
    target = bounds.mean(0)
    dims = bounds[1] - bounds[0]
    radius = max(
        .45 if info['support_height_m'] else 1.10,
        float(np.linalg.norm(dims[:2])) / 2 + (.30 if info['support_height_m'] else .55),
    )
    max_pitch = 45. if info['support_height_m'] else 35.
    radius = max(radius, max(0., info['eye_height_m'] - target[2]) / math.tan(math.radians(max_pitch)))
    corners = np.array(list(itertools.product(*zip(bounds[0], bounds[1]))))
    tan_max, margin = math.tan(math.radians(50.) / 2), .80
    for _ in range(200):
        eyes = [
            np.array([
                radius * math.sin(math.radians(a)),
                -radius * math.cos(math.radians(a)),
                info['eye_height_m'],
            ])
            for a in ANGLES
        ]
        bases = [camera_axes(eye, target) for eye in eyes]
        projected = [(corners - eye) @ basis for eye, basis in zip(eyes, bases)]
        if min(p[:, 2].min() for p in projected) > .01:
            need = max(np.max(np.abs(p[:, :2]) / p[:, 2:]) for p in projected) / margin
            if need <= tan_max:
                break
        radius *= 1.035
    else:
        raise ValueError('Could not fit metric object in perspective frustum')
    if not np.isfinite(need) or need <= 0:
        raise ValueError('Degenerate camera bounds')
    fov, focal = math.degrees(2 * math.atan(need)), resolution / (2 * need)
    cameras = []
    for angle, eye, basis in zip(ANGLES, eyes, bases):
        c2w = np.eye(4)
        c2w[:3, :3] = basis @ np.diag([1., -1., 1.])
        c2w[:3, 3] = eye
        cameras.append(dict(
            azimuth_from_front_deg=angle,
            eye_xyz_m=eye.tolist(),
            target_xyz_m=target.tolist(),
            radius_m=radius,
            pitch_down_deg=math.degrees(math.atan2(eye[2] - target[2], radius)),
            effective_fov_deg=fov,
            uncropped_fov_deg=50.,
            max_downward_pitch_deg=max_pitch,
            central_crop_fraction=need / tan_max,
            camera_to_world_opencv=c2w.tolist(),
            K=[[focal, 0., resolution / 2], [0., focal, resolution / 2], [0., 0., 1.]],
        ))
    return cameras
