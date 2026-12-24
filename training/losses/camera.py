import torch
from torch.nn import functional as F

from album.model.utils.transform import mat_to_quat, quat_to_mat


def quaternion_product(a, b):
    av, aw = a[..., :3], a[..., 3:]
    bv, bw = b[..., :3], b[..., 3:]
    return torch.cat((aw * bv + bw * av + torch.cross(av, bv, dim=-1),
                      aw * bw - (av * bv).sum(-1, keepdim=True)), -1)


def relative_camera_values(centers, quaternions, pairs):
    first, second = pairs
    q = F.normalize(quaternions, dim=-1, eps=1e-8)
    inverse = q[:, first] * q.new_tensor([-1., -1., -1., 1.])
    relative_q = quaternion_product(inverse, q[:, second])
    delta = centers[:, second] - centers[:, first]
    relative_t = (quat_to_mat(inverse) @ delta[..., None]).squeeze(-1)
    baseline = delta.square().sum(-1).mean(-1).clamp_min(1e-12).sqrt()
    return relative_q, relative_t / baseline.clamp_min(1e-4)[:, None, None], baseline


def compute_camera_loss(predictions, batch, *, rotation_weight=1.,
                        translation_weight=1., fov_weight=1., **unused):
    pose = predictions.get('camera_pose_encoding')
    if pose is None:
        raise ValueError('Camera loss requires the DA3 camera decoder forward')
    if 'camera_w2c' not in batch or 'camera_intrinsics' not in batch:
        raise ValueError('Camera loss requires calibrated targets, including frozen validation panels')
    with torch.autocast(device_type=pose.device.type, enabled=False):
        pose = pose.float()
        w2c = batch['camera_w2c'].detach().float()
        intrinsics = batch['camera_intrinsics'].detach().float()
        if pose.ndim != 3 or pose.shape[-1] != 9 or w2c.shape != (*pose.shape[:2], 4, 4):
            raise ValueError('Expected pose B,V,9 and OpenCV camera_w2c B,V,4,4')
        if not torch.isfinite(w2c).all() or not torch.isfinite(intrinsics).all():
            raise ValueError('Nonfinite camera target')
        views = pose.shape[1]
        if views < 2:
            raise ValueError('Relative camera supervision requires at least two views')
        gt_rotation = w2c[..., :3, :3].transpose(-1, -2)
        gt_centers = -(gt_rotation @ w2c[..., :3, 3:4]).squeeze(-1)
        gt_quaternions = mat_to_quat(gt_rotation)
        pairs = (~torch.eye(views, device=pose.device, dtype=torch.bool)).nonzero().unbind(-1)
        pred_q, pred_t, _ = relative_camera_values(pose[..., :3], pose[..., 3:7], pairs)
        gt_q, gt_t, gt_baseline = relative_camera_values(gt_centers, gt_quaternions, pairs)
        rotation = torch.minimum((pred_q - gt_q).abs().mean(-1),
                                 (pred_q + gt_q).abs().mean(-1)).mean(-1)
        translation = (pred_t - gt_t).abs().mean(dim=(-1, -2))
        translation = torch.where(gt_baseline > 1e-4, translation, translation * 0.)
        height, width = batch['images'].shape[-2:]
        if not (intrinsics[..., (0, 1), (0, 1)] > 0).all():
            raise ValueError('Camera focal lengths must be positive')
        target_fov = torch.stack((2 * torch.atan((height / 2) / intrinsics[..., 1, 1]),
                                  2 * torch.atan((width / 2) / intrinsics[..., 0, 0])), -1)
        fov = (pose[..., 7:9] - target_fov).abs().mean(dim=(-1, -2))
        per_scene = rotation_weight * rotation + translation_weight * translation + fov_weight * fov
        total = per_scene.mean()
        if not torch.isfinite(total):
            raise FloatingPointError('Nonfinite camera supervision')
    return {'loss_camera': total, 'loss_camera_rotation': rotation.mean().detach(),
            'loss_camera_translation': translation.mean().detach(),
            'loss_camera_fov': fov.mean().detach(), '_camera_loss_per_scene': per_scene.detach()}
