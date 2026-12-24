import torch

from .transform import quat_to_mat


def relative_click_pose(camera_pose, prompt_views):
    translation = camera_pose[..., :3]
    quaternion = camera_pose[..., 3:7]
    identity_quaternion = quaternion.new_tensor([0., 0., 0., 1.])
    quaternion = torch.where(quaternion.norm(dim=-1, keepdim=True) > 1e-6,
                             quaternion, identity_quaternion)
    rotation = quat_to_mat(quaternion)
    world_to_anchor = rotation[:, :1].transpose(-1, -2)
    relative_rotation = world_to_anchor @ rotation
    relative_translation = (world_to_anchor @
        (translation - translation[:, :1]).unsqueeze(-1)).squeeze(-1)
    relative_translation = relative_translation / (1 + relative_translation.norm(dim=-1, keepdim=True))
    identity = torch.eye(3, device=rotation.device, dtype=rotation.dtype)
    context = torch.cat(((relative_rotation - identity).flatten(-2), relative_translation), dim=-1)
    rows = torch.arange(len(context), device=context.device)[:, None]
    return context[rows, prompt_views].masked_fill(prompt_views[..., None] == 0, 0.)
