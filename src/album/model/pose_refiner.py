from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from .attention_blocks import QueryMemoryDecoder


def rotation_from_6d(value: torch.Tensor) -> torch.Tensor:
    first = F.normalize(value[..., :3], dim=-1)
    second = value[..., 3:] - (first * value[..., 3:]).sum(-1, keepdim=True) * first
    second = F.normalize(second, dim=-1)
    return torch.stack((first, second, torch.cross(first, second, dim=-1)), dim=-1)


def rotation_to_6d(value: torch.Tensor) -> torch.Tensor:
    return torch.cat((value[..., :, 0], value[..., :, 1]), dim=-1)


def bounded_rotation(raw: torch.Tensor, max_radians: float) -> torch.Tensor:
    vector = raw.float()
    vector = vector * (max_radians / (1 + vector.norm(dim=-1, keepdim=True)))
    angle = vector.norm(dim=-1)
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(*x.shape, 3, 3)
    identity = torch.eye(3, device=raw.device, dtype=vector.dtype)
    return (identity + torch.sinc(angle / math.pi)[..., None, None] * skew
            + .5 * torch.sinc(angle / (2 * math.pi))[..., None, None].square() * (skew @ skew))


class ALBUMPoseRefiner(nn.Module):
    def __init__(self, input_dim: int, num_candidates: int = 12, width: int = 256,
                 layers: int = 2, heads: int = 8, tokens_per_candidate: int = 4,
                 max_refine_degrees: float = 20.) -> None:
        super().__init__()
        if num_candidates < 2 or tokens_per_candidate < 1 or layers < 1:
            raise ValueError('Pose search requires >=2 candidates and positive token/layer counts')
        if not 0 < max_refine_degrees < 180:
            raise ValueError('max_refine_degrees must lie in (0, 180)')
        self.num_candidates = int(num_candidates)
        self.tokens_per_candidate = int(tokens_per_candidate)
        self.max_refine_radians = math.radians(max_refine_degrees)
        angles = torch.arange(num_candidates, dtype=torch.float32) * (2 * math.pi / num_candidates)
        yaw = torch.eye(3).repeat(num_candidates, 1, 1)
        yaw[:, 0, 0] = yaw[:, 1, 1] = angles.cos()
        yaw[:, 1, 0], yaw[:, 0, 1] = angles.sin(), -angles.sin()
        self.register_buffer('yaw_rotations', yaw)
        self.scene_projection = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, width))
        self.asset_projection = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, width))
        self.context_projection = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, width))
        self.pose_embedding = nn.Sequential(nn.Linear(10, width), nn.GELU(), nn.Linear(width, width))
        self.query_roles = nn.Parameter(torch.randn(tokens_per_candidate, width) * .02)
        decoder_args = dict(n_ctx=num_candidates * tokens_per_candidate, width=width,
                            layers=layers, heads=heads)
        self.refiner = QueryMemoryDecoder(**decoder_args)
        self.ranker = QueryMemoryDecoder(**decoder_args)
        self.delta_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))
        self.score_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        nn.init.normal_(self.delta_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.delta_head[-1].bias)

    def _queries(self, layouts: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        pose = torch.cat((layouts[..., :3], layouts[..., 3:4].clamp_min(1e-6).log(),
                          layouts[..., 4:]), dim=-1)
        query = self.pose_embedding(pose) + context[:, None]
        return (query[:, :, None] + self.query_roles).flatten(1, 2)

    def forward(self, base_layout: torch.Tensor, scene_memory: torch.Tensor,
                asset_tokens: torch.Tensor, match_context: torch.Tensor, asset_valid: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        batch, instances = base_layout.shape[:2]
        k, t = self.num_candidates, self.tokens_per_candidate
        base = base_layout.reshape(-1, 10)
        memory = self.scene_projection(scene_memory)
        if asset_tokens.shape[1]:
            memory = torch.cat((memory, self.asset_projection(asset_tokens)), dim=1)
        memory_bias=None
        if asset_valid is not None:
            valid=torch.cat((torch.ones(memory.shape[0],scene_memory.shape[1],device=memory.device,dtype=torch.bool),asset_valid),1)
            memory_bias=valid[:,None,None,:]
        context = self.context_projection(match_context.reshape(batch * instances, -1, match_context.shape[-1])).mean(1)
        with torch.autocast(device_type=base.device.type, enabled=False):
            rotations = rotation_from_6d(base[..., 4:].float())[:, None] @ self.yaw_rotations.float()
            common = base[:, None, :4].float().expand(-1, k, -1)
            initial = torch.cat((common, rotation_to_6d(rotations)), dim=-1)
        features = self.refiner(self._queries(initial, context), memory, attention_bias=memory_bias)
        features = features.reshape(batch * instances, k, t, -1).mean(2)
        delta = self.delta_head(features)
        with torch.autocast(device_type=base.device.type, enabled=False):
            refined_rotations = bounded_rotation(delta, self.max_refine_radians) @ rotations
            candidates = torch.cat((common, rotation_to_6d(refined_rotations)), dim=-1)
        evidence = self.ranker(self._queries(candidates.detach(), context), memory, attention_bias=memory_bias)
        with torch.autocast(device_type=base.device.type, enabled=False):
            pooled = evidence.float().reshape(batch * instances, k, t, -1).mean(2)
            scores = self.score_head(pooled).squeeze(-1)
            scores = scores - scores.mean(dim=-1, keepdim=True)
        selected = scores.argmax(dim=-1)
        layout = candidates.gather(1, selected[:, None, None].expand(-1, 1, 10)).squeeze(1)
        return dict(layout=layout.reshape(batch, instances, 10), layout_base=base_layout,
                    layout_candidates_initial=initial.reshape(batch, instances, k, 10),
                    layout_candidates=candidates.reshape(batch, instances, k, 10),
                    pose_scores=scores.reshape(batch, instances, k),
                    pose_selected_index=selected.reshape(batch, instances))
