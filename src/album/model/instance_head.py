from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from album.model.attention_blocks import (
    QueryMemoryDecoder,
)
from album.model.shape_projection import ProjectionConditioningMixin
from album.model.bank_routing import ReferenceBankRouter


def _inverse_softplus(value: float) -> float:
    if value > 20:
        return value
    return math.log(math.expm1(value))


def _float_tuple(
    value: Sequence[float] | torch.Tensor | None,
    default: tuple[float, ...],
) -> tuple[float, ...]:
    if value is None:
        return default
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().flatten().tolist()
    return tuple(float(item) for item in value)


class RandomFourierPositionEmbedding(nn.Module):

    def __init__(self, width: int) -> None:
        super().__init__()
        self.register_buffer("gaussian_matrix", torch.randn(2, width // 2))

    def encode(self, coords_01: torch.Tensor) -> torch.Tensor:
        projected = (2.0 * coords_01.float() - 1.0) @ self.gaussian_matrix
        projected = 2.0 * torch.pi * projected
        return torch.cat([projected.sin(), projected.cos()], dim=-1)

    def dense(self, height: int, width: int) -> torch.Tensor:
        y = (torch.arange(height, device=self.gaussian_matrix.device) + 0.5) / height
        x = (torch.arange(width, device=self.gaussian_matrix.device) + 0.5) / width
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        return self.encode(torch.stack([grid_x, grid_y], dim=-1))


def sample_click_features(patches: torch.Tensor, points_01: torch.Tensor) -> torch.Tensor:
    if patches.ndim != 3 or points_01.ndim != 3 or points_01.shape[-1] != 2:
        raise ValueError('Click sampling expects (B,P,D) patches and (B,I,2) coordinates')
    batch, count, width = patches.shape
    side = math.isqrt(count)
    if side * side != count or points_01.shape[0] != batch:
        raise ValueError('Click sampling needs an aligned square patch grid')
    grid = (2 * points_01.float() - 1).unsqueeze(2)
    features = patches.transpose(1, 2).reshape(batch, width, side, side)
    sampled = F.grid_sample(features.float(), grid, mode='bilinear',
                            padding_mode='border', align_corners=False)
    return sampled.squeeze(-1).transpose(1, 2).to(patches.dtype)


class ALBUMInstanceHead(ProjectionConditioningMixin, nn.Module):

    def __init__(
        self,
        in_dim: int,
        n_codes: int,
        cls_reference_bank_path: str | None = None,
        cls_reference_feature_dim: int | None = None,
        n_layout_tokens: int = 10,
        n_cls_tokens: int = 8,
        layer_dim: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        cls_sam_num_views: int = 4,
        cls_sam_attention_downsample_rate: int = 2,
        cls_point_crop_scale_count: int = 3,
        classification_candidate_count: int = 200,
        reference_tokens_per_candidate: int = 1,
        cls_scene_attention: bool = False,
        reference_matching_mode: str = "alternating",
        reference_memory_mode: str = "pooled_object",
        reference_scoring_mode: str = "relation",
        reference_image_input: bool = False,
        reference_pooling: str = 'average',
        reference_view_encoding: str = 'learned',
        reference_grid_side: int = 4,
        reference_pair_layers: int = 2,
        reference_iterative_matching: bool | None = None,
        reference_pair_chunk_size: int = 0,
        reference_pair_checkpointing: bool = False,
        reference_alignment: bool = False,
        reference_alignment_dim: int = 128,
        reference_alignment_temperature: float = 0.07,
        layout_conditioning_mode: str = 'xy_cls',
        layout_memory_mode: str = 'scene',
        anchor_relative_click_pose: bool = False,
        layout_gradient_checkpointing: bool = False,
        layout_scale_min: float = 1e-6,
        layout_scale_max: float | None = None,
        layout_scale_init: float = 1.0,
        layout_center_init: Sequence[float] | None = None,
        layout_rot6d_init: Sequence[float] | None = None,
        layout_head_init_std: float = 1e-4,
        layout_shape_projection_path: str | None = None,
        layout_projection_enabled: bool = True,
        layout_query_protocol: str = 'legacy_match_v1',
        canonical_layout_asset_conditioning: str = 'predicted_v1',
        canonical_layout_cache: str | None = None,
        layout_shape_projection_res: int = 256,
        layout_shape_projection_patch: int = 16,
        layout_shape_projection_encoder_layers: int = 4,
        instance_feature_index: int = 0,
        samv: Mapping | None = None,
        pose_search: Mapping | None = None,
        mask_query: Mapping | None = None,
        reference_matcher_architecture: str = 'legacy',
    ) -> None:
        super().__init__()
        from album.model.reference_bank import (
            ALBUMReferenceCandidateHead,
            ReferenceFeatureBank,
        )

        self.reference_matching_mode = str(reference_matching_mode)
        if reference_matcher_architecture not in ('legacy', 'decoder49'):
            raise ValueError(f'Unknown reference matcher architecture: {reference_matcher_architecture}')
        if reference_matcher_architecture == 'decoder49' and self.reference_matching_mode != 'pairwise_rgb':
            raise ValueError('decoder49 requires the pairwise_rgb matching path')
        self.instance_feature_index = int(instance_feature_index)
        if samv is not None and (layout_conditioning_mode != 'click_match'
                                or cls_point_crop_scale_count or self.instance_feature_index != -1):
            raise ValueError('SAM-V requires click_match, no crops and last-layer features (index=-1)')
        if layout_conditioning_mode not in ('xy_cls', 'click_match'):
            raise ValueError(f'Unknown layout conditioning mode: {layout_conditioning_mode}')
        self.layout_conditioning_mode = layout_conditioning_mode
        self.use_match_for_layout = layout_conditioning_mode == 'click_match'
        if layout_memory_mode not in ('scene', 'shared_instance'):
            raise ValueError(f'Unknown layout memory mode: {layout_memory_mode}')
        self.layout_memory_mode = layout_memory_mode
        self.shared_instance_memory = layout_memory_mode == 'shared_instance'
        if self.shared_instance_memory and (samv is None or not self.use_match_for_layout):
            raise ValueError('Shared instance memory requires SAM-V click_match layout')
        if self.shared_instance_memory and float(samv.get('mask_bias_strength', .5)) != 0:
            raise ValueError('Shared instance memory requires mask_bias_strength=0 (no attention bias)')
        if mask_query is not None and mask_query.get('enabled', True) and not self.shared_instance_memory:
            raise ValueError('Mask-query requires the SAM-V shared_instance memory path')
        if self.use_match_for_layout and (
            self.reference_matching_mode != 'pairwise_rgb'
            or reference_memory_mode != 'full_scene_click'
            or reference_scoring_mode != 'attention'
            or reference_alignment
        ):
            raise ValueError('click_match layout requires full_scene_click attention without alignment')
        if reference_scoring_mode not in ('relation', 'attention'):
            raise ValueError(f'Unknown reference scoring mode: {reference_scoring_mode}')
        if reference_scoring_mode == 'attention' and self.reference_matching_mode != 'pairwise_rgb':
            raise ValueError('Attention scoring requires pairwise_rgb')
        if reference_memory_mode not in ('pooled_object', 'full_scene_xy', 'crop_only_xy', 'anchor_view_xy', 'full_scene_click'):
            raise ValueError(f'Unknown reference memory mode: {reference_memory_mode}')
        if reference_memory_mode != 'pooled_object' and self.reference_matching_mode != 'pairwise_rgb':
            raise ValueError('Direct XY-conditioned reference memory requires pairwise_rgb')
        if reference_image_input and self.reference_matching_mode != 'pairwise_rgb':
            raise ValueError('Online RGB references require pairwise_rgb')
        if reference_pooling != 'average' and not reference_image_input:
            raise ValueError('Learned reference pooling requires online RGB encoding')
        if reference_view_encoding != 'learned' and not reference_image_input:
            raise ValueError('Direction encoding requires native RGB camera metadata')
        self.reference_alignment = bool(reference_alignment)
        if self.reference_alignment and self.reference_matching_mode != 'pairwise_rgb':
            raise ValueError('Pre-interaction alignment requires pairwise_rgb')
        if self.reference_matching_mode not in ("alternating", "local_correlation", "pairwise_rgb"):
            raise ValueError(f"Unknown reference matching mode: {reference_matching_mode}")
        if cls_point_crop_scale_count < 0 or (cls_point_crop_scale_count == 0 and (
            self.reference_matching_mode != 'pairwise_rgb'
            or reference_memory_mode not in ('full_scene_xy', 'anchor_view_xy', 'full_scene_click') or reference_alignment
        )):
            raise ValueError('Zero crops requires full_scene_xy pairwise matching without alignment')
        self.reference_bank_options = (
            dict(views=None if reference_image_input else ("front", "top", "right"),
                 spatial_grid=reference_grid_side)
            if self.reference_matching_mode == "pairwise_rgb" else {}
        )
        if reference_image_input:
            from .reference_encoder import ReferenceImageBank
            ReferenceFeatureBank = ReferenceImageBank
        self.reference_bank = (
            (ReferenceBankRouter(cls_reference_bank_path, image_input=reference_image_input, **self.reference_bank_options)
             if isinstance(cls_reference_bank_path, Mapping)
             else ReferenceFeatureBank(cls_reference_bank_path, **self.reference_bank_options))
            if cls_reference_bank_path
            else None
        )
        reference_dim = (
            self.reference_bank.dim
            if self.reference_bank is not None
            else cls_reference_feature_dim
        )
        if reference_dim is None:
            raise ValueError("A reference bank or reference feature dimension is required")

        if self.reference_matching_mode == "pairwise_rgb":
            from album.model.unified_matcher import ALBUMUnifiedMatcher
            self.reference_candidates = ALBUMUnifiedMatcher(
                int(reference_dim), layer_dim, n_layers, n_heads,
                cls_sam_attention_downsample_rate, classification_candidate_count,
                crop_scales=cls_point_crop_scale_count, grid_side=reference_grid_side,
                pair_layers=reference_pair_layers, chunk_size=reference_pair_chunk_size,
                gradient_checkpointing=reference_pair_checkpointing,
                alignment=self.reference_alignment, alignment_dim=reference_alignment_dim,
                alignment_temperature=reference_alignment_temperature,
                memory_mode=reference_memory_mode,
                scoring_mode=reference_scoring_mode,
                reference_pooling=reference_pooling, view_encoding=reference_view_encoding,
                use_match_for_layout=self.use_match_for_layout,
                iterative_matching=((samv is not None and reference_matcher_architecture == 'legacy')
                                    if reference_iterative_matching is None
                                    else reference_iterative_matching),
                mask_query=mask_query,
                matcher_architecture=reference_matcher_architecture,
            )
        elif self.reference_matching_mode == "local_correlation":
            from album.model.local_reference_matcher import LocalReferenceMatcher
            self.reference_candidates = LocalReferenceMatcher(
                int(reference_dim), layer_dim, n_layers, n_heads,
                cls_sam_attention_downsample_rate, classification_candidate_count,
                crop_scales=cls_point_crop_scale_count,
            )
        else:
            self.reference_candidates = ALBUMReferenceCandidateHead(
                int(reference_dim),
                layer_dim,
                n_layers,
                n_heads,
                cls_sam_attention_downsample_rate,
                classification_candidate_count,
                reference_tokens_per_candidate,
                cls_scene_attention,
            )

        self.n_layout_tokens = int(n_layout_tokens)
        self.n_cls_tokens = 0 if self.use_match_for_layout else int(n_cls_tokens)
        if not self.use_match_for_layout and self.n_cls_tokens < 1:
            raise ValueError("n_cls_tokens must be positive")
        self.cls_point_crop_scale_count = int(cls_point_crop_scale_count)
        self.layout_gradient_checkpointing = bool(layout_gradient_checkpointing)
        self.layout_grad_enabled = True
        self.layout_scale_min = float(layout_scale_min)
        self.layout_scale_max = (
            None if layout_scale_max is None else float(layout_scale_max)
        )
        self.layout_scale_init = float(layout_scale_init)
        self.layout_head_init_std = float(layout_head_init_std)
        self.layout_center_init = _float_tuple(
            layout_center_init,
            (0.0, 0.0, 0.0),
        )
        self.layout_rot6d_init = _float_tuple(
            layout_rot6d_init,
            (1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
        )

        if not self.use_match_for_layout:
            self.cls_query_tokens = nn.Parameter(
                torch.randn(1, self.n_cls_tokens, layer_dim)
            )
        self.layout_query_tokens = nn.Parameter(
            torch.randn(1, n_layout_tokens, layer_dim)
        )
        self.input_proj = nn.Linear(in_dim, layer_dim)
        self.norm = nn.LayerNorm(layer_dim)
        if self.shared_instance_memory:
            self.input_proj.requires_grad_(False)
            self.norm.requires_grad_(False)
        if anchor_relative_click_pose and not self.shared_instance_memory:
            raise ValueError('Anchor-relative clicks require shared SAM-V instance memory')
        self.layout_click_pose = nn.Linear(12, layer_dim, bias=False) if anchor_relative_click_pose else None
        if self.layout_click_pose is not None:
            nn.init.zeros_(self.layout_click_pose.weight)
        self.samv_instance = None
        if samv is not None:
            from .multiview_encoder import ALBUMMultiviewEncoder
            self.samv_instance = ALBUMMultiviewEncoder(in_dim, layer_dim, **dict(samv))

        if not self.use_match_for_layout:
            self.cls_sam_position_pe = RandomFourierPositionEmbedding(layer_dim)
            self.cls_sam_positive_point_embed = nn.Embedding(1, layer_dim)
            self.cls_sam_view_embed = nn.Embedding(cls_sam_num_views, layer_dim)
            self.cls_sam_camera_token_embed = nn.Embedding(1, layer_dim)
        self.cls_point_crop_scale_embed = None
        if cls_point_crop_scale_count:
            self.cls_point_crop_scale_embed = nn.Embedding(cls_point_crop_scale_count, layer_dim)
            if self.use_match_for_layout:
                nn.init.zeros_(self.cls_point_crop_scale_embed.weight)
            else:
                nn.init.normal_(self.cls_point_crop_scale_embed.weight, std=layer_dim**-0.5)
        self.layout_decoder = QueryMemoryDecoder(
            n_ctx=n_layout_tokens,
            width=layer_dim,
            layers=n_layers,
            heads=n_heads,
            qkv_bias=True,
            qk_norm=False,
            drop_path_rate=0.0,
        )

        self.layout_head = nn.Linear(layer_dim, 10)
        self._init_layout_head()
        if layout_query_protocol not in ('legacy_match_v1','canonical_rgb_xyz_direction_vit3_v1'):
            raise ValueError('Unknown layout query protocol')
        self.layout_query_protocol=layout_query_protocol
        if canonical_layout_asset_conditioning not in ('predicted_v1','gt_train_predicted_eval_v1'):
            raise ValueError('Unknown canonical layout asset-conditioning protocol')
        self.canonical_layout_asset_conditioning=canonical_layout_asset_conditioning
        self.canonical_layout_cache=canonical_layout_cache
        if layout_query_protocol!='legacy_match_v1' and (not self.shared_instance_memory or self.n_layout_tokens!=10):
            raise ValueError('Canonical layout requires full shared scene memory and ten task queries')
        self.layout_projection_enabled = bool(layout_projection_enabled)
        self._init_projection_conditioning(
            n_codes=n_codes,
            layer_dim=layer_dim,
            n_heads=n_heads,
            projection_path=layout_shape_projection_path,
            projection_res=layout_shape_projection_res,
            projection_patch=layout_shape_projection_patch,
            projection_encoder_layers=layout_shape_projection_encoder_layers,
        )
        self.pose_search = None
        if pose_search is not None:
            if self.layout_memory_mode != 'shared_instance':
                raise ValueError('Pose search requires the SAMV shared_instance memory path')
            from .pose_refiner import ALBUMPoseRefiner
            self.pose_search = ALBUMPoseRefiner(input_dim=layer_dim, **dict(pose_search))
            if not self.layout_projection_enabled:
                self.pose_search.asset_projection.requires_grad_(False)

    def _project(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.norm(self.input_proj(tokens))

    def _prompt_tokens(
        self,
        prompt_points_01: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return (
            self.cls_sam_position_pe.encode(prompt_points_01)
            + self.cls_sam_view_embed.weight[0].float()
            + self.cls_sam_positive_point_embed.weight[0].float()
        ).to(dtype=dtype)

    def _scene_position_encoding(
        self,
        *,
        batch_size: int,
        n_instances: int,
        n_views: int,
        patch_side: int,
        has_camera_tokens: bool,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        dense_xy = self.cls_sam_position_pe.dense(patch_side, patch_side).reshape(
            1,
            patch_side * patch_side,
            -1,
        )
        view_pe = self.cls_sam_view_embed.weight[:n_views].float().unsqueeze(1)
        patch_pe = (dense_xy + view_pe).reshape(
            1,
            n_views * patch_side * patch_side,
            -1,
        )
        if has_camera_tokens:
            camera_pe = (
                view_pe.squeeze(1)
                + self.cls_sam_camera_token_embed.weight[0].float()
            ).unsqueeze(0)
            patch_pe = torch.cat([patch_pe, camera_pe], dim=1)
        return patch_pe.to(dtype=dtype).expand(
            batch_size * n_instances,
            -1,
            -1,
        )

    def _point_crop_memory(
        self,
        point_crop_feats,
        point_crop_windows: torch.Tensor,
        *,
        batch_size: int,
        n_instances: int,
        feature_dim: int,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        crop_patches = point_crop_feats[0][0]
        crop_batch, _, crop_patch_count, crop_feature_dim = crop_patches.shape
        n_scales = self.cls_point_crop_scale_count
        expected_batch = batch_size * n_instances * n_scales
        if crop_batch != expected_batch or crop_feature_dim != feature_dim:
            raise ValueError("Point-crop features do not match the scene batch")

        crop_memory = self._project(crop_patches.reshape(crop_batch, -1, feature_dim))
        crop_memory = crop_memory.reshape(
            batch_size * n_instances,
            n_scales * crop_patch_count,
            -1,
        )

        if self.use_match_for_layout:
            scale_pe = self.cls_point_crop_scale_embed.weight[:, None].expand(
                n_scales, crop_patch_count, -1).reshape(1, n_scales * crop_patch_count, -1)
            return crop_memory.to(dtype=dtype), scale_pe.to(dtype=dtype).expand_as(crop_memory)

        patch_side = math.isqrt(crop_patch_count)
        offsets = (
            2.0
            * (torch.arange(patch_side, device=crop_memory.device) + 0.5)
            / patch_side
            - 1.0
        ).float()
        grid_y, grid_x = torch.meshgrid(offsets, offsets, indexing="ij")
        windows = point_crop_windows.float()
        centre_x = windows[..., 0].reshape(-1, 1)
        centre_y = windows[..., 1].reshape(-1, 1)
        half_x = windows[..., 2].reshape(-1, 1)
        half_y = windows[..., 3].reshape(-1, 1)
        crop_xy = torch.stack(
            [
                centre_x + grid_x.reshape(1, -1) * half_x,
                centre_y + grid_y.reshape(1, -1) * half_y,
            ],
            dim=-1,
        )
        crop_pe = self.cls_sam_position_pe.encode(crop_xy)
        crop_pe = crop_pe + self.cls_point_crop_scale_embed.weight.float().repeat(
            batch_size * n_instances,
            1,
        ).unsqueeze(1)
        crop_pe = crop_pe.reshape_as(crop_memory).to(dtype=dtype)
        return crop_memory.to(dtype=dtype), crop_pe

    def _layout_scale_raw_init(self) -> float:
        if self.layout_scale_max is None:
            return _inverse_softplus(self.layout_scale_init - self.layout_scale_min)
        unit = (self.layout_scale_init - self.layout_scale_min) / (
            self.layout_scale_max - self.layout_scale_min
        )
        return math.log(unit / (1.0 - unit))

    def _decode_layout_scale(self, raw_scale: torch.Tensor) -> torch.Tensor:
        if self.layout_scale_max is None:
            return F.softplus(raw_scale) + self.layout_scale_min
        return self.layout_scale_min + (
            self.layout_scale_max - self.layout_scale_min
        ) * torch.sigmoid(raw_scale)

    def _init_layout_head(self) -> None:
        if self.layout_head_init_std == 0:
            nn.init.zeros_(self.layout_head.weight)
        else:
            nn.init.normal_(self.layout_head.weight, std=self.layout_head_init_std)
        nn.init.zeros_(self.layout_head.bias)
        with torch.no_grad():
            self.layout_head.bias[:3].copy_(
                torch.tensor(self.layout_center_init).to(self.layout_head.bias)
            )
            self.layout_head.bias[3] = self._layout_scale_raw_init()
            self.layout_head.bias[4:10].copy_(
                torch.tensor(self.layout_rot6d_init).to(self.layout_head.bias)
            )

    def forward(
        self,
        feats,
        *,
        ref_code_id: torch.Tensor | None,
        prompt_points_01: torch.Tensor,
        point_crop_feats,
        point_crop_windows: torch.Tensor,
        candidate_ids: torch.Tensor,
        reference_features: torch.Tensor | None = None,
        bank_ids: torch.Tensor | None = None,
        reference_directions: torch.Tensor | None = None,
        sam_image_features: torch.Tensor | None = None,
        layout_references=None,
        support_prompt_points_01: torch.Tensor | None = None,
        support_prompt_views: torch.Tensor | None = None,
        prompt_views: torch.Tensor | None = None,
        click_pose: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        scene_patches, camera_tokens = feats[self.instance_feature_index]
        batch_size, n_views, n_patches, feature_dim = scene_patches.shape
        n_instances = prompt_points_01.shape[1]
        patch_side = math.isqrt(n_patches)
        if patch_side * patch_side != n_patches:
            raise ValueError("Scene patches must form a square grid")

        has_camera_tokens = camera_tokens is not None
        if has_camera_tokens:
            camera_tokens = camera_tokens.squeeze(2) if camera_tokens.ndim == 4 else camera_tokens
        instance_output = None
        classification_bias = None
        normalized_memory = None
        if (support_prompt_points_01 is not None or prompt_views is not None) and not self.shared_instance_memory:
            raise ValueError('View-indexed clicks require shared SAM-V instance memory')
        if self.shared_instance_memory:
            if sam_image_features is None:
                raise ValueError('SAM-V image features are required')
            if point_crop_feats is not None or point_crop_windows is not None:
                raise ValueError('Shared instance memory must not receive crops')
            instance_output = self.samv_instance(
                sam_image_features, scene_patches, camera_tokens, prompt_points_01,
                support_points_01=support_prompt_points_01, support_views=support_prompt_views,
                prompt_views=prompt_views)
            classification_memory = instance_output['memory']
            if instance_output['memory_bias'] is not None:
                raise ValueError('Shared instance memory must not use attention bias')
            click_features = instance_condition = instance_output['condition']
            normalized_memory = self.reference_candidates.object_norm(classification_memory)
            layout_memory = normalized_memory
            scene_memory = classification_memory
            scene_pe = classification_pe = None
            point_crop_memory = point_crop_pe = classification_memory[:, :0]
        else:
            scene_memory = self._project(
                scene_patches.reshape(batch_size, n_views * n_patches, feature_dim)
            )
            if has_camera_tokens:
                scene_memory = torch.cat(
                    [scene_memory, self._project(camera_tokens)], dim=1,
                )
            scene_memory = scene_memory[:, None].expand(
                batch_size, n_instances, -1, -1,
            ).reshape(batch_size * n_instances, scene_memory.shape[1], -1)
            scene_pe = None if self.use_match_for_layout else self._scene_position_encoding(
                batch_size=batch_size, n_instances=n_instances, n_views=n_views,
                patch_side=patch_side, has_camera_tokens=has_camera_tokens,
                dtype=scene_memory.dtype,
            )
            if self.cls_point_crop_scale_count:
                point_crop_memory, point_crop_pe = self._point_crop_memory(
                    point_crop_feats, point_crop_windows, batch_size=batch_size,
                    n_instances=n_instances, feature_dim=feature_dim, dtype=scene_memory.dtype,
                )
            else:
                if point_crop_feats is not None or point_crop_windows is not None:
                    raise ValueError('Crop-disabled head must not receive crop features/windows')
                point_crop_memory = scene_memory[:, :0]
                point_crop_pe = point_crop_memory if scene_pe is None else scene_pe[:, :0]
            classification_memory = torch.cat(
                [scene_memory, point_crop_memory + point_crop_pe if self.use_match_for_layout else point_crop_memory],
                dim=1,
            )
            classification_pe = None if scene_pe is None else torch.cat([scene_pe, point_crop_pe], dim=1)
            click_features = None
            if getattr(self.reference_candidates, 'memory_mode', None) == 'full_scene_click':
                click_features = self._project(sample_click_features(scene_patches[:, 0], prompt_points_01))
            instance_condition = (click_features if self.use_match_for_layout else
                                  self._prompt_tokens(prompt_points_01, classification_memory.dtype))
            layout_memory = classification_memory
            if self.samv_instance is not None:
                if sam_image_features is None:
                    raise ValueError('SAM-V image features are required')
                instance_output = self.samv_instance(
                    sam_image_features, scene_patches, camera_tokens, prompt_points_01)
                classification_memory = instance_output['memory']
                classification_bias = instance_output['memory_bias']
                click_features = instance_condition = instance_output['condition']
        if reference_features is None:
            reference_features = self.reference_bank.lookup(
                candidate_ids,
                device=classification_memory.device,
                dtype=classification_memory.dtype,
                training=self.training,
                **({"bank_ids": bank_ids} if bank_ids is not None else {}),
            )

        cls_tokens = None if self.use_match_for_layout else self.cls_query_tokens[None].expand(
            batch_size,
            n_instances,
            -1,
            -1,
        ) + instance_condition.unsqueeze(2)

        anchor_kwargs = {}
        if getattr(self.reference_candidates, 'view_encoding', None) == 'direction':
            if reference_directions is None:
                if self.reference_bank is None:
                    raise ValueError('External reference features require their camera directions')
                reference_directions = self.reference_bank.lookup_directions(
                    candidate_ids, device=classification_memory.device, dtype=classification_memory.dtype,
                    **({'bank_ids': bank_ids} if isinstance(self.reference_bank, ReferenceBankRouter) else {}),
                )
            anchor_kwargs['reference_directions'] = reference_directions
        if getattr(self.reference_candidates, 'memory_mode', None) == 'full_scene_click':
            anchor_kwargs['click_features'] = click_features
        if normalized_memory is not None:
            anchor_kwargs['normalized_memory'] = normalized_memory
        if getattr(self.reference_candidates, 'mask_query', None) is not None:
            anchor_kwargs['mask_logits'] = instance_output['mask_logits'].flatten(0, 1)
        if getattr(self.reference_candidates, 'memory_mode', None) == 'anchor_view_xy':
            indices = torch.arange(n_patches, device=scene_memory.device)
            if has_camera_tokens:
                indices = torch.cat((indices, indices.new_tensor([n_views * n_patches])))
            anchor_kwargs = dict(anchor_memory=scene_memory.index_select(1, indices),
                                 anchor_pe=scene_pe.index_select(1, indices))
        matching_output = self.reference_candidates(
            cls_tokens,
            classification_memory,
            classification_pe,
            classification_bias,
            reference_features.to(classification_memory),
            n_instances,
            instance_condition,
            **({"local_memory": point_crop_memory, "local_pe": point_crop_pe}
               if self.reference_matching_mode in ("local_correlation", "pairwise_rgb") else {}),
            **({"return_alignment": True} if self.reference_alignment else {}),
            **anchor_kwargs,
        )
        layout_features, candidate_logits = matching_output[:2]

        predicted_index = candidate_logits.argmax(dim=-1)
        canonical_queries=getattr(self,'layout_query_protocol','legacy_match_v1')=='canonical_rgb_xyz_direction_vit3_v1'
        asset_ids = None if canonical_queries else ref_code_id
        if (canonical_queries and self.training and
                getattr(self,'canonical_layout_asset_conditioning','predicted_v1')=='gt_train_predicted_eval_v1'):
            if ref_code_id is None:raise ValueError('GT layout training requires supervised asset IDs')
            asset_ids=ref_code_id
        if asset_ids is None:
            asset_ids = candidate_ids.gather(1, predicted_index)
        if self.use_match_for_layout:
            selected = candidate_ids[:, None, :] == asset_ids[:, :, None]
            if not torch.all(selected.sum(dim=-1) == 1):
                raise ValueError('Each layout asset must occur exactly once in candidate_ids')
            width = layout_features.shape[-1]
            layout_context = layout_features.gather(
                2, selected.long().argmax(dim=-1)[..., None, None].expand(-1, -1, 1, width))
            predicted_match = layout_features.gather(
                2, predicted_index[..., None, None].expand(-1, -1, 1, width)).squeeze(2)
            cls_embedding = F.normalize(predicted_match, dim=-1)
        else:
            layout_context = layout_features
            cls_embedding = F.normalize(layout_features.mean(dim=2), dim=-1)
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.layout_grad_enabled):
            layout_condition = instance_condition
            if self.layout_click_pose is not None:
                if click_pose is None:
                    click_pose = instance_condition.new_zeros((batch_size, n_instances, 12))
                layout_condition = layout_condition + self.layout_click_pose(click_pose)
            layout = self._decode_layout(
                asset_ids, batch_size, n_instances, scene_memory, layout_condition,
                None if canonical_queries else layout_context, layout_memory, point_crop_memory, point_crop_pe, bank_ids,
                layout_references=layout_references,
            )
        return {
            "candidate_logits": candidate_logits,
            **(layout if isinstance(layout, dict) else {"layout": layout}),
            "cls_embedding": cls_embedding,
            **({'cls_mask_logits': instance_output['mask_logits']} if instance_output is not None else {}),
            **({"alignment_logits": matching_output[2]} if self.reference_alignment else {}),
        }

    def _decode_layout(self, asset_ids, batch_size, n_instances, scene_memory,
                       instance_condition, layout_context, classification_memory,
                       point_crop_memory, point_crop_pe, bank_ids, layout_references=None):
        canonical_queries=getattr(self,'layout_query_protocol','legacy_match_v1')=='canonical_rgb_xyz_direction_vit3_v1'
        projection_valid=None
        if canonical_queries:
            if layout_references is None:raise ValueError('Canonical layout requires CPU-prefetched RGB/XYZ/direction inputs')
            images,valid=layout_references.select(asset_ids,bank_ids,scene_memory.device,scene_memory.dtype)
            projection_tokens,projection_valid=self.proj_canonical_vit(images,valid)
            layout_context=projection_tokens.new_empty(batch_size,n_instances,0,projection_tokens.shape[-1])
        elif self.layout_projection_enabled:
            projection_tokens = self._build_proj_tokens(
                asset_ids,
                batch_size,
                n_instances,
                scene_memory.device,
                scene_memory.dtype,
                **({"bank_ids": bank_ids} if bank_ids is not None else {}),
            )
        else:
            projection_tokens = layout_context.new_empty(
                batch_size * n_instances, 0, layout_context.shape[-1])

        layout_tasks = self.layout_query_tokens[None].expand(
            batch_size,
            n_instances,
            -1,
            -1,
        ) + instance_condition.unsqueeze(2)
        layout_query = torch.cat(
            [
                layout_tasks.reshape(batch_size * n_instances, self.n_layout_tokens, -1),
                layout_context.reshape(
                    batch_size * n_instances,
                    layout_context.shape[2],
                    layout_context.shape[-1],
                ),
                projection_tokens,
            ],
            dim=1,
        )
        layout_memory = classification_memory if self.use_match_for_layout else torch.cat(
            [scene_memory, point_crop_memory + point_crop_pe],
            dim=1,
        )
        query_bias=None
        if projection_valid is not None:
            valid_queries=torch.cat((torch.ones((batch_size*n_instances,self.n_layout_tokens),device=scene_memory.device,dtype=torch.bool),projection_valid),1)
            query_bias=valid_queries[:,None,None,:]
        decoded_layout = self.layout_decoder(
            layout_query, layout_memory,
            gradient_checkpointing=self.layout_gradient_checkpointing,
            **({'self_attention_bias':query_bias} if query_bias is not None else {}),
        )
        layout_tokens = decoded_layout[
            :, : self.n_layout_tokens
        ].reshape(batch_size, n_instances, self.n_layout_tokens, -1)
        raw_layout = self.layout_head(layout_tokens).diagonal(dim1=-2, dim2=-1)
        base_layout = torch.cat(
            [
                raw_layout[..., :3],
                self._decode_layout_scale(raw_layout[..., 3:4]),
                raw_layout[..., 4:10],
            ],
            dim=-1,
        )
        if self.pose_search is None:
            return base_layout
        if canonical_queries:
            decoded_geometry=decoded_layout[:,self.n_layout_tokens:].masked_fill(~projection_valid[...,None],0)
            return self.pose_search(base_layout,layout_memory,decoded_geometry,layout_tokens,asset_valid=projection_valid)
        return self.pose_search(base_layout, layout_memory, projection_tokens, layout_context)
