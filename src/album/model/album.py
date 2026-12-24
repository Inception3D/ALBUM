from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.checkpoint import checkpoint

from album.cfg import create_object
from album.model.instance_head import ALBUMInstanceHead


def _wrap_cfg(cfg_obj):
    return OmegaConf.create(cfg_obj)


class ALBUM(nn.Module):

    def __init__(
        self,
        net,
        head,
        cam_dec,
        cam_enc,
        codebook_n_codes: int,
        cls_reference_bank_path: str | None = None,
        cls_reference_feature_dim: int | None = None,
        instance_feature_dim: int = 2048,
        n_cls_tokens: int = 8,
        n_layout_tokens: int = 10,
        instance_decoder_layers: int = 6,
        instance_decoder_dim: int = 512,
        cls_sam_num_views: int = 4,
        cls_sam_attention_downsample_rate: int = 2,
        cls_point_crop_scales: Sequence[float] = (0.5, 0.25, 0.125),
        cls_point_crop_size: int = 112,
        point_crop_gradient_checkpointing: bool = False,
        classification_candidate_count: int = 200,
        reference_tokens_per_candidate: int = 1,
        cls_scene_attention: bool = False,
        reference_matching_mode: str = "alternating",
        reference_memory_mode: str = "pooled_object",
        reference_scoring_mode: str = "relation",
        reference_encoder_init: str = "cached",
        reference_encoder_hub_dir: str = "~/.cache/torch/hub/facebookresearch_dinov2_main",
        reference_encoder_chunk_size: int = 0,
        reference_encoder_checkpointing: bool = False,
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
        reference_patch_cache: str | None = None,
        pose_search: Mapping | None = None,
        backbone_gradient_checkpointing: bool = False,
        mask_query: Mapping | None = None,
        camera_supervision: bool = False,
        anchor_relative_click_pose: bool = False,
        reference_matcher_architecture: str = 'legacy',
    ) -> None:
        super().__init__()
        self.backbone = net if isinstance(net, nn.Module) else create_object(_wrap_cfg(net))
        if backbone_gradient_checkpointing:
            self.backbone.pretrained.gradient_checkpointing = bool(backbone_gradient_checkpointing)
        self.head = head if isinstance(head, nn.Module) else create_object(_wrap_cfg(head))
        self.cam_dec = (
            cam_dec if isinstance(cam_dec, nn.Module) else create_object(_wrap_cfg(cam_dec))
        )
        self.camera_supervision = bool(camera_supervision)
        self.cam_enc = (
            cam_enc if isinstance(cam_enc, nn.Module) else create_object(_wrap_cfg(cam_enc))
        )

        self.backbone_grad_enabled = True
        self.reference_patch_cache = reference_patch_cache
        self.point_crop_scales = tuple(float(scale) for scale in cls_point_crop_scales)
        self.point_crop_size = int(cls_point_crop_size)
        self.point_crop_gradient_checkpointing = bool(point_crop_gradient_checkpointing)
        self.sam_image_encoder = None
        if samv is not None:
            from .multiview_encoder import ALBUMMaskImageEncoder
            self.sam_image_encoder = ALBUMMaskImageEncoder(
                samv['source_path'], samv['checkpoint_path'], samv.get('image_chunk_size', 0))

        self.instance_latent_decoder = ALBUMInstanceHead(
            in_dim=int(instance_feature_dim),
            n_codes=codebook_n_codes,
            cls_reference_bank_path=cls_reference_bank_path,
            cls_reference_feature_dim=cls_reference_feature_dim,
            n_cls_tokens=n_cls_tokens,
            n_layout_tokens=n_layout_tokens,
            n_layers=instance_decoder_layers,
            layer_dim=instance_decoder_dim,
            instance_feature_index=instance_feature_index,
            samv=samv,
            pose_search=pose_search,
            mask_query=mask_query,
            cls_sam_num_views=cls_sam_num_views,
            cls_sam_attention_downsample_rate=cls_sam_attention_downsample_rate,
            cls_point_crop_scale_count=len(self.point_crop_scales),
            classification_candidate_count=classification_candidate_count,
            reference_tokens_per_candidate=reference_tokens_per_candidate,
            cls_scene_attention=cls_scene_attention,
            reference_matching_mode=reference_matching_mode,
            reference_memory_mode=reference_memory_mode,
            reference_scoring_mode=reference_scoring_mode,
            reference_image_input=reference_encoder_init != 'cached',
            reference_pooling=reference_pooling,
            reference_view_encoding=reference_view_encoding,
            reference_grid_side=reference_grid_side,
            reference_pair_layers=reference_pair_layers,
            reference_iterative_matching=reference_iterative_matching,
            reference_matcher_architecture=reference_matcher_architecture,
            reference_pair_chunk_size=reference_pair_chunk_size,
            reference_pair_checkpointing=reference_pair_checkpointing,
            reference_alignment=reference_alignment,
            reference_alignment_dim=reference_alignment_dim,
            reference_alignment_temperature=reference_alignment_temperature,
            layout_conditioning_mode=layout_conditioning_mode,
            layout_memory_mode=layout_memory_mode,
            anchor_relative_click_pose=anchor_relative_click_pose,
            layout_gradient_checkpointing=layout_gradient_checkpointing,
            layout_scale_min=layout_scale_min,
            layout_scale_max=layout_scale_max,
            layout_scale_init=layout_scale_init,
            layout_center_init=layout_center_init,
            layout_rot6d_init=layout_rot6d_init,
            layout_head_init_std=layout_head_init_std,
            layout_shape_projection_path=layout_shape_projection_path,
            layout_projection_enabled=layout_projection_enabled,
            layout_query_protocol=layout_query_protocol,
            canonical_layout_asset_conditioning=canonical_layout_asset_conditioning,
            canonical_layout_cache=canonical_layout_cache,
            layout_shape_projection_res=layout_shape_projection_res,
            layout_shape_projection_patch=layout_shape_projection_patch,
            layout_shape_projection_encoder_layers=(
                layout_shape_projection_encoder_layers
            ),
        )

        self.reference_encoder = None
        if reference_encoder_init != 'cached':
            from .reference_encoder import ALBUMReferenceEncoder
            bank = self.instance_latent_decoder.reference_bank
            if bank is None:
                raise ValueError('Online reference encoder requires an RGB-backed asset bank')
            self.reference_encoder = ALBUMReferenceEncoder(
                name=bank.meta['encoder'], weights=bank.meta['weights'],
                hub_dir=reference_encoder_hub_dir, initialization=reference_encoder_init,
                grid_side=reference_grid_side, chunk_size=reference_encoder_chunk_size,
                gradient_checkpointing=reference_encoder_checkpointing,
                pooling=reference_pooling,
            )
            if self.reference_encoder.embed_dim != bank.dim:
                raise ValueError('Reference ViT output dimension differs from task projection')

    def set_backbone_grad_enabled(self, enabled: bool) -> None:
        self.backbone_grad_enabled = bool(enabled) and any(
            p.requires_grad for p in self.backbone.parameters())

    def _run_backbone(self, images: torch.Tensor):
        features, _ = self.backbone(
            images,
            cam_token=None,
            export_feat_layers=[],
            detach_after_layers=(),
            ref_view_strategy="saddle_balanced",
            record_global_attn=False,
        )
        return features

    def forward(
        self,
        x: torch.Tensor,
        gt_id: torch.Tensor | None,
        prompt_points: torch.Tensor,
        candidate_ids: torch.Tensor,
        reference_features: torch.Tensor | None = None,
        reference_images: torch.Tensor | None = None,
        crop_source_image: torch.Tensor | None = None,
        crop_source_points: torch.Tensor | None = None,
        crop_source_scale: torch.Tensor | None = None,
        bank_ids: torch.Tensor | None = None,
        reference_image_indices: torch.Tensor | None = None,
        reference_directions: torch.Tensor | None = None,
        evaluate_predicted_layout: bool = False,
        reference_patch_features: torch.Tensor | None = None,
        reference_tail_images: torch.Tensor | None = None,
        layout_references=None,
        support_prompt_points: torch.Tensor | None = None,
        support_prompt_views: torch.Tensor | None = None,
        prompt_views: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if evaluate_predicted_layout and (self.training or torch.is_grad_enabled()):
            raise ValueError("Paired layout evaluation requires eval mode and no gradients")
        height, width = x.shape[-2:]
        frame_scale = prompt_points.new_tensor([float(width), float(height)])
        prompt_points_01 = (prompt_points.float() + 0.5) / frame_scale
        source_points_01 = None
        if self.point_crop_scales and crop_source_image is not None:
            if crop_source_points is None:
                raise ValueError("High-resolution crops require aligned crop_source_points")
            sh, sw = crop_source_image.shape[-2:]
            source_points_01 = (crop_source_points.float() + 0.5) / frame_scale.new_tensor([sw, sh])
        elif self.point_crop_scales and (crop_source_points is not None or crop_source_scale is not None):
            raise ValueError("Crop source coordinates require crop_source_image")

        run_with_grad = torch.is_grad_enabled() and self.backbone_grad_enabled
        point_crop_features = point_crop_windows = None
        with torch.set_grad_enabled(run_with_grad):
            scene_features = self._run_backbone(x)
            if self.point_crop_scales:
                point_crops, point_crop_windows = self._point_object_crops(
                    x,
                    prompt_points_01,
                    source_view=crop_source_image,
                    source_points_01=source_points_01,
                    source_scale=crop_source_scale,
                )
                if self.training and run_with_grad and getattr(self, 'point_crop_gradient_checkpointing', False):
                    point_crop_features = checkpoint(
                        self._run_backbone,
                        point_crops,
                        use_reentrant=False,
                    )
                else:
                    point_crop_features = self._run_backbone(point_crops)

        if self.reference_encoder is not None:
            if reference_tail_images is not None and reference_patch_features is None:
                raise ValueError('Tail RGB inputs require the frozen patch cache')
            if reference_features is not None:
                raise ValueError('Trainable reference encoder cannot consume cached DINO features')
            if reference_image_indices is not None and (
                (reference_images is None and reference_patch_features is None)
                or reference_image_indices.shape != (*candidate_ids.shape, 3)
            ):
                raise ValueError('Packed reference indices must align with candidate_ids and RGB inputs')
            if reference_patch_features is not None:
                if reference_images is not None or reference_image_indices is None:
                    raise ValueError('Cached patches require packed indices and no RGB input')
                reference_features = self.reference_encoder.forward_patches(
                    reference_patch_features, reference_image_indices, reference_tail_images)
            elif reference_images is None:
                reference_images = self.instance_latent_decoder.reference_bank.lookup_cpu(
                    candidate_ids, training=self.training,
                    **({'bank_ids': bank_ids} if bank_ids is not None else {}),
                ).to(device=x.device)
            if reference_patch_features is None:
                reference_features = self.reference_encoder(reference_images, reference_image_indices)
        elif (reference_images is not None or reference_image_indices is not None
              or reference_patch_features is not None or reference_tail_images is not None):
            raise ValueError('RGB references require an online reference encoder')

        head_kwargs = dict(
            prompt_points_01=prompt_points_01,
            layout_references=layout_references,
            point_crop_feats=point_crop_features,
            point_crop_windows=point_crop_windows,
            candidate_ids=candidate_ids,
            reference_features=reference_features,
            **({"bank_ids": bank_ids} if bank_ids is not None else {}),
        )
        if (support_prompt_points is None) != (support_prompt_views is None):
            raise ValueError('Support clicks require both XY points and view indices')
        if support_prompt_points is not None:
            head_kwargs['support_prompt_points_01'] = (support_prompt_points.float() + .5) / frame_scale
            head_kwargs['support_prompt_views'] = support_prompt_views
        if prompt_views is not None:
            if prompt_views.shape != prompt_points.shape[:2] or prompt_views.dtype != torch.long:
                raise ValueError('Each point needs one int64 source view')
            if support_prompt_points is not None:
                raise ValueError('View-indexed single clicks do not take support points')
            head_kwargs['prompt_views'] = prompt_views
            if self.instance_latent_decoder.layout_click_pose is not None:
                from .utils.click_camera import relative_click_pose
                with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
                    pose = self.cam_dec(scene_features[-1][1].float())
                    head_kwargs['click_pose'] = relative_click_pose(pose, prompt_views)
        if getattr(self, 'sam_image_encoder', None) is not None:
            head_kwargs['sam_image_features'] = self.sam_image_encoder(x)
        if reference_directions is not None:
            head_kwargs['reference_directions'] = reference_directions
        head_output = self.instance_latent_decoder(
            scene_features, ref_code_id=gt_id, **head_kwargs,
        )
        predicted_layout = None
        if evaluate_predicted_layout:
            predicted_output = self.instance_latent_decoder(
                scene_features, ref_code_id=None, **head_kwargs,
            )
            for key in ("candidate_logits", "alignment_logits"):
                if key in head_output:
                    torch.testing.assert_close(
                        head_output[key], predicted_output[key], rtol=0, atol=0,
                        msg=f"GT projection IDs changed {key} with fixed visual evidence",
                    )
            predicted_layout = predicted_output["layout"]
        candidate_logits = head_output["candidate_logits"]
        predicted_index = candidate_logits.argmax(dim=-1)
        camera_output = {}
        if getattr(self, 'camera_supervision', False):
            with torch.autocast(device_type=x.device.type, enabled=False):
                camera_output['camera_pose_encoding'] = self.cam_dec(scene_features[-1][1].float())
        return {
            **camera_output,
            "cls_logits": candidate_logits,
            "candidate_logits": candidate_logits,
            "candidate_ids": candidate_ids,
            "pred_candidate_index": predicted_index,
            "pred_asset_id": candidate_ids.gather(1, predicted_index),
            "cls_embedding": head_output["cls_embedding"],
            "layout": head_output["layout"],
            **{key: head_output[key] for key in (
                'layout_base', 'layout_candidates_initial', 'layout_candidates',
                'pose_scores', 'pose_selected_index') if key in head_output},
            **({'cls_mask_logits': head_output['cls_mask_logits']} if 'cls_mask_logits' in head_output else {}),
            **({"layout_predicted_id": predicted_layout} if evaluate_predicted_layout else {}),
            **({"alignment_logits": head_output["alignment_logits"]}
               if "alignment_logits" in head_output else {}),
        }

    def _point_object_crops(
        self,
        x: torch.Tensor,
        prompt_points_01: torch.Tensor,
        *,
        source_view: torch.Tensor | None = None,
        source_points_01: torch.Tensor | None = None,
        source_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, _, channels, height, width = x.shape
        n_instances = prompt_points_01.shape[1]
        scales = x.new_tensor(self.point_crop_scales)
        n_scales = len(self.point_crop_scales)

        side_pixels = scales * float(min(height, width))
        half_x = (side_pixels * 0.5 / width).view(1, 1, n_scales).expand(
            batch_size,
            n_instances,
            n_scales,
        )
        half_y = (side_pixels * 0.5 / height).view(1, 1, n_scales).expand(
            batch_size,
            n_instances,
            n_scales,
        )
        centre_x = prompt_points_01[..., 0, None].expand_as(half_x)
        centre_y = prompt_points_01[..., 1, None].expand_as(half_y)

        crop_batch = batch_size * n_instances * n_scales
        theta = x.new_zeros(crop_batch, 2, 3)
        theta[:, 0, 0] = (2.0 * half_x).reshape(-1)
        theta[:, 1, 1] = (2.0 * half_y).reshape(-1)
        theta[:, 0, 2] = (2.0 * centre_x - 1.0).reshape(-1)
        theta[:, 1, 2] = (2.0 * centre_y - 1.0).reshape(-1)
        reference_view = x[:, 0]
        if source_view is not None:
            if source_view.ndim != 4 or source_view.shape[:2] != (batch_size, channels):
                raise ValueError("source_view must have shape (B,C,H,W)")
            if source_points_01 is None or source_points_01.shape != prompt_points_01.shape:
                raise ValueError("source_points_01 must align with prompt_points_01")
            reference_view = source_view.to(x)
            theta[:, 0, 2] = (2 * source_points_01[..., 0, None].expand_as(half_x) - 1).reshape(-1)
            theta[:, 1, 2] = (2 * source_points_01[..., 1, None].expand_as(half_y) - 1).reshape(-1)
            if source_scale is not None:
                if source_scale.shape != (batch_size, 2):
                    raise ValueError("source_scale must have shape (B,2)")
                theta[:, 0, 0] *= source_scale[:, 0, None, None].expand_as(half_x).reshape(-1)
                theta[:, 1, 1] *= source_scale[:, 1, None, None].expand_as(half_y).reshape(-1)
        grid = F.affine_grid(
            theta,
            size=(crop_batch, channels, self.point_crop_size, self.point_crop_size),
            align_corners=False,
        )
        source_height, source_width = reference_view.shape[-2:]
        reference_images = reference_view[:, None, None].expand(
            batch_size,
            n_instances,
            n_scales,
            channels,
            source_height,
            source_width,
        ).reshape(crop_batch, channels, source_height, source_width)
        crops = F.grid_sample(
            reference_images,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        windows = torch.stack([centre_x, centre_y, half_x, half_y], dim=-1)
        return crops.unsqueeze(1), windows
