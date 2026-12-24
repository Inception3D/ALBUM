from __future__ import annotations

import importlib
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def sam3_imports(source_path):
    source = Path(source_path).expanduser().resolve()
    if not (source / 'sam3' / 'sam' / 'transformer.py').is_file():
        raise FileNotFoundError(f'SAM3 source checkout is required: {source}')
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    package = importlib.import_module('sam3')
    if Path(package.__file__).resolve().parent != source / 'sam3':
        raise RuntimeError('A different SAM3 installation is already imported')
    from sam3.model.vitdet import ViT
    from sam3.sam.prompt_encoder import PromptEncoder
    from sam3.sam.mask_decoder import MaskDecoder
    from sam3.sam.transformer import TwoWayTransformer
    return ViT, PromptEncoder, MaskDecoder, TwoWayTransformer


def load_components(path, components):
    source = Path(path)
    if source.is_dir():
        source = source / 'sam3.1_multiplex.pt'
    state = torch.load(source, map_location='cpu', weights_only=True, mmap=True)
    state = state.get('model', state)
    for module, prefix, resize_rope in components:
        selected = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        if not selected:
            raise ValueError(f'Checkpoint has no {prefix}: {source}')
        if resize_rope:
            for key, value in module.state_dict().items():
                if key.endswith('.attn.freqs_cis') and key in selected:
                    selected[key] = value
        module.load_state_dict(selected, strict=True)


class ALBUMMaskImageEncoder(nn.Module):

    def __init__(self, source_path, checkpoint_path, image_chunk_size=0):
        super().__init__()
        ViT, _, _, _ = sam3_imports(source_path)
        self.image_chunk_size = int(image_chunk_size)
        if self.image_chunk_size < 0:
            raise ValueError('SAM image chunk size must be nonnegative; zero disables chunking')
        self.trunk = ViT(
            img_size=224, pretrain_img_size=336, patch_size=14, embed_dim=1024,
            depth=32, num_heads=16, mlp_ratio=4.625, norm_layer='LayerNorm',
            drop_path_rate=0.1, qkv_bias=True, use_abs_pos=True, tile_abs_pos=True,
            global_att_blocks=(7, 15, 23, 31), rel_pos_blocks=(), use_rope=True,
            use_interp_rope=True, window_size=24, pretrain_use_cls_token=True,
            retain_cls_token=False, ln_pre=True, ln_post=False,
            return_interm_layers=False, bias_patch_embed=False,
            use_act_checkpoint=False,
            compile_mode=None, use_fa3=False, use_rope_real=False,
        )
        self.neck = nn.Sequential()
        self.neck.add_module('conv_1x1', nn.Conv2d(1024, 256, 1))
        self.neck.add_module('conv_3x3', nn.Conv2d(256, 256, 3, padding=1))
        load_components(checkpoint_path, [
            (self.trunk, 'detector.backbone.vision_backbone.trunk.', True),
            (self.neck, 'detector.backbone.vision_backbone.interactive_convs.2.', False),
        ])
        self.register_buffer('input_mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('input_std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, images):
        if images.ndim != 5 or images.shape[-3:] != (3, 224, 224):
            raise ValueError('SAM-V requires B,V,3,224,224 ImageNet-normalized RGB')
        batch, views = images.shape[:2]
        rgb = images.flatten(0, 1).float() * self.input_std + self.input_mean
        rgb = (rgb - .5) / .5
        if self.image_chunk_size == 0:
            encoded = self.neck(self.trunk(rgb)[-1])
        else:
            encoded = torch.cat([self.neck(self.trunk(chunk)[-1])
                                 for chunk in rgb.split(self.image_chunk_size)])
        result = encoded.reshape(batch, views, 256, 16, 16)
        return result


class GeometryPromptFusion(nn.Module):

    def __init__(self, geometry_dim):
        super().__init__()
        self.prompt_norm = nn.LayerNorm(256)
        self.geometry_norm = nn.LayerNorm(geometry_dim)
        self.geometry_proj = nn.Linear(geometry_dim, 256)
        self.attention = nn.MultiheadAttention(256, 8, batch_first=True)
        self.output_norm = nn.LayerNorm(256)

    def forward(self, prompt, camera, local):
        keys = self.geometry_proj(self.geometry_norm(torch.stack((camera, local), dim=1)))
        update, _ = self.attention(self.prompt_norm(prompt), keys, keys, need_weights=False)
        return prompt + self.output_norm(update)


class ALBUMMultiviewEncoder(nn.Module):

    def __init__(self, geometry_dim, output_dim, *, source_path, checkpoint_path,
                 recognition_tokens=8, instance_chunk_size=0,
                 gradient_checkpointing=False, mask_bias_strength=.5,
                 mask_probability_floor=.05, image_chunk_size=0,
                 refinement_dim=512, refinement_layers=0, fusion_hidden_dim=768):
        super().__init__()
        _, PromptEncoder, MaskDecoder, TwoWayTransformer = sam3_imports(source_path)
        if recognition_tokens < 1 or instance_chunk_size < 0:
            raise ValueError('Recognition tokens must be positive; chunk size zero disables chunking')
        if not 0 < mask_probability_floor < 1 or mask_bias_strength < 0:
            raise ValueError('Invalid soft target bias settings')
        if refinement_layers < 0 or refinement_dim < 16 or refinement_dim % 16:
            raise ValueError('Refinement needs nonnegative depth and width divisible by 16')
        self.chunk_size = int(instance_chunk_size)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.bias_strength = float(mask_bias_strength)
        self.probability_floor = float(mask_probability_floor)
        self.prompt_encoder = PromptEncoder(
            embed_dim=256, image_embedding_size=(16, 16),
            input_image_size=(224, 224), mask_in_chans=16,
        )
        self.mask_decoder = MaskDecoder(
            transformer_dim=256,
            transformer=TwoWayTransformer(depth=2, embedding_dim=256, num_heads=8, mlp_dim=2048),
            use_high_res_features=True, pred_obj_scores=True,
            pred_obj_scores_mlp=True, iou_prediction_use_sigmoid=True,
        )
        load_components(checkpoint_path, [
            (self.prompt_encoder, 'tracker.model.interactive_sam_prompt_encoder.', False),
            (self.mask_decoder, 'tracker.model.interactive_sam_mask_decoder.', False),
        ])
        self.prompt_encoder.requires_grad_(False)
        for module in (self.mask_decoder.iou_prediction_head,
                       self.mask_decoder.pred_obj_score_head,
                       self.mask_decoder.conv_s0, self.mask_decoder.conv_s1,
                       *self.mask_decoder.output_hypernetworks_mlps[1:]):
            module.requires_grad_(False)
        self.dense_fusion = nn.Sequential(
            nn.Conv2d(geometry_dim + 256, fusion_hidden_dim, 1), nn.GELU(),
            nn.Conv2d(fusion_hidden_dim, 256, 1),
        )
        self.prompt_fusion = GeometryPromptFusion(geometry_dim)
        self.recognition_tokens = nn.Parameter(torch.randn(recognition_tokens, 256) * .02)
        self.refinement = None
        feature_dim = 256
        if refinement_layers:
            feature_dim = int(refinement_dim)
            self.refinement = TwoWayTransformer(
                depth=int(refinement_layers), embedding_dim=feature_dim,
                num_heads=8, mlp_dim=4 * feature_dim)
            self.refine_memory = nn.Linear(256, feature_dim)
            self.refine_tokens = nn.Linear(256, feature_dim)
            self.refine_pe = nn.Conv2d(256, feature_dim, 1, bias=False)
            self.mask_memory_residual = nn.Linear(feature_dim, 256)
            self.mask_token_residual = nn.Linear(feature_dim, 256)
        self.memory_proj = nn.Sequential(nn.Linear(feature_dim, output_dim), nn.LayerNorm(output_dim))
        self.condition_proj = nn.Sequential(nn.Linear(feature_dim, output_dim), nn.LayerNorm(output_dim))

    def _decode(self, scene, prompts):
        count, views, channels, height, width = scene.shape
        dense = scene.permute(0, 2, 3, 1, 4).reshape(count, channels, height, views * width)
        dense = dense + self.prompt_encoder.no_mask_embed.weight.reshape(1, 256, 1, 1)
        pe = self.prompt_encoder.get_dense_pe().repeat(count, 1, 1, views).to(dense)
        decoder = self.mask_decoder
        output_tokens = torch.cat((decoder.obj_score_token.weight, decoder.iou_token.weight,
                                   decoder.mask_tokens.weight, self.recognition_tokens), dim=0)
        tokens = torch.cat((output_tokens[None].expand(count, -1, -1), prompts), dim=1)
        hidden, updated = decoder.transformer(dense, pe, tokens)
        memory_features, condition_features = updated, hidden
        if self.refinement is not None:
            wide = self.refine_memory(updated).transpose(1, 2).reshape(
                count, -1, height, views * width)
            condition_features, memory_features = self.refinement(
                wide, self.refine_pe(pe), self.refine_tokens(hidden))
            hidden = hidden + self.mask_token_residual(condition_features)
            updated = updated + self.mask_memory_residual(memory_features)
        mask_token = hidden[:, 2]
        rec = condition_features[:, 6:6 + len(self.recognition_tokens)]
        condition = self.condition_proj((condition_features[:, 2] + rec.mean(dim=1)) * .5)
        updated = updated.transpose(1, 2).reshape(count, 256, height, views * width)
        upscaled = decoder.output_upscaling(updated)
        hyper = decoder.output_hypernetworks_mlps[0](mask_token)
        logits = torch.einsum('nc,nchw->nhw', hyper, upscaled)
        logits = logits.reshape(count, height * 4, views, width * 4).permute(0, 2, 1, 3).contiguous()
        feature_dim = memory_features.shape[-1]
        patches = memory_features.reshape(count, height, views, width, feature_dim).permute(0, 2, 1, 3, 4)
        memory = self.memory_proj(patches.reshape(count, views * height * width, feature_dim))
        bias = None
        if self.bias_strength > 0:
            probability = F.avg_pool2d(logits.float().sigmoid().flatten(0, 1)[:, None], 4)
            probability = probability.reshape(count, views * height * width)
            bias = self.bias_strength * (self.probability_floor + (1 - self.probability_floor) * probability).log()
            bias = bias[:, None, None, :]
        return memory, condition, logits, bias

    def _view_click_features(self, points_01, view_ids, scene_patches, camera_tokens):
        from .instance_head import sample_click_features

        batch, views, _, _ = scene_patches.shape
        instances = points_01.shape[1]
        rows = torch.arange(batch, device=view_ids.device)[:, None]
        objects = torch.arange(instances, device=view_ids.device)[None, :]
        coords_by_view = points_01[:, None].expand(-1, views, -1, -1).flatten(0, 1)
        local_by_view = sample_click_features(scene_patches.flatten(0, 1), coords_by_view)
        local = local_by_view.unflatten(0, (batch, views))[rows, view_ids, objects].flatten(0, 1)
        camera = camera_tokens[rows, view_ids].flatten(0, 1)
        return camera, local

    def _support_prompt(self, points_01, view_ids, scene_patches, camera_tokens, padding):
        batch, instances = view_ids.shape
        camera, local = self._view_click_features(points_01, view_ids.clamp_min(0),
                                                 scene_patches, camera_tokens)
        coords = points_01.reshape(batch * instances, 1, 2).float() * 224 - .5
        labels = torch.ones_like(coords[..., 0], dtype=torch.long)
        sparse, _ = self.prompt_encoder(points=(coords, labels), boxes=None, masks=None)
        token = self.prompt_fusion(sparse[:, :1], camera, local)
        return torch.where((view_ids >= 0).reshape(-1, 1, 1), token, padding)

    def forward(self, sam_features, scene_patches, camera_tokens, points_01, *,
                support_points_01=None, support_views=None, prompt_views=None):
        from .instance_head import sample_click_features
        batch, views, patches, geometry_dim = scene_patches.shape
        instances = points_01.shape[1]
        if patches != 256 or sam_features.shape != (batch, views, 256, 16, 16):
            raise ValueError('SAM-V uses native 224px / 16x16 features in both encoders')
        if camera_tokens is None:
            raise ValueError('SAM-V needs the selected DA3 layer camera tokens')
        camera_tokens = camera_tokens.squeeze(2) if camera_tokens.ndim == 4 else camera_tokens
        geometry = scene_patches.transpose(-1, -2).reshape(batch, views, geometry_dim, 16, 16)
        fused = self.dense_fusion(torch.cat((sam_features.to(geometry), geometry), dim=2).flatten(0, 1))
        fused = fused.reshape(batch, views, 256, 16, 16)
        coords = points_01.reshape(batch * instances, 1, 2).float() * 224 - .5
        labels = torch.ones(batch * instances, 1, device=coords.device, dtype=torch.long)
        sparse, _ = self.prompt_encoder(points=(coords, labels), boxes=None, masks=None)
        if prompt_views is None:
            local = sample_click_features(scene_patches[:, 0], points_01).flatten(0, 1)
            camera = camera_tokens[:, 0, None].expand(-1, instances, -1).reshape(batch * instances, -1)
        else:
            if support_points_01 is not None or prompt_views.shape != (batch, instances):
                raise ValueError('Each instance needs exactly one view-indexed click')
            camera, local = self._view_click_features(points_01, prompt_views, scene_patches, camera_tokens)
        point = self.prompt_fusion(sparse[:, :1], camera, local)
        second = sparse[:, 1:]
        if (support_points_01 is None) != (support_views is None):
            raise ValueError('Support clicks require coordinates and views')
        if support_points_01 is not None:
            if support_points_01.shape != points_01.shape or support_views.shape != points_01.shape[:2]:
                raise ValueError('Support clicks must align with the anchor instances')
            second = self._support_prompt(support_points_01, support_views,
                                          scene_patches, camera_tokens, second)
        prompts = torch.cat((point, second), dim=1)
        scene_index = torch.arange(batch, device=fused.device).repeat_interleave(instances)
        parts = []
        chunk_size = self.chunk_size or batch * instances
        for start in range(0, batch * instances, chunk_size):
            chunk = fused.index_select(0, scene_index[start:start + chunk_size])
            prompt = prompts[start:start + chunk_size]
            if self.training and self.gradient_checkpointing and torch.is_grad_enabled():
                parts.append(checkpoint(self._decode, chunk, prompt, use_reentrant=False))
            else:
                parts.append(self._decode(chunk, prompt))
        if len(parts) == 1:
            memory, condition, masks, bias = parts[0]
        else:
            memory, condition, masks = [torch.cat(items) for items in zip(*(part[:3] for part in parts))]
            bias = torch.cat([part[3] for part in parts]) if self.bias_strength > 0 else None
        return dict(memory=memory, condition=condition.reshape(batch, instances, -1),
                    mask_logits=masks.reshape(batch, instances, views, 64, 64), memory_bias=bias)
