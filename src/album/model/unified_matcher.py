import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .reference_bank import IndependentReferenceMemoryBlock


def spatial_pool(tokens, grid_side):
    count, width = tokens.shape[-2:]
    side = math.isqrt(count)
    if side * side != count or side < grid_side:
        raise ValueError("Expected a square patch grid at least as large as grid_side")
    if side == grid_side:
        return tokens
    shape = tokens.shape[:-2]
    cells = F.adaptive_avg_pool2d(
        tokens.reshape(-1, side, side, width).permute(0, 3, 1, 2), grid_side,
    )
    return cells.flatten(2).transpose(1, 2).reshape(*shape, grid_side ** 2, width)


class ALBUMUnifiedMatcher(nn.Module):

    supports_variable_eval_candidates = True

    def __init__(self, input_dim, width, layers, heads, attention_downsample_rate,
                 candidate_count, crop_scales=3, grid_side=4, pair_layers=2,
                 chunk_size=0, gradient_checkpointing=False, alignment=False,
                 alignment_dim=128, alignment_temperature=0.07,
                 memory_mode='pooled_object', scoring_mode='relation',
                 reference_pooling='average', view_encoding='learned',
                 use_match_for_layout=False, iterative_matching=False, mask_query=None,
                 matcher_architecture='legacy'):
        super().__init__()
        if matcher_architecture not in ('legacy', 'decoder49'):
            raise ValueError(f'Unknown reference matcher architecture: {matcher_architecture}')
        if matcher_architecture == 'decoder49':
            if (scoring_mode != 'attention' or memory_mode != 'full_scene_click'
                    or not use_match_for_layout or grid_side != 4 or alignment):
                raise ValueError('decoder49 requires full_scene_click attention, click_match layout, '
                                 'three 4x4 reference grids and no legacy alignment')
            if iterative_matching:
                raise ValueError('decoder49 and legacy iterative_matching are separate architectures')
            if chunk_size or gradient_checkpointing:
                raise ValueError('decoder49 requires full-batch execution without checkpointing or chunks')
        self.matcher_architecture = matcher_architecture
        if min(candidate_count, grid_side, layers, pair_layers) < 1 or chunk_size < 0:
            raise ValueError("Matcher dimensions must be positive; chunk size zero disables chunking")
        if crop_scales < 0 or (crop_scales == 0 and (memory_mode not in ('full_scene_xy', 'anchor_view_xy', 'full_scene_click') or alignment)):
            raise ValueError('Zero crops requires full_scene_xy/anchor_view_xy without alignment')
        if memory_mode == 'anchor_view_xy' and crop_scales:
            raise ValueError('anchor_view_xy is a no-crop classification readout ablation')
        if memory_mode == 'full_scene_click' and (alignment or scoring_mode != 'attention'
                                                 or (crop_scales and not use_match_for_layout)):
            raise ValueError('full_scene_click requires attention without alignment; crops require click_match layout')
        if use_match_for_layout and memory_mode != 'full_scene_click':
            raise ValueError('Match-conditioned layout requires full_scene_click')
        self.use_match_for_layout = bool(use_match_for_layout)
        self.candidate_count = int(candidate_count)
        self.crop_scales = int(crop_scales)
        self.grid_side = int(grid_side)
        self.chunk_size = int(chunk_size)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        if memory_mode not in ('pooled_object', 'full_scene_xy', 'crop_only_xy', 'anchor_view_xy', 'full_scene_click'):
            raise ValueError(f'Unknown pairwise memory mode: {memory_mode}')
        if scoring_mode not in ('relation', 'attention'):
            raise ValueError(f'Unknown reference scoring mode: {scoring_mode}')
        if scoring_mode == 'attention' and memory_mode == 'pooled_object':
            raise ValueError('Attention scoring requires full_scene_xy or crop_only_xy memory')
        self.scoring_mode = scoring_mode
        self.memory_mode = memory_mode
        self.tokens_per_candidate = 3 * self.grid_side ** 2
        if reference_pooling not in ('average', 'attention') or view_encoding not in ('learned', 'direction'):
            raise ValueError('Unknown reference pooling/view encoding')
        self.reference_pooling = reference_pooling
        self.view_encoding = view_encoding
        self.patch_proj = nn.Linear(input_dim, width)
        self.patch_norm = nn.LayerNorm(width)
        if view_encoding == 'learned':
            self.view_embed = nn.Parameter(torch.randn(3, 1, width) * 0.02)
        else:
            self.direction_proj = nn.Linear(3, width, bias=False)
        if reference_pooling == 'average':
            self.spatial_embed = nn.Parameter(torch.randn(1, self.grid_side ** 2, width) * 0.02)
        self.classification_to_memory = nn.ModuleList(
            IndependentReferenceMemoryBlock(width, heads, attention_downsample_rate)
            for _ in range(0 if self.use_match_for_layout else layers)
        )
        self.object_norm = nn.LayerNorm(width)
        if scoring_mode == 'attention':
            if matcher_architecture == 'decoder49':
                from .reference_matcher import ALBUMReferenceMatcher
                self.attention_scorer = ALBUMReferenceMatcher(
                    width, heads, self.tokens_per_candidate, pair_layers,
                )
            else:
                raise ValueError(f"Unsupported matcher architecture: {matcher_architecture}")
        else:
            raise ValueError(f"Unsupported scoring mode: {scoring_mode}")
        self.alignment_head = None
        if alignment:
            raise ValueError("Legacy reference alignment is not supported")
        self.mask_query = None
        query_config = dict(mask_query) if mask_query is not None else {}
        if query_config.pop('enabled', mask_query is not None):
            raise ValueError("Legacy mask_query is not supported")

    def pool(self, patches, directions=None):
        if patches.ndim != 5 or patches.shape[2] != 3:
            raise ValueError("Pairwise RGB expects (B,K,3,P,D) front/top/right features")
        if self.reference_pooling == 'attention':
            if patches.shape[-2] != self.grid_side ** 2:
                raise ValueError('Expected already attention-pooled reference slots')
            cells = patches
        else:
            cells = spatial_pool(patches, self.grid_side)
        codes = self.patch_norm(self.patch_proj(cells))
        if self.view_encoding == 'direction':
            if directions is None or directions.shape != (*patches.shape[:3], 3):
                raise ValueError('Reference direction encoding needs (B,K,3 views,3) unit vectors')
            codes = codes + self.direction_proj(directions.to(codes)).unsqueeze(-2)
        else:
            codes = codes + self.view_embed
        if self.reference_pooling == 'average':
            codes = codes + self.spatial_embed
        return codes.flatten(2, 3)

    def _score_chunk(self, assets, object_memory, memory_pe=None,
                     query_condition=None, memory_bias=None, query_residual=None):
        b, candidates, tokens, width = assets.shape
        instances = object_memory.shape[0] // b
        references = assets[:, None].expand(b, instances, candidates, tokens, width)
        if self.scoring_mode == 'attention':
            scores = self.attention_scorer(
                references.reshape(b * instances, candidates, tokens, width),
                object_memory, memory_pe, query_condition, memory_bias,
                **({'return_match_tokens': True} if self.use_match_for_layout else {}),
                **({'query_residual': query_residual} if query_residual is not None else {}),
            )
            if self.use_match_for_layout:
                logits, match_tokens = scores
                return (logits.reshape(b, instances, candidates),
                        match_tokens.reshape(b, instances, candidates, width))
            return scores.reshape(b, instances, candidates)
        references = references.reshape(b * instances, candidates * tokens, width)
        query = references
        for layer in self.pair_layers:
            query = layer(query, references, object_memory, memory_pe,
                          query_condition, memory_bias)
        query = query.reshape(b, instances, candidates, tokens, width)
        weights = self.token_weight(query).squeeze(-1).float().softmax(dim=-1)
        scores = self.token_score(query).squeeze(-1).float()
        return (weights * scores).sum(dim=-1)

    def forward(self, cls_tokens, memory, memory_pe, memory_bias, patches,
                instances, instance_condition, *, local_memory, local_pe,
                return_alignment=False, anchor_memory=None, anchor_pe=None,
                click_features=None, reference_directions=None, normalized_memory=None,
                mask_logits=None):
        b, k = patches.shape[:2]
        if k < 1:
            raise ValueError("At least one reference candidate is required")
        if self.training and k != self.candidate_count:
            raise ValueError(f"Expected exactly {self.candidate_count} candidates, got {k}")
        if self.use_match_for_layout:
            if cls_tokens is not None or memory_pe is not None:
                raise ValueError('Click/match layout must not receive legacy CLS or scene PE')
        elif (cls_tokens is None or cls_tokens.shape[:2] != (b, instances)
              or memory_pe is None or memory.shape != memory_pe.shape):
            raise ValueError("Click queries and scene memory must align")
        if memory.shape[0] != b * instances or local_memory.shape != local_pe.shape:
            raise ValueError("Memory must contain one row per clicked instance")
        if local_memory.shape[0] != b * instances:
            raise ValueError('Local memory batch must align with clicked instances')
        if self.crop_scales == 0 and local_memory.shape[1] != 0:
            raise ValueError('Crop-disabled matching must have empty local memory')
        if self.crop_scales and local_memory.shape[1] % self.crop_scales:
            raise ValueError("Local memory must contain all click crop scales")
        width = memory.shape[-1]
        if instance_condition.shape != (b, instances, width):
            raise ValueError("Click conditioning must align with instances")
        if self.use_match_for_layout and return_alignment:
            raise ValueError('Click/match layout has no alignment branch')
        if normalized_memory is not None and (
                self.memory_mode != 'full_scene_click' or normalized_memory.shape != memory.shape):
            raise ValueError('Shared normalized memory requires aligned full_scene_click memory')

        localized = None if self.use_match_for_layout else cls_tokens.reshape(b * instances, -1, width)
        for layer in self.classification_to_memory:
            localized = layer(localized, memory, memory_pe, memory_bias)
        pooled_memory = None
        if self.memory_mode == 'pooled_object' or return_alignment:
            cells = spatial_pool(
                local_memory.reshape(b * instances, self.crop_scales, -1, width), self.grid_side,
            )
            positions = spatial_pool(
                local_pe.reshape(b * instances, self.crop_scales, -1, width), self.grid_side,
            )
            pooled_memory = self.object_norm(torch.cat((localized, (cells + positions).flatten(1, 2)), dim=1))
        if self.memory_mode == 'full_scene_xy':
            object_memory = self.object_norm(memory)
            score_args = (memory_pe, instance_condition.reshape(b * instances, 1, width), memory_bias)
        elif self.memory_mode == 'full_scene_click':
            if click_features is None or click_features.shape != (b, instances, width):
                raise ValueError('full_scene_click needs one interpolated DA3 feature per click')
            object_memory = (self.object_norm(memory) if normalized_memory is None
                             else normalized_memory)
            score_args = (None, click_features.reshape(b * instances, 1, width), memory_bias)
        elif self.memory_mode == 'anchor_view_xy':
            if (anchor_memory is None or anchor_pe is None
                    or anchor_memory.shape != anchor_pe.shape
                    or anchor_memory.shape[0] != b * instances
                    or anchor_memory.shape[-1] != width):
                raise ValueError('anchor_view_xy requires aligned anchor-view memory/PE')
            if memory_bias is not None:
                raise ValueError('Anchor readout does not support an unsliced full-scene bias')
            object_memory = self.object_norm(anchor_memory)
            score_args = (anchor_pe, instance_condition.reshape(b * instances, 1, width), None)
        elif self.memory_mode == 'crop_only_xy':
            object_memory = self.object_norm(local_memory)
            local_bias = None if memory_bias is None else memory_bias[..., -local_memory.shape[1]:]
            score_args = (local_pe, instance_condition.reshape(b * instances, 1, width), local_bias)
        else:
            object_memory = pooled_memory
            score_args = ()
        if self.mask_query is not None:
            if mask_logits is None or memory_bias is not None:
                raise ValueError('Mask-query requires predicted masks and no attention bias')
            score_args = (*score_args, self.mask_query(object_memory, mask_logits))
        elif mask_logits is not None:
            raise ValueError('Predicted mask pooling requires the mask_query opt-in')
        assets = self.pool(patches, reference_directions)
        alignment_logits = None
        if return_alignment:
            if self.alignment_head is None:
                raise ValueError('Alignment output requested without an alignment head')
            alignment_logits = self.alignment_head(
                pooled_memory.reshape(b, instances, -1, width), assets,
            )
        chunks, match_chunks = [], []
        chunk_size = self.chunk_size or k
        for start in range(0, k, chunk_size):
            chunk = assets[:, start:start + chunk_size]
            if self.training and torch.is_grad_enabled() and self.gradient_checkpointing:
                scores = checkpoint(self._score_chunk, chunk, object_memory, *score_args, use_reentrant=False)
            else:
                scores = self._score_chunk(chunk, object_memory, *score_args)
            if self.use_match_for_layout:
                scores, match_tokens = scores
                match_chunks.append(match_tokens)
            chunks.append(scores)
        layout_features = ((match_chunks[0] if len(match_chunks) == 1 else torch.cat(match_chunks, dim=2)) if self.use_match_for_layout
                           else localized.reshape(b, instances, -1, width))
        result = (layout_features, chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=-1))
        return (*result, alignment_logits) if return_alignment else result
