import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from album.model.attention_blocks import MLP, TwoWayAttention


class ReferenceFeatureBank:

    def __init__(self, path, *, views=None, spatial_grid=None):
        self.path = Path(path).resolve()
        self.meta = torch.load(self.path, map_location="cpu", weights_only=False)
        if self.meta.get("schema_version") not in ("dino_front_reference_v1", "dino_front_reference_v2"):
            raise ValueError("Unsupported reference bank schema")
        self.variants = (
            int(self.meta["feature_shape"][1])
            if self.meta["schema_version"] == "dino_front_reference_v2" else 1
        )
        expected_rank = 4 if self.meta["schema_version"] == "dino_front_reference_v2" else 3
        if len(self.meta["feature_shape"]) != expected_rank or self.variants < 1:
            raise ValueError("Invalid reference bank variant dimensions")
        self.dim = int(self.meta["feature_shape"][-1])
        self.count = int(self.meta["feature_shape"][0])
        self._features = None
        self.views = None if views is None else tuple(views)
        self.spatial_grid = None if spatial_grid is None else int(spatial_grid)
        self._view_variants = None
        patches = int(self.meta["feature_shape"][-2])
        if self.views is not None:
            names = self.meta.get("variant_views", [])
            if (expected_rank != 4 or len(names) != self.variants
                    or not self.views or len(set(self.views)) != len(self.views)):
                raise ValueError("Explicit multiview lookup requires labelled view variants")
            self._view_variants = []
            canonical = self.meta.get("canonical_view_variants", {})
            for view in self.views:
                eligible = [i for i, name in enumerate(names) if name == view]
                if not eligible:
                    raise ValueError(f"Reference bank has no {view!r} view")
                first = int(canonical.get(view, eligible[0]))
                if first not in eligible:
                    raise ValueError(f"Canonical variant for {view!r} has the wrong view")
                self._view_variants.append([first] + [i for i in eligible if i != first])
        if self.spatial_grid is not None:
            side = math.isqrt(patches)
            if (self.views is None or self.spatial_grid < 1 or side * side != patches
                    or side % self.spatial_grid):
                raise ValueError("Spatial grid must divide the labelled view's square patch grid")
            patches = self.spatial_grid ** 2
        self.output_patch_shape = (*(() if self.views is None else (len(self.views),)), patches, self.dim)

    def lookup_cpu(self, ids, *, out=None, pin_memory=False, training=False, generator=None):
        if ids.ndim != 2:
            raise ValueError("candidate IDs must have shape (B,K)")
        rows = ids.detach().cpu().long()
        if not rows.shape[1]:
            raise ValueError("Every scene needs at least one candidate")
        if ((rows < 0) | (rows >= self.count)).any():
            raise ValueError("Candidate ID is outside the reference bank")
        if self._features is None:
            path = Path(self.meta["features_npy"])
            self._features = np.load(path if path.is_absolute() else self.path.parent / path, mmap_mode="r")
            if tuple(self._features.shape) != tuple(self.meta["feature_shape"]):
                raise ValueError("Reference feature shape does not match metadata")
        if self.views is not None:
            return self._lookup_views(rows, out=out, pin_memory=pin_memory,
                                      training=training, generator=generator)
        shape = (*rows.shape, *self._features.shape[-2:])
        dtype = torch.from_numpy(np.empty((), dtype=self._features.dtype)).dtype
        if out is None or tuple(out.shape) != shape or out.dtype != dtype:
            out = torch.empty(shape, dtype=dtype, pin_memory=pin_memory)
        features = self._features
        if features.ndim == 4:
            variants = torch.randint(self.variants, rows.shape, generator=generator) if training else torch.zeros_like(rows)
            rows = rows * self.variants + variants
            features = features.reshape(-1, *features.shape[-2:])
        np.take(features, rows.numpy(), axis=0, out=out.numpy(), mode="clip")
        return out

    def _lookup_views(self, rows, *, out, pin_memory, training, generator):
        shape = (*rows.shape, *self.output_patch_shape)
        dtype = torch.from_numpy(np.empty((), dtype=self._features.dtype)).dtype
        if out is None or tuple(out.shape) != shape or out.dtype != dtype:
            out = torch.empty(shape, dtype=dtype, pin_memory=pin_memory)
        if not out.is_contiguous():
            raise ValueError("Multiview lookup requires a contiguous output buffer")
        flat_ids = rows.reshape(-1).numpy()
        output = out.numpy().reshape(len(flat_ids), *self.output_patch_shape)
        features = self._features.reshape(-1, *self._features.shape[-2:])
        for view, variants in enumerate(self._view_variants):
            offsets = (torch.randint(len(variants), (len(flat_ids),), generator=generator).numpy()
                       if training else np.zeros(len(flat_ids), dtype=np.int64))
            indices = flat_ids * self.variants + np.asarray(variants)[offsets]
            for start in range(0, len(flat_ids), 32):
                stop = min(start + 32, len(flat_ids))
                values = np.take(features, indices[start:stop], axis=0)
                if self.spatial_grid is not None:
                    side = math.isqrt(values.shape[-2])
                    grid = self.spatial_grid
                    values = values.reshape(stop - start, grid, side // grid,
                                            grid, side // grid, self.dim)
                    values = values.mean(axis=(2, 4), dtype=np.float32).reshape(
                        stop - start, grid * grid, self.dim,
                    )
                output[start:stop, view] = values
        return out

    def lookup(self, ids, *, device, dtype, training=False):
        return self.lookup_cpu(ids, training=training).to(device=device, dtype=dtype)


class IndependentReferenceMemoryBlock(nn.Module):

    def __init__(self, width, heads, attention_downsample_rate):
        super().__init__()
        self.reference_to_memory = TwoWayAttention(
            width=width,
            heads=heads,
            downsample_rate=attention_downsample_rate,
        )
        self.cross_norm = nn.LayerNorm(width, eps=1e-6)
        self.mlp = MLP(width=width)
        self.mlp_norm = nn.LayerNorm(width, eps=1e-6)

    def forward(self, references, memory, memory_pe, memory_bias=None):
        references = self.cross_norm(
            references
            + self.reference_to_memory(
                references,
                memory + memory_pe,
                memory,
                attn_bias=memory_bias,
            )
        )
        return self.mlp_norm(references + self.mlp(references))


class ReferenceClassificationAttention(nn.Module):

    def __init__(self, width):
        super().__init__()
        self.query_norm = nn.LayerNorm(width, eps=1e-6)
        self.reference_norm = nn.LayerNorm(width, eps=1e-6)
        self.query_proj = nn.Linear(width, width)
        self.key_proj = nn.Linear(width, width)
        self.value_proj = nn.Linear(width, width)
        self.output_proj = nn.Linear(width, width)
        self.cross_norm = nn.LayerNorm(width, eps=1e-6)
        self.mlp = MLP(width=width)
        self.mlp_norm = nn.LayerNorm(width, eps=1e-6)

    def forward(self, cls_tokens, references):
        if cls_tokens.ndim != 3 or references.ndim != 4:
            raise ValueError(
                "CLS tokens must have shape (N,T,C) and references (N,K,R,C)"
            )
        if cls_tokens.shape[1] < 1:
            raise ValueError("The alternating decoder needs at least one CLS token")
        if references.shape[2] < 1:
            raise ValueError("Every candidate needs at least one reference token")
        n, candidates, tokens_per_candidate, width = references.shape
        flat_references = references.reshape(
            n,
            candidates * tokens_per_candidate,
            width,
        )
        query = self.query_proj(self.query_norm(cls_tokens))
        normalized_references = self.reference_norm(flat_references)
        keys = self.key_proj(normalized_references)
        token_logits = torch.einsum(
            "ntc,nrc->ntr",
            query,
            keys,
        ) / math.sqrt(query.shape[-1])
        grouped_logits = token_logits.reshape(
            n,
            cls_tokens.shape[1],
            candidates,
            tokens_per_candidate,
        )
        candidate_logits = torch.logsumexp(grouped_logits, dim=-1) - math.log(
            tokens_per_candidate
        )
        logits = candidate_logits.mean(dim=1)

        weights = token_logits.float().softmax(dim=-1).to(dtype=references.dtype)
        context = torch.einsum(
            "ntr,nrc->ntc",
            weights,
            self.value_proj(normalized_references),
        )
        updated_tokens = self.cross_norm(
            cls_tokens + self.output_proj(context)
        )
        updated_tokens = self.mlp_norm(
            updated_tokens + self.mlp(updated_tokens)
        )
        return updated_tokens, logits


class AlternatingReferenceDecoderLayer(nn.Module):

    def __init__(self, width, heads, attention_downsample_rate, cls_scene_attention=False):
        super().__init__()
        self.reference_to_memory = IndependentReferenceMemoryBlock(
            width,
            heads,
            attention_downsample_rate,
        )
        self.classification_to_reference = ReferenceClassificationAttention(width)
        self.classification_to_memory = (
            IndependentReferenceMemoryBlock(width, heads, attention_downsample_rate)
            if cls_scene_attention else None
        )

    def forward(
        self,
        cls_tokens,
        references,
        memory,
        memory_pe,
        memory_bias=None,
    ):
        if self.classification_to_memory is not None:
            cls_tokens = self.classification_to_memory(
                cls_tokens, memory, memory_pe, memory_bias,
            )
        shape = references.shape
        references = self.reference_to_memory(
            references.flatten(1, 2),
            memory,
            memory_pe,
            memory_bias,
        ).reshape(shape)
        cls_tokens, logits = self.classification_to_reference(
            cls_tokens,
            references,
        )
        return cls_tokens, references, logits


class AlternatingReferenceDecoder(nn.Module):

    def __init__(self, width, layers, heads, attention_downsample_rate, cls_scene_attention=False):
        super().__init__()
        if layers < 1:
            raise ValueError("The alternating decoder needs at least one layer")
        self.layers = nn.ModuleList(
            AlternatingReferenceDecoderLayer(
                width,
                heads,
                attention_downsample_rate,
                cls_scene_attention,
            )
            for _ in range(layers)
        )

    def forward(
        self,
        cls_tokens,
        references,
        memory,
        memory_pe,
        memory_bias=None,
    ):
        if memory.shape != memory_pe.shape:
            raise ValueError("memory and memory_pe shapes must match")
        if (
            cls_tokens.shape[0] != memory.shape[0]
            or references.shape[0] != memory.shape[0]
        ):
            raise ValueError("CLS, reference, and memory batch sizes must match")
        if references.ndim != 4:
            raise ValueError("references must have shape (N,K,R,C)")
        if memory_bias is not None and memory_bias.shape[-1] != memory.shape[1]:
            raise ValueError("memory_bias must cover every memory token")

        logits = None
        for layer in self.layers:
            cls_tokens, references, logits = layer(
                cls_tokens,
                references,
                memory,
                memory_pe,
                memory_bias,
            )
        return cls_tokens, references, logits


class ALBUMReferenceCandidateHead(nn.Module):
    def __init__(
        self,
        input_dim,
        width,
        layers,
        heads,
        attention_downsample_rate,
        candidate_count,
        tokens_per_candidate=1,
        cls_scene_attention=False,
    ):
        super().__init__()
        self.candidate_count = int(candidate_count)
        if self.candidate_count < 1:
            raise ValueError("candidate_count must be positive")
        self.tokens_per_candidate = int(tokens_per_candidate)
        if self.tokens_per_candidate < 1:
            raise ValueError("tokens_per_candidate must be positive")
        self.patch_proj = nn.Linear(input_dim, width)
        self.patch_norm = nn.LayerNorm(width)
        self.pool_query = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.pool_attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.pool_norm = nn.LayerNorm(width)
        self.pool_ffn = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )
        self.output_norm = nn.LayerNorm(width)
        self.alternating_decoder = AlternatingReferenceDecoder(
            width,
            layers,
            heads,
            attention_downsample_rate,
            cls_scene_attention,
        )

    def _pool_attention_mask(self, patch_count, device):
        if self.tokens_per_candidate == 1:
            return None
        side = math.isqrt(patch_count)
        if side * side != patch_count:
            raise ValueError(
                "Multiple reference tokens require a square patch-token grid"
            )
        rows = min(math.isqrt(self.tokens_per_candidate), side)
        while rows > 1 and self.tokens_per_candidate % rows:
            rows -= 1
        columns = self.tokens_per_candidate // rows
        if columns > side:
            raise ValueError(
                "tokens_per_candidate exceeds the available spatial patch regions"
            )
        y, x = torch.meshgrid(
            torch.arange(side, device=device),
            torch.arange(side, device=device),
            indexing="ij",
        )
        region = (y * rows // side) * columns + (x * columns // side)
        return region.reshape(1, patch_count) != torch.arange(
            self.tokens_per_candidate,
            device=device,
        ).reshape(-1, 1)

    def pool(self, patches):
        if (
            patches.ndim != 4
            or patches.shape[2] < 1
            or not torch.isfinite(patches).all()
        ):
            raise ValueError("Reference patches must be finite (B,K,N,C)")
        b, k, n, _ = patches.shape
        x = self.patch_norm(self.patch_proj(patches.reshape(b * k, n, -1)))
        q = self.pool_query.expand(b * k, self.tokens_per_candidate, -1)
        pooled = self.pool_attn(
            q,
            x,
            x,
            attn_mask=self._pool_attention_mask(n, x.device),
            need_weights=False,
        )[0]
        pooled = self.pool_norm(q + pooled)
        pooled = self.output_norm(pooled + self.pool_ffn(pooled))
        return pooled.reshape(b, k, self.tokens_per_candidate, -1)

    def forward(
        self,
        cls_tokens,
        memory,
        memory_pe,
        memory_bias,
        patches,
        instances,
        instance_condition,
    ):
        codes = self.pool(patches)
        b, k, reference_tokens, width = codes.shape
        if k != self.candidate_count:
            raise ValueError(
                f"Expected exactly {self.candidate_count} candidates, got {k}"
            )
        if instance_condition.shape != (b, instances, width):
            raise ValueError("instance_condition must have shape (B,I,C)")
        if memory.shape[0] != b * instances:
            raise ValueError("memory batch must contain one row per instance")
        references = codes[:, None].expand(
            b,
            instances,
            k,
            reference_tokens,
            width,
        ).reshape(
            b * instances,
            k,
            reference_tokens,
            width,
        )
        references = references + instance_condition.reshape(
            b * instances,
            1,
            1,
            width,
        )
        if cls_tokens.shape[:2] != (b, instances) or cls_tokens.shape[-1] != width:
            raise ValueError("cls_tokens must have shape (B,I,T,C)")
        cls_tokens, references, logits = self.alternating_decoder(
            cls_tokens.reshape(b * instances, cls_tokens.shape[2], width),
            references,
            memory,
            memory_pe,
            memory_bias,
        )
        return (
            cls_tokens.reshape(b, instances, -1, width),
            logits.reshape(b, instances, k),
        )


def candidate_targets(ids, gt_ids):
    if ids.ndim != 2 or gt_ids.ndim != 2 or ids.shape[0] != gt_ids.shape[0]:
        raise ValueError("Invalid candidate/GT shapes")
    matches = ids[:, None, :] == gt_ids[:, :, None]
    if not (matches.sum(-1) == 1).all():
        raise ValueError("Each GT asset must occur exactly once in the candidate bank")
    return matches.long().argmax(-1)


def predicted_asset_ids(predictions):
    index = predictions["cls_logits"].argmax(-1)
    ids = predictions.get("candidate_ids")
    return index if ids is None else ids.gather(1, index)


def bind_reference_bank(model, path):
    head = model.instance_latent_decoder
    if head.reference_candidates is None:
        raise ValueError("Cannot bind references to a fixed-bank classifier")
    online = getattr(model, "reference_encoder", None) is not None
    bank_type = ReferenceFeatureBank
    if online:
        from .reference_encoder import ReferenceImageBank
        bank_type = ReferenceImageBank
    options = dict(getattr(head, "reference_bank_options", {}))
    if not online and options.get('views') is None and head.reference_bank is not None:
        options['views'] = head.reference_bank.views
    bank = bank_type(path, **options)
    if bank.dim != head.reference_candidates.patch_proj.in_features:
        raise ValueError("Reference feature width differs from trained pooler")
    if not online and head.reference_bank is not None:
        for key in ("encoder", "weights_sha256", "input_size", "normalization", "view"):
            if bank.meta.get(key) != head.reference_bank.meta.get(key):
                raise ValueError(f"Reference encoder/preprocessing mismatch: {key}")
    if getattr(head,'layout_query_protocol','legacy_match_v1')=='canonical_rgb_xyz_direction_vit3_v1':
        from .canonical_layout import CanonicalLayoutCache
        cache=CanonicalLayoutCache(head.canonical_layout_cache)
        matches=[key for key,value in cache.banks.items() if value['meta']['asset_uids']==bank.meta.get('asset_uids')]
        cache.close()
        if len(matches)!=1:raise ValueError('External classifier bank needs an identity-matched canonical layout cache')
        head._canonical_bound_bank_id=matches[0]
        head.reference_bank=bank
        return
    if not getattr(head, 'layout_projection_enabled', True):
        head.reference_bank = bank
        return
    meta_path = Path(bank.meta["projection_meta"])
    if not meta_path.is_absolute():
        meta_path = bank.path.parent / meta_path
    projection = torch.load(meta_path, map_location="cpu", weights_only=False)
    res = head.layout_shape_projection_res
    if projection.get('schema_version') in ('orthographic_orbit_depth_rgb_v1', 'perspective_rgb_nocs_ray_v1'):
        raise ValueError('Legacy orbit projection libraries are not supported')
    if (projection.get("schema_version") != "proj_depth_rgb_v3_mesh_raster"
            or tuple(projection["depth_shape"]) != (bank.count, 3, res, res)
            or tuple(projection["rgb_shape"]) != (bank.count, 3, 3, res, res)):
        raise ValueError("External bank needs aligned front/top/right layout projections")
    def projection_file(key):
        value = Path(projection[key])
        return str((value if value.is_absolute() else meta_path.parent / value).resolve())

    depth_path, rgb_path = projection_file("depth_npy"), projection_file("rgb_npy")
    head.reference_bank = bank
    head._projection_bank_count = bank.count
    head._proj_depth_path = depth_path
    head._proj_rgb_path = rgb_path
    head._proj_depth_mm = head._proj_rgb_mm = None
    head._projection_libraries = None
    head._orbit_projection_banks = None
    head._orthographic_orbit_banks = None
    head._orbit_projection_mixed = False


def dynamic_classifier_loss(predictions, batch):
    logits = predictions["candidate_logits"].float()
    target = candidate_targets(predictions["candidate_ids"], batch["gt_id"])
    if "target_candidate_index" in batch and not torch.equal(target, batch["target_candidate_index"]):
        raise ValueError("Stale local candidate labels")
    loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
    correct = logits.argmax(-1).eq(target)
    top5 = logits.topk(min(5, logits.shape[-1]), -1).indices.eq(target[..., None]).any(-1)
    result = {"loss_cls": loss, "loss_classification_flat": loss.detach(),
              "debug_cls_acc": correct.float().mean(), "debug_cls_acc5": top5.float().mean(),
              "debug_cls_candidate_count": logits.new_tensor(logits.shape[-1]),
              "acc_classification": correct.float().mean(),
              "acc_classification_flat": correct.float().mean(),
              "loss_classification": loss.detach()}
    unseen = batch.get("target_unseen_asset")
    if unseen is not None and not torch.is_grad_enabled():
        if unseen.shape != target.shape:
            raise ValueError("Seen/unseen labels must align with target instances")
        for name, mask in (("unseen", unseen.bool()), ("seen", ~unseen.bool())):
            prefix = f"asset_eval_{name}_classification"
            result[f"{prefix}_count"] = mask.sum().detach().float()
            result[f"{prefix}_correct_sum"] = (correct & mask).sum().detach().float()
    return result
