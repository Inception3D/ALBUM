import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .reference_bank import ReferenceFeatureBank


DINOV3_SMALL = 'dinov3_vits16'


def reference_image_buffer(out, count, *, pin_memory=False, timings=None):
    started = perf_counter()
    if (out is None or out.device.type != 'cpu' or out.dtype != torch.float16
            or out.ndim != 4 or tuple(out.shape[1:]) != (3, 224, 224)
            or len(out) < count or not out.is_contiguous()
            or (pin_memory and not out.is_pinned())):
        out = torch.empty((count, 3, 224, 224), dtype=torch.float16, pin_memory=pin_memory)
    if timings is not None:
        timings['reference_allocate_s'] = timings.get('reference_allocate_s', 0.) + perf_counter() - started
    return out[:count]


def dinov3_small_config(path):
    path = Path(path).expanduser().resolve()
    config = json.loads((path / 'config.json').read_text())
    expected = dict(model_type='dinov3_vit', hidden_size=384, patch_size=16,
                    num_hidden_layers=12, num_attention_heads=6, num_register_tokens=4,
                    num_channels=3, intermediate_size=1536, use_gated_mlp=False)
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f'Expected DINOv3 ViT-S/16: {key}={value}, got {config.get(key)}')
    if config.get('attention_dropout', 0) or config.get('drop_path_rate', 0):
        raise ValueError('Packed references require deterministic DINOv3 attention/blocks')
    if not (path / 'model.safetensors').is_file():
        raise FileNotFoundError(path / 'model.safetensors')
    return config


def augment_rgb(image, seed, background=1.0):
    from torchvision.transforms import functional as TF
    generator = torch.Generator().manual_seed(int(seed))
    order = torch.randperm(4, generator=generator)
    factors = [float(torch.empty(()).uniform_(lo, hi, generator=generator))
               for lo, hi in ((.8, 1.2), (.8, 1.2), (.9, 1.1))]
    for i in order.tolist():
        if i < 3:
            image = (TF.adjust_brightness, TF.adjust_contrast, TF.adjust_saturation)[i](image, factors[i])
    scale = float(torch.empty(()).uniform_(.9, .95, generator=generator))
    shift = torch.empty(2).uniform_(-.025, .025, generator=generator)
    theta = image.new_tensor([[1 / scale, 0, shift[0]], [0, 1 / scale, shift[1]]])
    grid = F.affine_grid(theta[None], (1, *image.shape), align_corners=False)
    return (F.grid_sample(image[None] - background, grid, mode='bilinear', padding_mode='zeros',
                          align_corners=False)[0] + background).clamp(0, 1)


class ReferenceImageBank(ReferenceFeatureBank):
    batch_key = 'reference_images'
    prefetch_dtype = torch.float16

    def __init__(self, path, *, views=None, spatial_grid=4):
        self.path = Path(path).resolve()
        meta = torch.load(self.path, map_location='cpu', weights_only=False)
        if meta.get('schema_version') == 'native_metric_orbit_reference_rgb_v1':
            self.meta = meta
            if meta.get('usage') != 'classification_reference_only':
                raise ValueError('Native orbit RGB must be classification-only')
            self.count = int(meta['count'])
            self.physical_views = tuple(meta['views'])
            self.views = self.physical_views if views is None else tuple(views)
            if (len(self.physical_views) != 3 or len(set(self.physical_views)) != 3
                    or len(self.views) != 3 or set(self.views) != set(self.physical_views)):
                raise ValueError('Native reference lookup requires its three labelled orbit views')
            if list(meta['code_ids']) != list(range(self.count)) or len(meta['names']) != self.count:
                raise ValueError('Native reference rows must preserve contiguous asset IDs')
            if 'encoder_dim' not in meta:
                raise ValueError('Native RGB manifest needs run-local encoder_dim and encoder settings')
            self.dim = int(meta['encoder_dim'])
            if self.dim < 1:
                raise ValueError('Invalid online reference encoder dimension')
            self.spatial_grid = int(spatial_grid)
            patch_side = 14 if meta.get('encoder') == DINOV3_SMALL else 16
            if (not 1 <= self.spatial_grid <= patch_side
                    or (patch_side == 16 and patch_side % self.spatial_grid)):
                raise ValueError('Invalid reference spatial pooling grid')
            variants = int(meta.get('augmentation_variants_per_view', 1))
            if variants not in (1, 4):
                raise ValueError('Only canonical or four-variant RGB augmentation is supported')
            self.variants = 3 * variants
            self._view_variants = [list(range(variants)) for _ in self.views]
            projection, projection_path = meta, self.path
            self.augmentation_background = 0.0
        else:
            views = ('front', 'top', 'right') if views is None else views
            super().__init__(path, views=views, spatial_grid=spatial_grid)
            self.physical_views = ('front', 'top', 'right')
            self.augmentation_background = 1.0
            projection_path = Path(self.meta['projection_meta'])
            if not projection_path.is_absolute():
                projection_path = self.path.parent / projection_path
            projection = torch.load(projection_path, map_location='cpu', weights_only=False)
            if projection['schema_version'] != 'proj_depth_rgb_v3_mesh_raster':
                raise ValueError('Legacy online references require canonical RGB projections')
        self.output_patch_shape = (len(self.views), 3, 224, 224)
        self.rgb_path = Path(projection['rgb_npy'])
        if not self.rgb_path.is_absolute():
            self.rgb_path = projection_path.parent / self.rgb_path
        self.rgb_shape = tuple(projection['rgb_shape'])
        if self.rgb_shape[:3] != (self.count, 3, 3):
            raise ValueError('RGB projection rows/views differ from the reference codebook')
        self._rgb = None
        self.augmentation_seed = int(self.meta.get('augmentation_seed', 42))
        self._direction_tables = {}

    def load_directions(self):
        if self.meta.get('schema_version') != 'native_metric_orbit_reference_rgb_v1':
            raise ValueError('Direction encoding requires native reference camera metadata')
        path = Path(self.meta['camera_manifest'])
        if not path.is_absolute():
            path = self.path.parent / path
        rows = []
        with path.open() as stream:
            for index, line in enumerate(stream):
                row = json.loads(line)
                if index >= self.count or row['code_id'] != index:
                    raise ValueError('Reference camera rows must match contiguous asset IDs')
                if 'asset_uids' in self.meta and row['asset_uid'] != self.meta['asset_uids'][index]:
                    raise ValueError('Reference camera asset identity differs from RGB manifest')
                if len(row['cameras']) != 3:
                    raise ValueError('Expected three reference cameras per asset')
                directions = []
                for view, camera in enumerate(row['cameras']):
                    direction = np.asarray(camera['target_xyz_m']) - np.asarray(camera['eye_xyz_m'])
                    norm = np.linalg.norm(direction)
                    if not np.isfinite(direction).all() or norm <= 1e-8:
                        raise ValueError('Invalid reference camera direction')
                    direction = direction / norm
                    optical_axis = np.asarray(camera['camera_to_world_opencv'])[:3, 2]
                    if not np.allclose(direction, optical_axis, atol=1e-5):
                        raise ValueError('Reference camera direction disagrees with OpenCV optical axis')
                    if 'azimuths_deg' in self.meta and not np.isclose(
                        camera['azimuth_from_front_deg'], self.meta['azimuths_deg'][view]
                    ):
                        raise ValueError('Reference camera view order differs from RGB views')
                    directions.append(direction)
                rows.append(directions)
        if len(rows) != self.count:
            raise ValueError('Incomplete reference camera manifest')
        table = torch.from_numpy(np.asarray(rows, dtype=np.float32))
        return table[:, [self.physical_views.index(view) for view in self.views]]

    def lookup_directions(self, ids, *, device, dtype):
        key = str(torch.device(device))
        if key not in self._direction_tables:
            if 'cpu' not in self._direction_tables:
                self._direction_tables['cpu'] = self.load_directions()
            self._direction_tables[key] = self._direction_tables['cpu'].to(device)
        return self._direction_tables[key][ids.to(device=device, dtype=torch.long)].to(dtype)

    def lookup_cpu(self, ids, *, out=None, pin_memory=False, training=False, generator=None):
        rows = ids.detach().cpu().long()
        if rows.ndim != 2 or not rows.shape[1] or (rows < 0).any() or (rows >= self.count).any():
            raise ValueError('Expected valid (B,K) reference asset IDs')
        if self._rgb is None:
            self._rgb = np.load(self.rgb_path, mmap_mode='r')
            if self._rgb.shape != self.rgb_shape or self._rgb.dtype != np.uint8:
                raise ValueError('Invalid RGB projection storage')
        shape = (*rows.shape, *self.output_patch_shape)
        if out is None or tuple(out.shape) != shape or out.dtype != torch.float16:
            out = torch.empty(shape, dtype=torch.float16, pin_memory=pin_memory)
        flat = rows.reshape(-1)
        dest = out.reshape(len(flat), *self.output_patch_shape)
        for view_index, (view, variants) in enumerate(zip(self.views, self._view_variants)):
            physical_view = self.physical_views.index(view)
            variant_offsets = (torch.randint(len(variants), (len(flat),), generator=generator)
                               if training else torch.zeros(len(flat), dtype=torch.long))
            for start in range(0, len(flat), 32):
                selected = flat[start:start + 32]
                images = torch.from_numpy(np.array(self._rgb[selected.numpy(), physical_view], copy=True)).float().div_(255)
                images = F.interpolate(images, size=(224, 224), mode='bicubic', align_corners=False, antialias=True).clamp_(0, 1)
                for j, code in enumerate(selected.tolist()):
                    variant = int(variant_offsets[start + j])
                    if variant:
                        if len(variants) != 4:
                            raise ValueError('Only existing canonical or four-variant RGB augmentation banks are supported')
                        images[j] = augment_rgb(images[j], self.augmentation_seed + variant * self.count + code,
                                                self.augmentation_background)
                dest[start:start + len(selected), view_index].copy_(images)
        return out

    def image_keys(self, ids, *, training=False, generator=None):
        rows = ids.detach().cpu().long()
        if rows.ndim != 2 or not rows.shape[1] or (rows < 0).any() or (rows >= self.count).any():
            raise ValueError('Expected valid (B,K) reference asset IDs')
        keys = []
        for view, variants in zip(self.views, self._view_variants):
            if len(variants) not in (1, 4):
                raise ValueError('Only canonical or four-variant RGB banks are supported')
            offsets = (torch.randint(len(variants), (rows.numel(),), generator=generator)
                       if training else torch.zeros(rows.numel(), dtype=torch.long))
            physical_view = self.physical_views.index(view)
            keys.append((rows * 3 + physical_view) * 4 + offsets.reshape_as(rows))
        return torch.stack(keys, dim=-1)

    def images_for_keys(self, keys, *, out=None, timings=None):
        started = perf_counter()
        if self._rgb is None:
            self._rgb = np.load(self.rgb_path, mmap_mode='r')
            if self._rgb.shape != self.rgb_shape or self._rgb.dtype != np.uint8:
                raise ValueError('Invalid RGB projection storage')
        if timings is not None:
            timings['reference_read_s'] = timings.get('reference_read_s', 0.) + perf_counter() - started
        output = reference_image_buffer(out, len(keys), timings=timings)
        for start in range(0, len(keys), 32):
            key = keys[start:start + 32]
            codes, views, variants = key // 12, (key // 4) % 3, key % 4
            started = perf_counter()
            pixels = self._rgb[codes.numpy(), views.numpy()]
            if timings is not None:
                timings['reference_read_s'] = timings.get('reference_read_s', 0.) + perf_counter() - started
            started = perf_counter()
            images = torch.from_numpy(pixels).float().div_(255)
            images = F.interpolate(images, size=(224, 224), mode='bicubic', align_corners=False, antialias=True).clamp_(0, 1)
            if timings is not None:
                timings['reference_resize_s'] = timings.get('reference_resize_s', 0.) + perf_counter() - started
            started = perf_counter()
            for j, (code, variant) in enumerate(zip(codes.tolist(), variants.tolist())):
                if variant:
                    images[j] = augment_rgb(images[j], self.augmentation_seed + variant * self.count + code,
                                            self.augmentation_background)
            if timings is not None:
                timings['reference_augment_s'] = timings.get('reference_augment_s', 0.) + perf_counter() - started
            started = perf_counter()
            output[start:start + len(key)].copy_(images)
            if timings is not None:
                timings['reference_write_s'] = timings.get('reference_write_s', 0.) + perf_counter() - started
        return output

    def lookup_packed_cpu(self, ids, *, out=None, pin_memory=False, training=False, generator=None,
                          timings=None):
        keys = self.image_keys(ids, training=training, generator=generator)
        unique, inverse = keys.unique(sorted=True, return_inverse=True)
        out = reference_image_buffer(out, len(unique), pin_memory=pin_memory, timings=timings)
        self.images_for_keys(unique, out=out, timings=timings)
        return out, inverse.reshape_as(keys)


class ReferenceAttentionPool(nn.Module):

    def __init__(self, width, tokens, heads):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, tokens, width) * .02)
        self.query_norm = nn.LayerNorm(width)
        self.patch_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=0., batch_first=True)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.output_norm = nn.LayerNorm(width)

    def forward(self, patches):
        queries = self.queries.expand(len(patches), -1, -1)
        memory = self.patch_norm(patches)
        values, _ = self.attention(self.query_norm(queries), memory, memory, need_weights=False)
        pooled = queries + values
        return self.output_norm(pooled + self.ffn(self.ffn_norm(pooled)))


class ALBUMReferenceEncoder(nn.Module):
    def __init__(self, *, name, weights, hub_dir, initialization, grid_side=4, chunk_size=0,
                 gradient_checkpointing=False, pooling='average'):
        super().__init__()
        if initialization not in ('pretrained', 'random') or chunk_size < 0:
            raise ValueError('Invalid online reference encoder initialization/chunk size')
        self.is_dinov3 = name == DINOV3_SMALL
        if self.is_dinov3:
            from safetensors.torch import load_file
            from transformers import DINOv3ViTConfig, DINOv3ViTModel
            model_path = Path(weights).expanduser().resolve()
            config = DINOv3ViTConfig.from_dict(dinov3_small_config(model_path))
            config.pos_embed_shift = config.pos_embed_jitter = config.pos_embed_rescale = None
            config._attn_implementation = 'sdpa'
            with torch.random.fork_rng(devices=[]):
                self.vit = DINOv3ViTModel(config)
            if initialization == 'pretrained':
                self.vit.load_state_dict(load_file(str(model_path / 'model.safetensors')), strict=True)
            self.embed_dim = config.hidden_size
        else:
            hub_dir = Path(hub_dir).expanduser()
            if not (hub_dir / 'hubconf.py').is_file():
                raise FileNotFoundError(hub_dir)
            with torch.random.fork_rng(devices=[]):
                self.vit = torch.hub.load(str(hub_dir), name, source='local', pretrained=False)
            if initialization == 'pretrained':
                state = torch.load(str(Path(weights).expanduser()), map_location='cpu', weights_only=True)
                self.vit.load_state_dict(state, strict=True)
            self.embed_dim = self.vit.embed_dim
        self.vit.requires_grad_(True)
        self.initialization = initialization
        self.chunk_size = int(chunk_size)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.grid_side = int(grid_side)
        if self.grid_side < 1:
            raise ValueError('Reference pooling grid must be positive')
        if pooling not in ('average', 'attention'):
            raise ValueError(f'Unknown reference pooling: {pooling}')
        self.pooling = pooling
        self.pool = None
        if pooling == 'attention':
            with torch.random.fork_rng(devices=[]):
                self.pool = ReferenceAttentionPool(self.embed_dim, self.grid_side ** 2,
                                                  config.num_attention_heads if self.is_dinov3 else 8)
        self.register_buffer('mean', torch.tensor([.485, .456, .406])[None, :, None, None], persistent=False)
        self.register_buffer('std', torch.tensor([.229, .224, .225])[None, :, None, None], persistent=False)

    def _encode_patches(self, images):
        images = (images.float() - self.mean) / self.std
        if self.is_dinov3:
            prefix = 1 + self.vit.config.num_register_tokens
            tokens = self.vit(pixel_values=images).last_hidden_state[:, prefix:]
        else:
            tokens = self.vit.forward_features(images)['x_norm_patchtokens']
        return tokens

    def _pool_patches(self, tokens):
        if self.pool is not None:
            return self.pool(tokens)
        side = int(tokens.shape[1] ** .5)
        if (side * side != tokens.shape[1] or side < self.grid_side
                or (not self.is_dinov3 and side % self.grid_side)):
            raise ValueError('Invalid reference patch grid for spatial pooling')
        cells = F.adaptive_avg_pool2d(tokens.transpose(1, 2).reshape(len(tokens), -1, side, side), self.grid_side)
        return cells.flatten(2).transpose(1, 2)

    def _encode(self, images):
        return self._pool_patches(self._encode_patches(images))

    def forward_patches(self, patches, image_indices, tail_images=None):
        if self.vit.training or any(p.requires_grad for p in self.vit.parameters()):
            raise ValueError('Patch caching requires a permanently frozen/eval reference ViT')
        expected_patches = 196 if self.is_dinov3 else 256
        if patches.ndim != 3 or patches.shape[1:] != (expected_patches, self.embed_dim):
            raise ValueError('Cached patches must contain the complete unpooled ViT grid')
        if image_indices.ndim != 3 or image_indices.shape[-1] != 3 or image_indices.dtype != torch.long:
            raise ValueError('Cached patch indices must be int64 (B,K,3)')
        if patches.requires_grad:
            raise ValueError('Frozen reference patches must not have an autograd history')
        if self.chunk_size == 0:
            tokens = self._pool_patches(patches).index_select(0, image_indices.reshape(-1))
            return tokens.reshape(*image_indices.shape[:2], 3, self.grid_side ** 2, self.embed_dim)
        chunk_size = self.chunk_size or len(patches)
        remainder = len(patches) % chunk_size
        if remainder and (tail_images is None or tail_images.shape != (remainder, 3, 224, 224)):
            raise ValueError('The final partial ViT chunk requires its original RGB inputs')
        encoded = []
        for chunk in patches.split(chunk_size):
            encoded.append(self._encode(tail_images) if len(chunk) < chunk_size
                           else self._pool_patches(chunk))
        tokens = encoded[0] if len(encoded) == 1 else torch.cat(encoded)
        tokens = tokens.index_select(0, image_indices.reshape(-1))
        return tokens.reshape(*image_indices.shape[:2], 3, self.grid_side ** 2, self.embed_dim)

    def gradient_probe_names(self):
        if self.is_dinov3:
            last = len(self.vit.layer) - 1
            names = ('vit.embeddings.patch_embeddings.weight', 'vit.layer.0.attention.q_proj.weight',
                     f'vit.layer.{last}.attention.q_proj.weight', 'vit.norm.weight')
        else:
            last = len(self.vit.blocks) - 1
            names = ('vit.patch_embed.proj.weight', 'vit.blocks.0.attn.qkv.weight',
                     f'vit.blocks.{last}.attn.qkv.weight', 'vit.norm.weight')
        return names + (() if self.pool is None else
                        ('pool.queries', 'pool.attention.in_proj_weight', 'pool.ffn.0.weight'))

    def forward(self, images, image_indices=None):
        if image_indices is None:
            if images.ndim != 6 or images.shape[2:] != (3, 3, 224, 224):
                raise ValueError('Reference images must be (B,K,3 views,3 RGB,224,224)')
            batch, candidates = images.shape[:2]
            flat = images.flatten(0, 2)
        else:
            if images.ndim != 4 or images.shape[1:] != (3, 224, 224):
                raise ValueError('Packed reference images must be (unique_images,3,224,224)')
            if image_indices.ndim != 3 or image_indices.shape[-1] != 3 or image_indices.dtype != torch.long:
                raise ValueError('Reference image indices must be int64 (B,K,3)')
            if self.training and self.is_dinov3 and any(
                getattr(self.vit.config, key) is not None
                for key in ('pos_embed_shift', 'pos_embed_jitter', 'pos_embed_rescale')
            ):
                raise ValueError('Packed references require deterministic DINOv3 RoPE')
            if self.training and any(
                isinstance(m, nn.modules.batchnorm._BatchNorm)
                or (isinstance(m, nn.Dropout) and m.p > 0)
                or any(isinstance(getattr(m, k, None), (int, float)) and getattr(m, k) > 0
                       for k in ('attn_drop', 'drop_prob', 'sample_drop_ratio', 'dropout'))
                for m in self.vit.modules()
            ):
                raise ValueError('Packed references require a deterministic reference encoder')
            batch, candidates = image_indices.shape[:2]
            flat = images
        encoded = []
        chunk_size = self.chunk_size or len(flat)
        for start in range(0, len(flat), chunk_size):
            chunk = flat[start:start + chunk_size]
            if self.training and torch.is_grad_enabled() and self.gradient_checkpointing:
                encoded.append(checkpoint(self._encode, chunk, use_reentrant=False))
            else:
                encoded.append(self._encode(chunk))
        tokens = encoded[0] if len(encoded) == 1 else torch.cat(encoded)
        if image_indices is not None:
            tokens = tokens.index_select(0, image_indices.reshape(-1))
        return tokens.reshape(batch, candidates, 3, self.grid_side ** 2, self.embed_dim)
