import hashlib
import inspect
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .bank_routing import bank_groups
from .reference_encoder import ReferenceImageBank, augment_rgb, reference_image_buffer


SCHEMA = 'frozen_reference_vit_patches_v1'


def normalization_fingerprint(encoder):
    return dict(mean=encoder.mean.flatten().cpu().tolist(), std=encoder.std.flatten().cpu().tolist())


def module_sha256(module):
    digest = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def bank_fingerprint(bank):
    rgb = bank.rgb_path.resolve()
    stat = rgb.stat()
    return dict(manifest_sha256=hashlib.sha256(bank.path.read_bytes()).hexdigest(),
                rgb_path=str(rgb), rgb_size=stat.st_size, rgb_mtime_ns=stat.st_mtime_ns,
                preprocessing_sha256=hashlib.sha256((inspect.getsource(augment_rgb)
                    + inspect.getsource(ReferenceImageBank.images_for_keys)).encode()).hexdigest())


def patch_buffer(out, count, shape, *, pin_memory=False, timings=None):
    started = perf_counter()
    if (out is None or out.device.type != 'cpu' or out.dtype != torch.float32
            or tuple(out.shape[1:]) != tuple(shape) or len(out) < count
            or not out.is_contiguous() or (pin_memory and not out.is_pinned())):
        out = torch.empty((count, *shape), dtype=torch.float32, pin_memory=pin_memory)
    if timings is not None:
        timings['reference_allocate_s'] = timings.get('reference_allocate_s', 0.) + perf_counter() - started
    return out[:count]


class FrozenReferencePatchBank:
    batch_key = 'reference_patch_features'
    prefetch_dtype = torch.float32
    packed = True

    def __init__(self, source, path, encoder, *, amp_dtype, allow_tf32):
        if encoder.vit.training or any(p.requires_grad for p in encoder.vit.parameters()):
            raise ValueError('A frozen patch bank cannot replace a trainable ViT')
        root = Path(path)
        self.source = source
        self.banks = getattr(source, 'banks', {'0': source})
        self.views, self.variants = source.views, source.variants
        self.shape = (196 if encoder.is_dinov3 else 256, encoder.embed_dim)
        self.chunk_size = encoder.chunk_size
        if self.chunk_size < 0:
            raise ValueError('Frozen patch pooling chunk size must be nonnegative')
        self.tail_rgb_capacity = max(0, self.chunk_size - 1)
        self.cache_chunk_sizes = {}
        self.tables, self.variant_counts = {}, {}
        fingerprint = module_sha256(encoder.vit)
        import transformers
        for key, bank in self.banks.items():
            manifest = json.loads((root / f'bank_{key}.json').read_text())
            if (manifest['schema'] != SCHEMA or manifest['encoder_sha256'] != fingerprint
                    or manifest['bank'] != bank_fingerprint(bank)
                    or manifest['amp_dtype'] != amp_dtype
                    or manifest['allow_tf32'] != bool(allow_tf32)
                    or manifest['normalization'] != normalization_fingerprint(encoder)
                    or int(manifest['chunk_size']) < 1
                    or (self.chunk_size > 0 and manifest['chunk_size'] != self.chunk_size)
                    or manifest['torch_version'] != torch.__version__
                    or manifest['transformers_version'] != transformers.__version__):
                raise ValueError(f'Frozen patch cache fingerprint mismatch for bank {key}')
            count = int(manifest['variants_per_view'])
            if count not in (1, 4) or any(len(v) != count for v in bank._view_variants):
                raise ValueError('Cached augmentation variants differ from RGB reader')
            table = np.load(root / manifest['file'], mmap_mode='r')
            if table.dtype != np.float32 or table.shape != (bank.count * 3 * count, *self.shape):
                raise ValueError('Frozen patch cache must be complete and lossless float32')
            self.tables[key], self.variant_counts[key] = table, count
            self.cache_chunk_sizes[key] = int(manifest['chunk_size'])

    def prefetch_buffer(self, out, count, **kwargs):
        return patch_buffer(out, count, self.shape, **kwargs)

    def lookup_packed_cpu(self, ids, *, bank_ids=None, out=None, pin_memory=False,
                          training=False, generator=None, timings=None, tail_out=None):
        started = perf_counter()
        rows = ids.detach().cpu().long()
        if hasattr(self.source, 'banks'):
            groups = bank_groups(bank_ids, len(rows), self.banks)
        else:
            groups = [('0', torch.arange(len(rows)))]
        parts, offset = [], 0
        for key, indices in groups:
            bank = self.banks[key]
            if hasattr(self.source, 'banks'):
                keys = torch.cat([bank.image_keys(rows[i:i + 1], training=training, generator=generator)
                                  for i in indices.tolist()])
            else:
                keys = bank.image_keys(rows, training=training, generator=generator)
            unique, inverse = keys.unique(sorted=True, return_inverse=True)
            parts.append((key, unique, indices, inverse.reshape_as(keys) + offset))
            offset += len(unique)
        if timings is not None:
            timings['reference_index_s'] = perf_counter() - started
        out = self.prefetch_buffer(out, offset, pin_memory=pin_memory, timings=timings)
        tail_count = offset % self.chunk_size if self.chunk_size else 0
        tail_start = offset - tail_count
        tail = reference_image_buffer(tail_out, tail_count, pin_memory=pin_memory)
        image_indices = torch.empty((*rows.shape, 3), dtype=torch.long)
        offset = 0
        for key, unique, indices, inverse in parts:
            variants = self.variant_counts[key]
            if variants == 1 and (unique % 4).any():
                raise ValueError('Canonical cache received an augmented image key')
            positions = (unique // 4) * variants + unique % 4
            started = perf_counter()
            table = self.tables[key]
            if positions.numel() and (positions.min() < 0 or positions.max() >= len(table)):
                raise IndexError(f'Reference image key outside cache bank {key}')
            np.take(table, positions.numpy(), axis=0,
                    out=out[offset:offset + len(unique)].numpy(), mode='clip')
            if timings is not None:
                timings['reference_read_s'] = timings.get('reference_read_s', 0.) + perf_counter() - started
            first_tail = max(0, tail_start - offset)
            if first_tail < len(unique):
                self.banks[key].images_for_keys(unique[first_tail:],
                    out=tail[offset + first_tail - tail_start:offset + len(unique) - tail_start],
                    timings=timings)
            image_indices.index_copy_(0, indices, inverse)
            offset += len(unique)
        return out, image_indices, tail
