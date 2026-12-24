import json
from pathlib import Path

import torch

from .bank_routing import bank_groups
from .frozen_reference_cache import FrozenReferencePatchBank


class MixedFrozenReferencePatchBank:
    batch_key = FrozenReferencePatchBank.batch_key
    prefetch_dtype = FrozenReferencePatchBank.prefetch_dtype
    packed = True
    tail_rgb_capacity = 0

    def __init__(self, rgb, white, *, white_probability=0.5, audit_path=None):
        if not 0 <= white_probability <= 1:
            raise ValueError('White-reference probability must be in [0, 1]')
        if rgb.chunk_size or white.chunk_size:
            raise ValueError('Mixed frozen references require full-batch pooling, chunk_size=0')
        if set(rgb.banks) != set(white.banks):
            raise ValueError('RGB and white references must cover the same libraries')
        if rgb.shape != white.shape or rgb.views != white.views:
            raise ValueError('RGB and white reference token/view shapes differ')
        for key, original in rgb.banks.items():
            alternate = white.banks[key]
            if not alternate.meta.get('white_mesh', False):
                raise ValueError(f'Alternate reference bank {key} is not a white-mesh bank')
            for field in ('count', 'code_ids', 'names', 'asset_uids', 'views', 'azimuths_deg'):
                if field not in original.meta or original.meta[field] != alternate.meta.get(field):
                    raise ValueError(f'RGB/white asset or view mismatch: bank {key}, {field}')
            codes = torch.arange(original.count)
            directions = original.lookup_directions(codes, device='cpu', dtype=torch.float32)
            white_directions = alternate.lookup_directions(codes, device='cpu', dtype=torch.float32)
            if not torch.allclose(directions, white_directions, atol=1e-6, rtol=0):
                raise ValueError(f'RGB/white camera directions differ in bank {key}')
        self.rgb, self.white = rgb, white
        self.white_probability = float(white_probability)
        self.banks, self.views, self.shape = rgb.banks, rgb.views, rgb.shape
        self.variants = max(rgb.variants, white.variants)
        self.audit_path = Path(audit_path) if audit_path is not None else None
        self.selection_totals = dict(batches=0, white_candidates=0, total_candidates=0)

    def prefetch_buffer(self, out, count, **kwargs):
        return self.rgb.prefetch_buffer(out, count, **kwargs)

    def lookup_packed_cpu(self, ids, *, bank_ids=None, out=None, pin_memory=False,
                          training=False, generator=None, timings=None, tail_out=None, appearance_out=None):
        if not training or self.white_probability == 0:
            if appearance_out is not None:appearance_out.zero_()
            return self.rgb.lookup_packed_cpu(ids, bank_ids=bank_ids, out=out,
                pin_memory=pin_memory, training=training, generator=generator,
                timings=timings, tail_out=tail_out)
        if self.white_probability == 1:
            if appearance_out is not None:appearance_out.fill_(True)
            return self.white.lookup_packed_cpu(ids, bank_ids=bank_ids, out=out,
                pin_memory=pin_memory, training=training, generator=generator,
                timings=timings, tail_out=tail_out)

        rows = ids.detach().cpu().long()
        if rows.ndim != 2 or not rows.numel():
            raise ValueError('Mixed references expect nonempty (scenes, candidates) IDs')
        list(bank_groups(bank_ids, len(rows), self.banks))
        libraries = torch.as_tensor(bank_ids).cpu().long()[:, None].expand_as(rows).reshape(-1)
        selected_white = torch.rand(rows.shape, generator=generator) < self.white_probability
        if appearance_out is not None:appearance_out.copy_(selected_white)
        mask = selected_white.reshape(-1)
        flat_ids = rows.reshape(-1, 1)
        capacity = rows.numel() * len(self.views)
        out = self.prefetch_buffer(out, capacity, pin_memory=pin_memory, timings=timings)
        indices = torch.empty((rows.numel(), 1, len(self.views)), dtype=torch.long)
        offset = 0
        for selected, cache in ((~mask, self.rgb), (mask, self.white)):
            positions = selected.nonzero(as_tuple=True)[0]
            if not len(positions):
                continue
            features, packed_indices, tail = cache.lookup_packed_cpu(
                flat_ids[positions], bank_ids=libraries[positions], out=out[offset:],
                pin_memory=pin_memory, training=True, generator=generator, timings=timings)
            assert not len(tail), 'Mixed frozen references must not run an online ViT tail'
            indices.index_copy_(0, positions, packed_indices + offset)
            offset += len(features)

        totals = self.selection_totals
        totals['batches'] += 1
        totals['white_candidates'] += int(mask.sum())
        totals['total_candidates'] += mask.numel()
        if self.audit_path is not None and (totals['batches'] in (1, 20, 100) or totals['batches'] % 1000 == 0):
            report = dict(totals, white_probability=self.white_probability,
                observed_white_fraction=totals['white_candidates'] / totals['total_candidates'],
                sampling_unit='scene_candidate_all_three_views', evaluation_appearance='rgb',
                batch_white_mask=selected_white.tolist())
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.audit_path.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(report, indent=2) + '\n')
            temporary.replace(self.audit_path)
        if timings is not None:
            timings['reference_white_candidates'] = int(mask.sum())
            timings['reference_total_candidates'] = mask.numel()
        tail = torch.empty((0, 3, 224, 224), dtype=torch.float16)
        return out[:offset], indices.reshape(*rows.shape, len(self.views)), tail
