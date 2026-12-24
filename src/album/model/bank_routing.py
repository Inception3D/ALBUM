from collections.abc import Mapping
from time import perf_counter

import torch


def bank_groups(bank_ids, batch_size, keys):
    if bank_ids is None:
        raise ValueError("Multiple asset libraries require one bank_id per scene")
    ids = torch.as_tensor(bank_ids).detach().cpu().long()
    if ids.shape != (batch_size,):
        raise ValueError(f"bank_ids must have shape ({batch_size},), got {ids.shape}")
    for value in ids.unique(sorted=True).tolist():
        key = str(value)
        if key not in keys:
            raise ValueError(f"Unknown asset library {key}; available: {list(keys)}")
        yield key, (ids == value).nonzero(as_tuple=True)[0]


class ReferenceBankRouter:
    def __init__(self, paths, *, image_input=False, **bank_options):
        from .reference_bank import ReferenceFeatureBank
        if image_input:
            from .reference_encoder import ReferenceImageBank
            ReferenceFeatureBank = ReferenceImageBank
            self.batch_key = 'reference_images'
            self.prefetch_dtype = torch.float16
        if not isinstance(paths, Mapping) or not paths:
            raise ValueError("Expected a nonempty bank ID -> reference path mapping")
        self.banks = {str(k): ReferenceFeatureBank(v, **bank_options) for k, v in paths.items()}
        first = next(iter(self.banks.values()))
        self.dim = first.dim
        self.variants = max(b.variants for b in self.banks.values())
        self.meta = first.meta
        self.views = first.views
        self.output_patch_shape = first.output_patch_shape
        for bank in self.banks.values():
            if bank.output_patch_shape != first.output_patch_shape:
                raise ValueError("Reference libraries must have identical output token dimensions")
            if bank.dim != first.dim or bank.views != first.views:
                raise ValueError("Reference libraries must share encoder dimensions and labelled view order")
            if not image_input and tuple(bank.meta["feature_shape"][-2:]) != tuple(first.meta["feature_shape"][-2:]):
                raise ValueError("Reference libraries must have identical patch dimensions")
            for key in ("encoder", "weights_sha256", "input_size", "normalization",
                        "encoder_config_sha256", "reference_position_augmentation"):
                if bank.meta.get(key) != first.meta.get(key):
                    raise ValueError(f"Incompatible reference encoder: {key}")

    def lookup_cpu(self, ids, *, bank_ids, out=None, pin_memory=False,
                   training=False, generator=None):
        rows = ids.detach().cpu().long()
        groups = list(bank_groups(bank_ids, len(rows), self.banks))
        for key, indices in groups:
            bank = self.banks[key]
            for index in indices.tolist():
                value = bank.lookup_cpu(
                    rows[index:index + 1],
                    out=None if out is None else out[index:index + 1],
                    pin_memory=pin_memory, training=training, generator=generator,
                )
                shape = (len(rows), *value.shape[1:])
                if out is None or out.shape != shape or out.dtype != value.dtype:
                    out = torch.empty(shape, dtype=value.dtype, pin_memory=pin_memory)
                out[index:index + 1].copy_(value)
        return out

    def lookup(self, ids, *, bank_ids, device, dtype, training=False):
        return self.lookup_cpu(ids, bank_ids=bank_ids, training=training).to(device=device, dtype=dtype)

    def lookup_directions(self, ids, *, bank_ids, device, dtype):
        out = torch.empty((*ids.shape, 3, 3), device=device, dtype=dtype)
        for key, rows in bank_groups(bank_ids, len(ids), self.banks):
            indices = rows.to(ids.device)
            values = self.banks[key].lookup_directions(ids.index_select(0, indices), device=device, dtype=dtype)
            out.index_copy_(0, rows.to(device), values)
        return out

    def lookup_packed_cpu(self, ids, *, bank_ids, out=None, pin_memory=False,
                          training=False, generator=None, timings=None):
        from .reference_encoder import reference_image_buffer
        started = perf_counter()
        rows = ids.detach().cpu().long()
        parts, offset = [], 0
        for key, indices in bank_groups(bank_ids, len(rows), self.banks):
            bank = self.banks[key]
            keys = torch.cat([bank.image_keys(rows[i:i + 1], training=training, generator=generator)
                              for i in indices.tolist()])
            unique, inverse = keys.unique(sorted=True, return_inverse=True)
            parts.append((bank, unique, indices, inverse.reshape_as(keys) + offset))
            offset += len(unique)
        if timings is not None:
            timings['reference_index_s'] = perf_counter() - started
        out = reference_image_buffer(out, offset, pin_memory=pin_memory, timings=timings)
        image_indices = torch.empty((*rows.shape, 3), dtype=torch.long)
        offset = 0
        for bank, unique, indices, inverse in parts:
            bank.images_for_keys(unique, out=out[offset:offset + len(unique)], timings=timings)
            image_indices.index_copy_(0, indices, inverse)
            offset += len(unique)
        return out, image_indices
