import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ('src', 'training')]

import numpy as np
import torch
from omegaconf import OmegaConf
import transformers

from album.model.reference_encoder import ReferenceImageBank, ALBUMReferenceEncoder
from album.model.frozen_reference_cache import (
    SCHEMA, bank_fingerprint, module_sha256, normalization_fingerprint,
)


class ImageChunks(torch.utils.data.Dataset):
    def __init__(self, bank, chunk_size):
        self.bank = bank
        counts = {len(v) for v in bank._view_variants}
        if len(counts) != 1 or not counts <= {1, 4}:
            raise ValueError('Expected one or four deterministic variants per view')
        self.variants = counts.pop()
        self.count = bank.count * 3 * self.variants
        self.chunk_size = chunk_size

    def __len__(self):
        return (self.count + self.chunk_size - 1) // self.chunk_size

    def __getitem__(self, index):
        start = index * self.chunk_size
        rows = torch.arange(start, min(start + self.chunk_size, self.count))
        keys = (rows // self.variants) * 4 + rows % self.variants
        return start, self.bank.images_for_keys(keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--output', required=True)
    ap.add_argument('--bank', required=True)
    ap.add_argument('--white', action='store_true')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--batch-size', type=int, default=64)
    args = ap.parse_args()
    torch.set_num_threads(1)
    cfg = OmegaConf.load(args.config)
    cache_batch_size = int(args.batch_size)
    if cache_batch_size < 1:
        raise ValueError('Offline cache batch size must be positive')
    if 'reference_encoder.vit' not in cfg.optim.frozen_module_names:
        raise ValueError('Reference ViT must be frozen to build a static patch cache')
    bank_map = (
        cfg.reference_appearance_mixture.white_bank_paths
        if args.white else cfg.model.config.cls_reference_bank_path
    )
    bank = ReferenceImageBank(bank_map[str(args.bank)], views=None)
    encoder = ALBUMReferenceEncoder(
        name=bank.meta['encoder'], weights=bank.meta['weights'],
        hub_dir=cfg.model.config.get('reference_encoder_hub_dir', ''),
        initialization='pretrained', grid_side=cfg.model.config.reference_grid_side,
        chunk_size=cfg.model.config.reference_encoder_chunk_size,
        gradient_checkpointing=False, pooling=cfg.model.config.reference_pooling,
    )
    if args.checkpoint is not None:
        state = torch.load(args.checkpoint, map_location='cpu', mmap=True, weights_only=False)
        model_state = state.get('model', state)
        weights = {
            key.removeprefix('reference_encoder.vit.'): value
            for key, value in model_state.items()
            if key.startswith('reference_encoder.vit.')
        }
        if weights:
            encoder.vit.load_state_dict(weights, strict=True)
        del weights, state
    encoder.requires_grad_(False).eval()
    digest = module_sha256(encoder.vit)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / f'bank_{args.bank}.json'
    target = output / f'bank_{args.bank}.npy'
    partial = output / f'bank_{args.bank}.partial.npy'
    if any(path.exists() for path in (manifest_path, target, partial)):
        raise FileExistsError('Cache output already exists; use a new directory or bank ID')
    dataset = ImageChunks(bank, cache_batch_size)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=None, num_workers=args.workers,
        pin_memory=args.device.startswith('cuda'),
    )
    shape = (dataset.count, 196 if encoder.is_dinov3 else 256, encoder.embed_dim)
    table = np.lib.format.open_memmap(partial, mode='w+', dtype=np.float32, shape=shape)
    torch.backends.cuda.matmul.allow_tf32 = cfg.cuda.allow_tf32
    torch.backends.cudnn.allow_tf32 = cfg.cuda.allow_tf32
    torch.backends.cudnn.benchmark = cfg.cuda.cudnn_benchmark
    encoder.to(args.device)
    started = time.perf_counter()
    amp = cfg.optim.amp
    with torch.no_grad():
        for index, (start, images) in enumerate(loader):
            image_count = len(images)
            if image_count < cache_batch_size:
                images = torch.cat((images, images[:1].expand(cache_batch_size - image_count, -1, -1, -1)))
            with torch.autocast(torch.device(args.device).type, enabled=amp.enabled,
                                dtype=getattr(torch, amp.amp_dtype)):
                patches = encoder._encode_patches(images.to(args.device, non_blocking=True))[:image_count]
            if patches.dtype != torch.float32:
                patches = patches.float()
            if not torch.isfinite(patches).all():
                raise ValueError('Nonfinite frozen ViT output')
            table[int(start):int(start) + len(patches)] = patches.cpu().numpy()
            if index % 100 == 0:
                print(json.dumps(dict(
                    bank=args.bank, images=int(start) + len(patches),
                    total=dataset.count, elapsed_s=time.perf_counter() - started,
                )), flush=True)
    table.flush()
    batch_checks = {}
    with torch.no_grad():
        for size in sorted({1, 2, 3, 7, 16, 31, min(cache_batch_size, dataset.count)}):
            rows = torch.linspace(0, dataset.count - 1, size).long()
            keys = rows // dataset.variants * 4 + rows % dataset.variants
            images = bank.images_for_keys(keys).to(args.device)
            with torch.autocast(torch.device(args.device).type, enabled=amp.enabled,
                                dtype=getattr(torch, amp.amp_dtype)):
                actual = encoder._encode_patches(images).float().cpu()
            expected = torch.from_numpy(np.array(table[rows.numpy()], copy=True))
            delta = actual - expected
            batch_checks[size] = dict(
                bitwise_equal=torch.equal(actual, expected),
                max_abs=float(delta.abs().max()),
                relative_l2=float(delta.norm() / expected.norm()),
            )
    del table
    partial.rename(target)
    manifest = dict(
        schema=SCHEMA, bank=bank_fingerprint(bank), encoder_sha256=digest,
        amp_dtype=amp.amp_dtype if amp.enabled else 'float32',
        allow_tf32=bool(cfg.cuda.allow_tf32), torch_version=torch.__version__,
        normalization=normalization_fingerprint(encoder),
        transformers_version=transformers.__version__, variants_per_view=dataset.variants,
        file=target.name, shape=shape, dtype='float32', chunk_size=cache_batch_size,
        batch_invariance_checks=batch_checks,
        checkpoint=str(Path(args.checkpoint).resolve()) if args.checkpoint else None,
        elapsed_s=time.perf_counter() - started,
    )
    temporary = manifest_path.with_suffix('.partial.json')
    temporary.write_text(json.dumps(manifest, indent=2))
    temporary.rename(manifest_path)
    print(json.dumps(dict(status='passed', manifest=str(manifest_path))), flush=True)


if __name__ == '__main__':
    main()
