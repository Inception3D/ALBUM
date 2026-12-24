import argparse
import os
from pathlib import Path
import sys

os.environ['NUMPY_MADVISE_HUGEPAGE'] = '0'
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('src', 'training', 'scripts')]

import numpy as np
import torch
from omegaconf import OmegaConf
from benchmark_trainer import BenchmarkTrainer
from album.model.forward_policy import disable_forward_memory_saving


def sample_multiview_clicks(masks, anchor_points, *, step, rank):
    if masks.ndim != 5 or masks.shape[2] < 2 or masks.device.type != 'cpu':
        raise ValueError('Expected CPU masks with shape [B, I, V>=2, H, W]')
    if anchor_points.shape != (*masks.shape[:2], 2):
        raise ValueError('Anchor points and masks must have matching instance order')
    visible = masks.numpy()
    areas = np.count_nonzero(visible, axis=(-2, -1))
    points = anchor_points.clone().float()
    views = torch.zeros(masks.shape[:2], dtype=torch.long)
    rng = np.random.default_rng(np.random.SeedSequence([58331, step, rank]))
    for scene, sizes in enumerate(areas):
        used = np.zeros(sizes.shape[1], dtype=bool)
        for instance in rng.permutation(len(sizes)):
            size = sizes[instance]
            near_best = (size > 0) & (size >= .85 * size.max()) & ~used
            candidates = np.flatnonzero(near_best)
            view = int(rng.choice(candidates)) if candidates.size else int(size.argmax())
            views[scene, instance] = view
            used[view] = True
        if not views[scene].any() and sizes[:, 1:].any():
            ratio = sizes[:, 1:] / np.maximum(sizes.max(axis=1, keepdims=True), 1)
            instance, support = np.unravel_index(ratio.argmax(), ratio.shape)
            views[scene, instance] = support + 1
        for instance, view in enumerate(views[scene].tolist()):
            if view == 0:
                continue
            pixels = np.flatnonzero(visible[scene, instance, view])
            y, x = divmod(int(rng.choice(pixels)), visible.shape[-1])
            points[scene, instance, 0] = x
            points[scene, instance, 1] = y
    return points, views


def use_multiview_batch(step, start=0):
    pair, slot = divmod(max(step - start, 0), 2)
    rng = np.random.default_rng(np.random.SeedSequence([58331, pair]))
    return slot == int(rng.integers(2))


class ALBUMTrainer(BenchmarkTrainer):
    def _prepare_train_batch(self, batch):
        batch = super()._prepare_train_batch(batch)
        step = int(self.steps['train'])
        if batch['instance_masks'].shape[2] >= 2 and use_multiview_batch(step):
            points, views = sample_multiview_clicks(
                batch['instance_masks'], batch['prompt_points'],
                step=step, rank=self.rank,
            )
            batch.update(prompt_points=points, prompt_views=views)
        return batch

    def _release_train_batch(self):
        step = int(self.steps['train'])
        if step % 1000 == 0:
            self.save_checkpoint(self.epoch, checkpoint_names=['checkpoint'])
            if self.rank == 0:
                current = Path(self.checkpoint_conf.save_dir) / 'checkpoint.pt'
                numbered = current.with_name(f'checkpoint_{step}.pt')
                if not numbered.exists():
                    os.link(current, numbered)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    disable_forward_memory_saving(cfg.model.config)
    if cfg.gradient_accumulation_steps != 1 or not cfg.checkpoint.strict:
        raise ValueError('Full physical batches and strict checkpoint loading are required')
    trainer = ALBUMTrainer(**cfg)
    try:
        trainer.run()
    finally:
        trainer.visits.close()


if __name__ == '__main__':
    main()
