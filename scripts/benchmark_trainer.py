import argparse
import json
import logging
import os
from pathlib import Path
import sys

os.environ['NUMPY_MADVISE_HUGEPAGE'] = '0'
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('src', 'training', 'scripts')]
import torch
from omegaconf import OmegaConf
from mixed_libraries_trainer import MixedTrainer


class BenchmarkTrainer(MixedTrainer):
    def __init__(self, source_loss_weights=None, **kwargs):
        self.source_loss_weights = {int(k): float(v) for k, v in (source_loss_weights or {}).items()}
        if any(not 0 < v <= 1 for v in self.source_loss_weights.values()):
            raise ValueError('Source weighting must preserve positive supervision')
        super().__init__(**kwargs)

    def _compute_loss(self, prediction, batch, phase):
        result = super()._compute_loss(prediction, batch, phase)
        if phase == 'train':
            banks = batch.get('_scene_cpu', {}).get('banks')
            if banks is None: banks = batch['bank_ids'].tolist()
            weights = {self.source_loss_weights.get(int(bank), 1.) for bank in banks}
            if len(weights) != 1:
                raise ValueError('Differently weighted libraries must occupy separate global batches')
            weight = weights.pop()
            result['loss'] = result['loss'] * weight
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    from album.model.forward_policy import disable_forward_memory_saving
    disable_forward_memory_saving(cfg.model.config)
    if cfg.gradient_accumulation_steps != 1 or not cfg.checkpoint.strict:
        raise ValueError('Full physical batches and strict full checkpoint resume are required')
    trainer = BenchmarkTrainer(**cfg)
    try:
        trainer.run()
    finally:
        trainer.visits.close()


if __name__ == '__main__': main()
