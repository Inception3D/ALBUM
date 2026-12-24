import hashlib
import json

import torch


class SceneEpochCPUPlan:
    def __init__(self, sampler, resume_offset=0):
        self.sampler = sampler
        blocks = list(sampler.global_batches())
        self.fingerprint = hashlib.sha256(json.dumps(blocks, separators=(',', ':')).encode()).hexdigest()
        self.pending = iter(blocks[resume_offset:])
        self.seen = {i for block, _ in blocks[:resume_offset]
                     for i in block[sampler.rank::sampler.world_size]}
        self.fallbacks = 0

    def prepare(self, batch):
        block, count = next(self.pending)
        expected = block[self.sampler.rank::self.sampler.world_size]
        for key in ('gt_id', 'bank_ids', 'instance_id', 'scene_global_index',
                    'requested_instance_count', 'target_unseen_asset', 'scene_fallback'):
            if batch[key].device.type != 'cpu':
                raise RuntimeError(f'Scene bookkeeping must precede GPU transfer: {key}')
        indices = batch['scene_global_index'].tolist()
        if indices != expected:
            raise RuntimeError(f'Scene batch disagrees with the distributed plan: {indices} != {expected}')
        if len(set(indices)) != len(indices) or self.seen.intersection(indices):
            raise RuntimeError('Repeated scene within a no-replacement training epoch')
        if tuple(batch['gt_id'].shape) != (len(expected), count):
            raise RuntimeError('Instance count disagrees with the distributed scene plan')
        if not (batch['requested_instance_count'] == count).all():
            raise RuntimeError('Reader changed the planned instance count')
        if not all(row.unique().numel() == count for row in batch['instance_id']):
            raise RuntimeError('Repeated instance in a scene')
        if any(batch[key].shape[1] != count for key in ('instance_masks', 'layout', 'prompt_points')):
            raise RuntimeError('Instance tensor axes disagree')
        banks = batch['bank_ids'].tolist()
        if banks != [self.sampler.records[i]['bank'] for i in indices]:
            raise RuntimeError('Scene bank disagrees with its audited record')
        if batch['target_unseen_asset'].any():
            raise RuntimeError('Heldout target entered training')
        self.seen.update(indices)
        self.fallbacks += int(batch['scene_fallback'].sum())
        batch['_scene_ddp_weight'] = len(indices) * self.sampler.world_size / len(block)
        batch['_scene_cpu'] = dict(
            banks=banks, instance_count=count, instances=batch['instance_id'].tolist(),
            scenes=batch['seq_name'], assets=batch['gt_id'].tolist(), frames=batch['ids'].tolist(),
            scene_indices=indices, scene_fallbacks=batch['scene_fallback'].tolist())
        return batch
