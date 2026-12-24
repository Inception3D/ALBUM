import bisect
from contextlib import contextmanager
import hashlib
import json
import math
import random

import numpy as np
import torch

from .reference_candidates import candidate_collate
from .variable_instances import (SceneSampleRetry, instance_count_for_step, instance_count_index,
                                 validate_instance_range)

INSTANCE_FIELDS = ('gt_id', 'layout', 'instance_id', 'instance_name', 'instance_masks',
                   'prompt_points', 'prompt_views', 'target_candidate_index',
                   'target_unseen_asset', 'crop_source_points')
SCHEMA = 'scene-epoch-audit-v1'


@contextmanager
def reader_seed(seed):
    python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.random.default_generator.manual_seed(seed)
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)


def locate_scene(mixed, index):
    bank = bisect.bisect_right(mixed.cumulative, index)
    local = index - (mixed.cumulative[bank - 1] if bank else 0)
    composed = mixed.datasets[bank]
    concat = composed.base_dataset
    subset = bisect.bisect_right(concat.cumulative_sizes, local)
    local -= concat.cumulative_sizes[subset - 1] if subset else 0
    return bank, composed, concat.datasets[subset], local


def scene_topology(mixed):
    digest = hashlib.sha256()
    for bank, composed in enumerate(mixed.datasets):
        for dataset in composed.base_dataset.datasets:
            for scene in dataset.sequence_list:
                digest.update(json.dumps([bank, str(dataset.ROOT), scene], separators=(',', ':')).encode())
                digest.update(b'\n')
    return digest.hexdigest()


def strict_raw_sample(dataset, local, count):
    sample = dataset.get_data(seq_index=local, img_per_seq=4, aspect_ratio=1.,
                              num_instances=count, preserve_scene=True)
    if sample['seq_name'] != dataset.sequence_list[local]:
        raise AssertionError('Reader substituted a scene in a no-replacement epoch')
    if len(sample['gt_id']) != count or len(set(sample['instance_id'])) != count:
        raise AssertionError('Reader did not return the requested distinct instances')
    return sample


def audit_scene(mixed, index, *, max_count=8, seed=20261024, attempts=3, minimum_attempts=16):
    bank, composed, dataset, local = locate_scene(mixed, index)
    capacity = min(max_count, int(instance_count_index(dataset).capacities[local]))
    record = dict(index=index, bank=bank, root=str(dataset.ROOT), scene=dataset.sequence_list[local])
    last_reason = 'No visible instance in the visibility cache'
    for count in range(capacity, 0, -1):
        for attempt in range(minimum_attempts if count == 1 else attempts):
            trial_seed = (seed + index * 100003 + count * 1009 + attempt) % 2**32
            try:
                with reader_seed(trial_seed):
                    raw = strict_raw_sample(dataset, local, count)
                    sample = composed.prepare_sample(raw)
                if (not torch.isfinite(sample['layout']).all() or sample['target_unseen_asset'].any()
                        or sample['images'].shape != (4, 3, 224, 224)):
                    raise ValueError('Invalid training tensor or heldout target')
                return dict(record, status='valid', capacity=count, seed=trial_seed,
                            frames=raw['ids'].tolist())
            except (SceneSampleRetry, OSError) as exc:
                last_reason = str(exc)
    return dict(record, status='excluded', capacity=0, reason=last_reason)


def take_instances(sample, count, *, batched=False):
    out = dict(sample)
    for key in INSTANCE_FIELDS:
        if key in out:
            out[key] = out[key][:count] if key == 'instance_name' or not batched else out[key][:, :count]
    return out


def read_audited_scene(mixed, index, requested_count):
    record = mixed.scene_records[index]
    bank, composed, dataset, local = locate_scene(mixed, index)
    count = min(int(requested_count), int(record['capacity']))
    used_fallback = False
    raw = None
    randomized=getattr(dataset,'support_view_sampling','')=='random_covisible'
    for _ in range(64 if randomized else 3):
        try:
            raw = strict_raw_sample(dataset, local, count)
            break
        except (SceneSampleRetry, OSError):
            pass
    if raw is None:
        if randomized:
            policy=dataset.support_view_sampling;point_mode=dataset.prompt_point_mode
            rng_state={name:getattr(dataset,name,None) for name in ('_train_sparse_point_rng','_train_sparse_point_rng_owner')}
            try:
                dataset.support_view_sampling='wide_covisible';dataset.prompt_point_mode='center'
                with reader_seed(record['seed']):raw=strict_raw_sample(dataset,local,record['capacity'])
            finally:
                dataset.support_view_sampling=policy;dataset.prompt_point_mode=point_mode
                for name,value in rng_state.items():setattr(dataset,name,value)
        else:
            with reader_seed(record['seed']):
                raw = strict_raw_sample(dataset, local, record['capacity'])
        if raw['ids'].tolist() != record['frames']:
            raise RuntimeError(f'Verified scene-local draw could not be replayed: {index}')
        raw = take_instances(raw, count)
        if randomized:
            order=[0,*random.sample([1,2,3],3)]
            for key in ('images','original_sizes'):
                if key in raw:raw[key]=[raw[key][i] for i in order]
            for key in ('ids','camera_w2c','camera_intrinsics'):
                if key in raw:raw[key]=raw[key][order]
            raw['instance_masks']=raw['instance_masks'][:,order]
            rng=np.random.default_rng(int(np.random.randint(2**32)))
            raw['prompt_points']=np.stack([dataset._sample_uniform_point_from_mask(mask[0],rng) for mask in raw['instance_masks']])
            if 'crop_source_image' in raw:raise ValueError('Random fallback clicks require disabled point crops')
        used_fallback = True
    sample = composed.prepare_sample(raw)
    sample.update(bank_ids=torch.tensor(bank), scene_global_index=torch.tensor(index),
                  requested_instance_count=torch.tensor(count),
                  sampled_instance_count=torch.tensor(requested_count),
                  scene_fallback=torch.tensor(used_fallback))
    return sample


def scene_epoch_collate(samples):
    count = min(len(sample['gt_id']) for sample in samples)
    prepared = []
    for sample in samples:
        sample = take_instances(sample, count)
        sample['requested_instance_count'] = torch.tensor(count)
        prepared.append(sample)
    return candidate_collate(prepared)


class SceneEpochBatchSampler:
    library_sampling = 'scene_epoch'

    def __init__(self, records, batch_size, rank=0, world_size=1, seed=42,
                 resume_start_step=0, instance_count_range=(1, 8), instance_count_schedule=None):
        self.records = records
        self.indices = sorted(records)
        if len(self.indices) < world_size or not 0 <= rank < world_size or batch_size < 1:
            raise ValueError('Each distributed rank needs at least one scene')
        if len(self.indices) != len(set(self.indices)) or min(r['capacity'] for r in records.values()) < 1:
            raise ValueError('Scene epoch requires distinct valid scene records')
        self.batch_size, self.rank, self.world_size = batch_size, rank, world_size
        if len(self.indices) < len(self) * self.world_size:
            raise ValueError('Cannot give each rank a nonempty batch without padding; increase batch size')
        self.seed, self.epoch = seed, 0
        self.instance_count_range = validate_instance_range(instance_count_range)
        if self.instance_count_range is None:
            raise ValueError('Scene epochs need an instance count range')
        if self.instance_count_range[0] != 1:
            raise ValueError('Full scene coverage needs to permit one-instance scenes')
        self.instance_count_schedule = instance_count_schedule
        if instance_count_schedule is not None and (not instance_count_schedule or any(
                not 1 <= n <= self.instance_count_range[1] for n in instance_count_schedule)):
            raise ValueError('Invalid smoke instance schedule')
        self.resume_start_step = int(resume_start_step)
        self._resume_pending = self.resume_start_step > 0
        if not 0 <= self.resume_start_step <= len(self):
            raise ValueError('Invalid scene-epoch resume offset')

    def __len__(self):
        return math.ceil(len(self.indices) / (self.batch_size * self.world_size))

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def global_batches(self):
        rng = random.Random(self.seed + 100003 * self.epoch)
        high = self.instance_count_range[1]
        buckets = {}
        for index in self.indices:
            buckets.setdefault(min(high, self.records[index]['capacity']), []).append(index)
        ordered = []
        for capacity in sorted(buckets):
            rng.shuffle(buckets[capacity])
            ordered.extend(buckets[capacity])
        width = self.batch_size * self.world_size
        blocks = [ordered[i:i + width] for i in range(0, len(ordered), width)]
        if len(blocks) > 1 and len(blocks[-1]) < self.world_size:
            tail = blocks[-2] + blocks[-1]
            cut = len(tail) // 2
            blocks[-2:] = [tail[:cut], tail[cut:]]
        rng.shuffle(blocks)
        for step, block in enumerate(blocks):
            maximum = min(high, *(self.records[i]['capacity'] for i in block))
            count = instance_count_for_step((1, maximum), self.seed, self.epoch, step,
                                             schedule=self.instance_count_schedule)
            if count > maximum:
                raise ValueError('Smoke instance schedule exceeds audited scene capacity')
            yield block, count

    def prefix_indices(self, steps):
        return [i for step, (block, _) in enumerate(self.global_batches()) if step < steps
                for i in block[self.rank::self.world_size]]

    def __iter__(self):
        start = self.resume_start_step if self._resume_pending else 0
        self._resume_pending = False
        for step, (block, count) in enumerate(self.global_batches()):
            if step >= start:
                yield [(i, 4, 1., count) for i in block[self.rank::self.world_size]]
