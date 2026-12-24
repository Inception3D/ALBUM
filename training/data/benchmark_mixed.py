from collections import defaultdict
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from .mixed_libraries import MixedLibraryDataset
from .dynamic_dataloader import DynamicTorchDataset
from .scene_epoch import SceneEpochBatchSampler, scene_epoch_collate
from .variable_instances import instance_count_for_step
from .composed_dataset import _IMAGENET_MEAN, _IMAGENET_STD


def normalize_prepared_images(images, encoding):
    if encoding == 'imagenet':
        return images
    if encoding != 'rgb01':
        raise ValueError(f'Unknown prepared scene image encoding: {encoding}')
    mean = images.new_tensor(_IMAGENET_MEAN)[None, :, None, None]
    std = images.new_tensor(_IMAGENET_STD)[None, :, None, None]
    return (images - mean) / std


class BenchmarkMixedDataset(torch.utils.data.Dataset):
    def __init__(self, libraries, prepared_libraries, scene_manifest, reserved_scannet_scenes,
                 common_config=None, active_banks=None, prepared_view_pool=None):
        self.prepared_view_pool=prepared_view_pool
        if prepared_view_pool:
            from .prepared_random_views import query_identity

        self.active_banks=None if active_banks is None else set(map(int,active_banks))
        self.base = MixedLibraryDataset(libraries, common_config, scene_manifest)
        self.datasets = self.base.datasets
        self.lengths = list(self.base.lengths)
        reserved = {s.split('_')[0] for s in reserved_scannet_scenes}
        self.excluded_benchmark_scenes = []
        self.scene_records = {}
        for index, record in self.base.scene_records.items():
            if ('/scannet' in record['root'] and record['scene'].split('_')[0] in reserved):
                self.excluded_benchmark_scenes.append(record)
                continue
            self.scene_records[index] = dict(record, shape_group='synthetic', views=4)
        self.prepared = {}
        offset = len(self.base)
        for config in prepared_libraries:
            payload = json.loads(Path(config['manifest']).read_text())
            if payload['schema'] != 'prepared-real-training-v1' or payload['split'] != 'train':
                raise ValueError('Only audited official training data can enter mixed training')
            bank = int(config['bank'])
            if bank != len(self.lengths):
                raise ValueError('Prepared library IDs must append to existing banks')
            queries = payload['queries']
            encoding = payload['image_normalization']
            if encoding not in ('rgb01', 'imagenet'):
                raise ValueError('Prepared images need an explicit normalization contract')
            for local, query in enumerate(queries):
                index = offset + local
                if query['bank'] != bank or not Path(query['file']).is_file():
                    raise ValueError('Prepared sample is missing or has an incorrect bank')
                self.prepared[index] = dict(query, image_normalization=encoding)
                if prepared_view_pool:self.prepared[index]['sampling_identity_sha256']=query_identity(query)
                self.scene_records[index] = dict(index=index, bank=bank, scene=query['scene'],
                    root=str(Path(config['manifest']).parent), status='valid', capacity=1,
                    views=len(query['frames']), shape_group=f'real{bank}_v{len(query["frames"])}')
            self.lengths.append(len(queries))
            offset += len(queries)
        if self.active_banks is not None:
            if self.active_banks not in (set(range(6)), set(range(7))):
                raise ValueError('Unsupported canonical curriculum membership')
            self.scene_records = {i: r for i, r in self.scene_records.items() if r['bank'] in self.active_banks}
        self.total = offset

    def __len__(self):
        return self.total

    def __getitem__(self, index):
        value, _, _, requested = index
        value = int(value)
        if value < len(self.base):
            return self.base[index]
        query = self.prepared[value]
        if requested != 1:
            raise ValueError('Prepared single-query samples require one instance')
        sample = torch.load(query['file'], map_location='cpu', weights_only=False)
        gt = int(query['gt_id'])
        full = np.asarray(query['candidate_ids'], dtype=np.int64)
        if len(np.unique(full)) != len(full) or gt not in full:
            raise ValueError('Invalid prepared candidate set')
        ids = np.r_[gt, np.random.choice(full[full != gt], 19, replace=False)]
        np.random.shuffle(ids)
        sample = {key: sample[key] for key in ('images', 'instance_masks', 'prompt_points', 'layout')}
        sample['images'] = normalize_prepared_images(sample['images'], query['image_normalization'])
        sample['prompt_points'] = sample['prompt_points'].float()
        sampled_frames=query['frames']
        if self.prepared_view_pool:
            from .prepared_random_views import sample_prepared_views
            pool_path=Path(self.prepared_view_pool)/str(query['bank'])/(Path(query['file']).stem+'.pt')
            pool=torch.load(pool_path,map_location='cpu',weights_only=False)
            if pool['query_sha256']!=query['sampling_identity_sha256']:raise ValueError('Real view pool/query identity mismatch')
            sample=sample_prepared_views(pool,sample['layout'])
            sampled_frames=sample.pop('ids').tolist()
            sample['images']=normalize_prepared_images(sample['images'],'rgb01')
        sample.update(gt_id=torch.tensor([gt]), candidate_ids=torch.from_numpy(ids),
            target_candidate_index=torch.tensor([int(np.flatnonzero(ids == gt)[0])]),
            target_unseen_asset=torch.zeros(1, dtype=torch.bool), bank_ids=torch.tensor(query['bank']),
            instance_id=torch.tensor(query['model_indices']), seq_name=query['scene'],
            ids=torch.tensor(sampled_frames), scene_global_index=torch.tensor(value),
            requested_instance_count=torch.tensor(1), sampled_instance_count=torch.tensor(1),
            scene_fallback=torch.tensor(False))
        if sample['images'].shape[0] != len(query['frames']):
            raise ValueError('Prepared image/view metadata mismatch')
        return sample


class BenchmarkEpochSampler(SceneEpochBatchSampler):
    def _groups(self):
        groups = defaultdict(list)
        for index in self.indices:
            groups[self.records[index]['shape_group']].append(index)
        return groups

    def __len__(self):
        return sum(math.ceil(len(indices) / (self.batch_size * self.world_size))
                   for indices in self._groups().values())

    def global_batches(self):
        rng = random.Random(self.seed + 100003 * self.epoch)
        width = self.batch_size * self.world_size
        blocks = []
        for group, indices in sorted(self._groups().items()):
            if len(indices) < self.world_size:
                raise ValueError(f'Shape group {group} cannot fill all ranks without duplicates')
            buckets = defaultdict(list)
            for index in indices:
                buckets[self.records[index]['capacity']].append(index)
            ordered = []
            for capacity in sorted(buckets):
                rng.shuffle(buckets[capacity]); ordered.extend(buckets[capacity])
            local = [ordered[i:i + width] for i in range(0, len(ordered), width)]
            if len(local) > 1 and len(local[-1]) < self.world_size:
                tail = local[-2] + local[-1]; cut = len(tail) // 2
                local[-2:] = [tail[:cut], tail[cut:]]
            if any(len(block) < self.world_size for block in local):
                raise ValueError(f'Unshardable shape group {group}')
            blocks.extend(local)
        rng.shuffle(blocks)
        for step, block in enumerate(blocks):
            maximum = min(self.instance_count_range[1], *(self.records[i]['capacity'] for i in block))
            count = instance_count_for_step((1, maximum), self.seed, self.epoch, step)
            yield block, count


class BenchmarkMixedLoader(DynamicTorchDataset):
    def __init__(self, resume_start_step=0, micro_batches_per_epoch=None,
                 instance_count_range=(1, 8), instance_count_repeats=1,
                 instance_count_schedule=None, library_sampling='scene_epoch',
                 reference_prefetch_batches=3, scene_epoch_cpu_checks=True, **kwargs):
        if library_sampling != 'scene_epoch' or instance_count_repeats != 1 or instance_count_schedule:
            raise ValueError('Benchmark mixed training requires unchunked exact-once scene epochs')
        self.reference_prefetch_batches = int(reference_prefetch_batches)
        self.scene_epoch_cpu_checks = bool(scene_epoch_cpu_checks)
        super().__init__(**kwargs)
        self.synchronize_epoch_across_ranks = True
        self.batch_sampler = BenchmarkEpochSampler(self.dataset.scene_records,
            self.max_img_per_gpu // 4, rank=self.sampler.rank, world_size=self.sampler.num_replicas,
            seed=self.seed, resume_start_step=resume_start_step, instance_count_range=instance_count_range)
        if micro_batches_per_epoch is not None and len(self.batch_sampler) != micro_batches_per_epoch:
            raise ValueError('Mixed epoch length does not match saved recipe')
        self.collate_fn = scene_epoch_collate

    def get_loader(self, epoch):
        self.batch_sampler.set_epoch(epoch)
        return super().get_loader(epoch)
