import bisect
import json
import random
import zlib
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from torch.utils.data import DataLoader, Dataset

from .dynamic_dataloader import DynamicTorchDataset
from .reference_candidates import candidate_collate
from .variable_instances import instance_count_for_step, validate_instance_range


class MixedLibraryDataset(Dataset):
    def __init__(self, libraries, common_config=None, scene_manifest=None):
        self.datasets = [instantiate(c.dataset, common_config=c.common_config,
                                    _recursive_=False) for c in libraries]
        self.lengths = [len(d) for d in self.datasets]
        if not all(self.lengths):
            raise ValueError(f"Empty training library: {self.lengths}")
        self.cumulative = torch.tensor(self.lengths).cumsum(0).tolist()
        self.excluded = [torch.tensor(sorted(set().union(*(
            set(sub.reference_unseen_ids) for sub in ds.base_dataset.datasets
        ))), dtype=torch.long) for ds in self.datasets]
        self.scene_records = None
        if scene_manifest is not None:
            from .scene_epoch import SCHEMA, locate_scene, scene_topology
            payload = json.loads(Path(scene_manifest).read_text())
            if (payload['status'] != 'passed' or payload['schema'] != SCHEMA
                    or payload['topology_sha256'] != scene_topology(self)):
                raise ValueError('Scene audit does not match these post-holdout datasets')
            self.scene_records = {r['index']: r for r in payload['records']}
            if len(self.scene_records) != len(payload['records']):
                raise ValueError('Scene audit contains duplicate indices')
            for index, record in self.scene_records.items():
                if not 0 <= index < len(self) or record['status'] != 'valid' or not 1 <= record['capacity'] <= 8:
                    raise ValueError('Invalid scene audit record')
                bank, _, sub, local = locate_scene(self, index)
                if (record['bank'] != bank or record['scene'] != sub.sequence_list[local]
                        or record['root'] != str(sub.ROOT)):
                    raise ValueError('Scene audit record points to another scene')
            for ds in self.datasets:
                concat = ds.base_dataset
                if concat.asset_balanced_probability or concat.inside_random or concat.hard_query_probability:
                    raise ValueError('No-replacement traversal forbids random scene substitution')

    def __len__(self):
        return self.cumulative[-1]

    def __getitem__(self, index):
        value, views, aspect = index[:3]
        if self.scene_records is not None:
            from .scene_epoch import read_audited_scene
            sample = read_audited_scene(self, value, int(index[3]))
            bank = int(sample['bank_ids'])
            if torch.isin(sample['candidate_ids'], self.excluded[bank]).any():
                raise RuntimeError(f'Heldout reference entered training library {bank}')
            return sample
        bank = bisect.bisect_right(self.cumulative, value)
        offset = self.cumulative[bank - 1] if bank else 0
        sample = self.datasets[bank][(value - offset, views, aspect, *index[3:])]
        if torch.isin(sample['candidate_ids'], self.excluded[bank]).any():
            raise RuntimeError(f'Heldout reference entered training library {bank}')
        sample["bank_ids"] = torch.tensor(bank, dtype=torch.long)
        return sample


class BalancedLibraryBatchSampler:

    def __init__(self, lengths, batch_size, rank=0, world_size=1, seed=42, steps=10000,
                 resume_start_step=0, instance_count_range=None, instance_count_repeats=1,
                 instance_count_schedule=None, library_sampling='scene_proportional'):
        if library_sampling not in ('balanced', 'scene_proportional'):
            raise ValueError(f'Unknown library sampling mode: {library_sampling}')
        if not lengths or any(length <= 0 for length in lengths):
            raise ValueError('Training libraries must contain scenes')
        if batch_size < 1 or not 0 <= rank < world_size:
            raise ValueError('Invalid batch size or distributed rank')
        self.library_sampling = library_sampling
        if library_sampling == 'balanced' and batch_size % len(lengths):
            raise ValueError("Scene batch size must be divisible by the number of libraries")
        self.lengths, self.batch_size = list(lengths), batch_size
        self.rank, self.world_size, self.seed, self.steps = rank, world_size, seed, steps
        self.resume_start_step = int(resume_start_step)
        if not 0 <= self.resume_start_step <= self.steps:
            raise ValueError(
                f"resume_start_step must be in [0, {self.steps}], got {self.resume_start_step}"
            )
        self._resume_pending = self.resume_start_step > 0
        self.epoch = 0
        self.instance_count_range = validate_instance_range(instance_count_range)
        self.instance_count_repeats = int(instance_count_repeats)
        self.instance_count_schedule = instance_count_schedule
        if self.instance_count_repeats < 1:
            raise ValueError('instance_count_repeats must be positive')
        if instance_count_schedule is not None:
            if (self.instance_count_range is None or not instance_count_schedule
                    or any(isinstance(n, bool) or int(n) != n
                           or not self.instance_count_range[0] <= n <= self.instance_count_range[1]
                           for n in instance_count_schedule)):
                raise ValueError('Smoke instance schedule must lie inside instance_count_range')

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.steps

    def __iter__(self):
        if self.library_sampling == 'scene_proportional':
            yield from self._scene_proportional_batches()
            return
        streams = []
        offset = 0
        for bank, length in enumerate(self.lengths):
            def stream(bank=bank, length=length, offset=offset):
                rng = random.Random(self.seed + 100003 * self.epoch + 1009 * bank)
                while True:
                    order = list(range(length))
                    rng.shuffle(order)
                    for value in order[self.rank::self.world_size]:
                        yield offset + value
            streams.append(stream())
            offset += length
        rng = random.Random(self.seed + self.epoch * 101 + self.rank)
        start_step = self.resume_start_step if self._resume_pending else 0
        self._resume_pending = False
        for step in range(self.steps):
            batch = [next(s) for s in streams for _ in range(self.batch_size // len(streams))]
            rng.shuffle(batch)
            if step >= start_step:
                suffix = ()
                if self.instance_count_range is not None:
                    count = instance_count_for_step(
                        self.instance_count_range, self.seed, self.epoch, step,
                        self.instance_count_repeats, self.instance_count_schedule)
                    suffix = (count,)
                yield [(i, 4, 1.0, *suffix) for i in batch]

    def _scene_proportional_batches(self):
        rng = random.Random(self.seed + 100003 * self.epoch)

        def stream():
            while True:
                order = list(range(sum(self.lengths)))
                rng.shuffle(order)
                yield from order

        indices = stream()
        start_step = self.resume_start_step if self._resume_pending else 0
        self._resume_pending = False
        for step in range(self.steps):
            global_batch = [next(indices) for _ in range(self.batch_size * self.world_size)]
            if step < start_step:
                continue
            suffix = ()
            if self.instance_count_range is not None:
                count = instance_count_for_step(
                    self.instance_count_range, self.seed, self.epoch, step,
                    self.instance_count_repeats, self.instance_count_schedule)
                suffix = (count,)
            yield [(i, 4, 1.0, *suffix) for i in global_batch[self.rank::self.world_size]]


class MixedLibraryLoader(DynamicTorchDataset):
    def __init__(self, resume_start_step=0, micro_batches_per_epoch=10000,
                 instance_count_range=None, instance_count_repeats=1,
                 instance_count_schedule=None, library_sampling='scene_proportional',
                 reference_prefetch_batches=1, scene_epoch_cpu_checks=False, **kwargs):
        self.reference_prefetch_batches = int(reference_prefetch_batches)
        self.scene_epoch_cpu_checks = bool(scene_epoch_cpu_checks)
        if self.reference_prefetch_batches < 1:
            raise ValueError('Reference prefetch depth must be positive')
        if self.scene_epoch_cpu_checks and library_sampling != 'scene_epoch':
            raise ValueError('CPU scene checks require deterministic scene-epoch sampling')
        super().__init__(**kwargs)
        self.synchronize_epoch_across_ranks = (
            instance_count_range is not None or library_sampling in ('scene_proportional', 'scene_epoch'))
        if library_sampling == 'scene_epoch':
            from .scene_epoch import SceneEpochBatchSampler, scene_epoch_collate
            if not self.dataset.scene_records:
                raise ValueError('Scene epochs require a verified scene manifest')
            self.batch_sampler = SceneEpochBatchSampler(
                self.dataset.scene_records, self.max_img_per_gpu // 4,
                rank=self.sampler.rank, world_size=self.sampler.num_replicas, seed=self.seed,
                resume_start_step=resume_start_step, instance_count_range=instance_count_range,
                instance_count_schedule=instance_count_schedule)
            self.collate_fn = scene_epoch_collate
            return
        self.batch_sampler = BalancedLibraryBatchSampler(
            self.dataset.lengths, self.max_img_per_gpu // 4,
            rank=self.sampler.rank, world_size=self.sampler.num_replicas, seed=self.seed,
            resume_start_step=resume_start_step, steps=int(micro_batches_per_epoch),
            instance_count_range=instance_count_range,
            instance_count_repeats=instance_count_repeats,
            instance_count_schedule=instance_count_schedule, library_sampling=library_sampling,
        )

    def get_loader(self, epoch):
        self.batch_sampler.set_epoch(epoch)
        return super().get_loader(epoch)


class FrozenPanelDataset(Dataset):
    def __init__(self, panel, prompt_point_mode='stored', prompt_point_center_fraction=.7,
                 camera_targets_path=None):
        self.paths = sorted(Path(panel).glob("sample_*.pt"))
        if not self.paths:
            raise ValueError(f"Empty validation panel: {panel}")
        if prompt_point_mode not in ('stored', 'center'):
            raise ValueError('Frozen panels support stored or center prompt points')
        if not 0 < prompt_point_center_fraction <= 1:
            raise ValueError('prompt_point_center_fraction must lie in (0, 1]')
        self.prompt_point_mode = prompt_point_mode
        self.prompt_point_center_fraction = float(prompt_point_center_fraction)
        self.camera_targets = None
        if camera_targets_path is not None:
            payload = torch.load(camera_targets_path, map_location='cpu', weights_only=False)
            if payload['schema'] != 'frozen-panel-camera-targets-v1':
                raise ValueError('Unknown camera target sidecar')
            self.camera_targets = payload['samples']
            if set(self.camera_targets) != {p.name for p in self.paths}:
                raise ValueError('Camera sidecar must cover the exact frozen panel')

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        sample = torch.load(self.paths[index], map_location="cpu", weights_only=False)
        if self.camera_targets is not None:
            target = self.camera_targets[self.paths[index].name]
            if target['seq_name'] != sample['seq_name'] or not torch.equal(target['ids'], sample['ids']):
                raise ValueError('Camera targets do not match frozen images')
            sample.update({key: target[key] for key in ('camera_w2c', 'camera_intrinsics')})
        if self.prompt_point_mode == 'center':
            from .datasets.scene_sampling import SceneSamplingMixin
            previous = sample['prompt_points']
            masks = sample['instance_masks'][:, 0]
            points = []
            for instance, mask in zip(sample['instance_id'].tolist(), masks):
                key = f"{int(sample['bank_ids'])}/{sample['seq_name']}/{int(sample['ids'][0])}/{instance}".encode()
                point = SceneSamplingMixin._sample_center_point_from_mask(
                    mask.numpy(), np.random.default_rng(zlib.crc32(key)),
                    self.prompt_point_center_fraction)
                if point is None:
                    raise ValueError(f'Empty anchor mask in frozen panel: {self.paths[index]}')
                points.append(point)
            sample['prompt_points'] = torch.from_numpy(np.stack(points)).to(previous)
            if 'crop_source_points' in sample:
                source_h, source_w = sample['crop_source_image'].shape[-2:]
                image_h, image_w = sample['images'].shape[-2:]
                scale = previous.new_tensor([source_w / image_w, source_h / image_h])
                scale = scale * sample['crop_source_scale']
                sample['crop_source_points'] = (sample['crop_source_points']
                    + (sample['prompt_points'] - previous) * scale)
        return sample


class FrozenPanelLoader:
    def __init__(self, panel, max_img_per_gpu=40, num_workers=2,
                 prompt_point_mode='stored', prompt_point_center_fraction=.7,
                 camera_targets_path=None, **kwargs):
        self.dataset = FrozenPanelDataset(panel, prompt_point_mode, prompt_point_center_fraction,
                                          camera_targets_path)
        self.batch_size = max_img_per_gpu // 4
        self.num_workers = num_workers

    def get_loader(self, epoch):
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        world = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        return DataLoader(self.dataset, batch_size=self.batch_size,
                          sampler=list(range(rank, len(self.dataset), world)),
                          num_workers=self.num_workers, collate_fn=candidate_collate)
