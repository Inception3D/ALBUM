import random

import numpy as np


class SceneSampleRetry(RuntimeError):
    pass


def validate_instance_range(values):
    if values is None:
        return None
    if (len(values) != 2 or any(isinstance(x, bool) or int(x) != x for x in values)
            or not 1 <= int(values[0]) <= int(values[1])):
        raise ValueError('instance_count_range must be two integers with 1 <= min <= max')
    return int(values[0]), int(values[1])


def instance_count_for_step(bounds, seed, epoch, step, repeats=1, schedule=None):
    if repeats < 1:
        raise ValueError('instance_count_repeats must be positive')
    update = int(step) // int(repeats)
    if schedule:
        return int(schedule[update % len(schedule)])
    rng = random.Random((int(seed) + 1) * 1000000007 + int(epoch) * 100003 + update)
    return rng.randint(*bounds)


class InstanceCountIndex:
    def __init__(self, dataset):
        if dataset._mask_vis_idx is None:
            raise ValueError('Variable instance counts require the mask visibility cache')
        self.dataset = dataset
        self.capacities = np.asarray([
            self._scene_capacity(scene) for scene in dataset.sequence_list
        ], dtype=np.int32)
        self._eligible = {}
        self._occurrence_capacities = None

    def _slice(self, scene):
        row = self.dataset._mask_vis_idx.get(scene)
        if row is None:
            return slice(0, 0)
        start = int(self.dataset._mask_vis_starts[row])
        return slice(start, start + int(self.dataset._mask_vis_counts[row]))

    def _scene_capacity(self, scene):
        values = self.dataset._mask_vis_visible_counts[self._slice(scene)]
        return int(values.max(initial=0))

    def eligible_scenes(self, count):
        if count not in self._eligible:
            self._eligible[count] = np.flatnonzero(self.capacities >= count).tolist()
        return self._eligible[count]

    def choose_reference(self, scene_index, count, *, preserve_scene=False):
        if self.capacities[scene_index] < count:
            if preserve_scene:
                raise SceneSampleRetry(f'Scene capacity {self.capacities[scene_index]} < {count}')
            eligible = self.eligible_scenes(count)
            if not eligible:
                raise RuntimeError(f'No train scene has capacity for {count} distinct instances')
            scene_index = random.choice(eligible)
        region = self._slice(self.dataset.sequence_list[scene_index])
        frames = self.dataset._mask_vis_frame_ids[region]
        counts = self.dataset._mask_vis_visible_counts[region]
        return scene_index, int(random.choice(frames[counts >= count]))

    def occurrence_capacities(self):
        if self._occurrence_capacities is None:
            values = []
            for occurrence in self.dataset.hard_query_occurrences:
                region = self._slice(str(occurrence['scene']))
                frames = self.dataset._mask_vis_frame_ids[region]
                target = int(occurrence['ref_frame'])
                pos = int(np.searchsorted(frames, target))
                counts = self.dataset._mask_vis_visible_counts[region]
                values.append(int(counts[pos]) if pos < len(frames) and frames[pos] == target else 0)
            self._occurrence_capacities = np.asarray(values, dtype=np.int32)
        return self._occurrence_capacities


def instance_count_index(dataset):
    index = getattr(dataset, '_variable_instance_index', None)
    if index is None:
        index = dataset._variable_instance_index = InstanceCountIndex(dataset)
    return index
