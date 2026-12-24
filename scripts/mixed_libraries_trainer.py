import argparse
from contextlib import nullcontext
import gzip
import hashlib
import json
import logging
import os
from pathlib import Path
import sys

os.environ['NUMPY_MADVISE_HUGEPAGE'] = '0'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from album.model.forward_policy import disable_forward_memory_saving
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'training'), str(ROOT / 'scripts')]

import torch
import torch.distributed as dist
import torch.nn.functional as F
from omegaconf import OmegaConf

from trainer import Trainer, next_train_data_iter_from_progress
from losses.layout import compute_layout_loss
from train_utils.reference_attention import SelectedReferenceAttention
from train_utils.staged_training import is_layout_parameter
from train_utils.wandb_writer import LAYOUT_CORE_METRICS


class MixedTrainer(Trainer):
    def __init__(self, library_names=None, **kwargs):
        count = (len(kwargs['data'].train.dataset.libraries)
                 + len(kwargs['data'].train.dataset.get('prepared_libraries', ())))
        defaults = ('ase', 'internscenes')
        self.library_names = tuple(library_names) if library_names is not None else tuple(
            defaults[i] if i < len(defaults) else f'bank_{i}' for i in range(count))
        if (len(self.library_names) != count or len(set(self.library_names)) != count
                or any(not isinstance(name, str) or not name for name in self.library_names)):
            raise ValueError('library_names must identify each training library exactly once')
        super().__init__(**kwargs)
        resume_step = int(self.steps.get('train', 0))
        self._resume_visual_step = resume_step + 1 if resume_step else None
        effective_limit = (
            len(self.train_dataset.batch_sampler) // self.gradient_accumulation_steps
            if self.limit_train_batches is None else int(self.limit_train_batches)
        )
        if resume_step and self._resume_where is not None:
            expected_start = next_train_data_iter_from_progress(
                where=self._resume_where,
                max_epochs=self.max_epochs,
                epoch=int(self.epoch),
                limit_train_batches=effective_limit,
                train_steps=resume_step,
            ) * self.gradient_accumulation_steps
            configured_start = int(getattr(self.data_conf.train, 'resume_start_step', 0))
            if configured_start != expected_start:
                raise RuntimeError(
                    f'Resume sampler offset mismatch: configured={configured_start}, '
                    f'checkpoint requires={expected_start}'
                )
        suffix = f'_resume_{resume_step}' if resume_step else ''
        path = Path(self.logging_conf.log_dir) / f'visits{suffix}_rank{self.distributed_rank}.jsonl.gz'
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f'Refusing silent sampler replay: {path}')
        self.visits = gzip.open(path, 'wt', compresslevel=1)
        self._bank_metrics = None
        self._core_group_metrics = bool(self.loss_conf.layout.get('return_instance_metrics', False))
        self.instance_batch_checks = []
        self.train_peak_cuda_gib = 0.
        self._train_group_stats = {}
        self._micro_step_index = 0
        self.library_sampling = self.train_dataset.batch_sampler.library_sampling
        logging.info('Training sampling: mode=%s, library_scenes=%s, instance_count_range=%s',
                     self.library_sampling, self.train_dataset.dataset.lengths,
                     getattr(self.data_conf.train, 'instance_count_range', None))
        needed_microbatches = effective_limit * self.gradient_accumulation_steps
        if len(self.train_dataset.batch_sampler) < needed_microbatches:
            raise ValueError(f'Train sampler needs {needed_microbatches} microbatches per epoch')

    def _library_sources(self):
        return getattr(self, 'library_names', ('ase', 'internscenes'))

    def save_checkpoint(self, epoch, checkpoint_names=None):
        super().save_checkpoint(epoch, checkpoint_names)
        step = int(self.steps.get('train', 0))
        if self.distributed_rank == 0 and step in (5000, 10000, 15000, 20000):
            source = Path(self.checkpoint_conf.save_dir) / 'checkpoint.pt'
            target = source.with_name(f'checkpoint_{step}.pt')
            if source.exists() and not target.exists():
                state = torch.load(source, map_location='cpu', mmap=True, weights_only=False)
                if int(state['steps']['train']) == step:
                    os.link(source, target)

    def train_epoch(self, loader):
        records = getattr(self.train_dataset.dataset, 'scene_records', None)
        if records is None:
            return super().train_epoch(loader)
        sampler = self.train_dataset.batch_sampler
        resume_offset = sampler.resume_start_step if sampler._resume_pending else 0
        self._scene_seen = set(sampler.prefix_indices(resume_offset))
        self._scene_fallbacks = 0
        self._scene_cpu_plan = None
        if getattr(self.train_dataset, 'scene_epoch_cpu_checks', False):
            from data.scene_epoch_runtime import SceneEpochCPUPlan
            self._scene_cpu_plan = SceneEpochCPUPlan(sampler, resume_offset)
            self._scene_seen = self._scene_cpu_plan.seen
            if dist.is_initialized():
                assert (sampler.rank, sampler.world_size) == (dist.get_rank(), dist.get_world_size())
                fingerprints = [None] * dist.get_world_size()
                dist.all_gather_object(fingerprints, self._scene_cpu_plan.fingerprint)
                if len(set(fingerprints)) != 1:
                    raise RuntimeError('Distributed scene plans disagree')
            logging.info('Scene epoch %d: CPU checks; shared plan %s; no per-step count collectives',
                         self.epoch, self._scene_cpu_plan.fingerprint[:16])
        result = super().train_epoch(loader)
        counts = torch.zeros(len(self.train_dataset.dataset), dtype=torch.int32, device=self.device)
        if self._scene_seen:
            counts[list(self._scene_seen)] = 1
        fallbacks = torch.tensor(self._scene_fallbacks, device=self.device)
        if dist.is_initialized():
            dist.all_reduce(counts)
            dist.all_reduce(fallbacks)
        if (counts > 1).any():
            raise RuntimeError('Duplicate scene visits across ranks in one scene epoch')
        expected = torch.tensor(sorted(records), device=self.device)
        visited = int(counts[expected].sum())
        if visited != int(counts.sum()):
            raise RuntimeError('Training visited a scene outside the audited epoch')
        full = visited == len(records)
        reached_limit = self.max_train_steps is not None and self.steps['train'] >= self.max_train_steps
        if not full and not reached_limit:
            raise RuntimeError(f'Incomplete scene epoch: {visited}/{len(records)}')
        report = dict(epoch=int(self.epoch), step=int(self.steps['train']),
                      eligible_scenes=len(records), visited_scenes=visited,
                      coverage_pct=100. * visited / len(records), full_epoch=full,
                      duplicates=0, scene_substitutions=0, fallback_draws=int(fallbacks),
                      original_scenes=len(self.train_dataset.dataset))
        if self.rank == 0:
            path = Path(self.logging_conf.log_dir) / 'scene_coverage.jsonl'
            with path.open('a') as stream:
                stream.write(json.dumps(report) + '\n')
            logging.info('Scene epoch coverage: %s', json.dumps(report))
        self._scene_seen = None
        self._scene_cpu_plan = None
        return result

    def _prepare_train_batch(self, batch):
        plan = getattr(self, '_scene_cpu_plan', None)
        if plan is not None:
            batch = plan.prepare(batch)
            self._scene_fallbacks = plan.fallbacks
        return batch

    def _prepare_scene_epoch_batch(self, batch):
        from data.scene_epoch import take_instances
        local_batch, local_count = map(int, batch['gt_id'].shape)
        stats = torch.tensor([local_count, local_batch], device=batch['gt_id'].device)
        values = [stats]
        if dist.is_initialized():
            values = [torch.empty_like(stats) for _ in range(dist.get_world_size())]
            dist.all_gather(values, stats)
        values = torch.stack(values)
        count = int(values[:, 0].min())
        global_batch = int(values[:, 1].sum())
        batch = take_instances(batch, count, batched=True)
        batch['requested_instance_count'] = torch.full_like(batch['requested_instance_count'], count)
        batch['_scene_ddp_weight'] = local_batch * len(values) / global_batch
        indices = batch['scene_global_index'].tolist()
        if len(indices) != len(set(indices)) or self._scene_seen.intersection(indices):
            raise RuntimeError('Repeated scene within a no-replacement training epoch')
        self._scene_seen.update(indices)
        self._scene_fallbacks += int(batch['scene_fallback'].sum())
        return batch

    def _step(self, batch, model, phase, loss_meters, *, advance_step=True):
        cpu_metadata = batch.get('_scene_cpu') if phase == 'train' else None
        if phase == 'train' and 'scene_global_index' in batch and cpu_metadata is None:
            batch = self._prepare_scene_epoch_batch(batch)
        if phase == 'train' and 'requested_instance_count' in batch and cpu_metadata is None:
            n = int(batch['gt_id'].shape[1])
            assert (batch['requested_instance_count'] == n).all()
            if dist.is_initialized():
                bounds = torch.tensor([n, -n], device=batch['gt_id'].device)
                dist.all_reduce(bounds, op=dist.ReduceOp.MAX)
                if bounds[0] != -bounds[1]:
                    raise RuntimeError(f'Ranks sampled different instance counts: {bounds.tolist()}')
        batch['global_step'] = self.steps.get(phase, 0)
        kwargs = dict(x=batch['images'], gt_id=self._layout_conditioning_ids(batch, phase),
                      prompt_points=batch['prompt_points'], candidate_ids=batch['candidate_ids'],
                      bank_ids=batch['bank_ids'])
        for key in ('reference_features', 'reference_images', 'reference_patch_features', 'reference_tail_images', 'reference_image_indices', 'reference_directions', 'layout_references', 'crop_source_image', 'crop_source_points', 'crop_source_scale'):
            if key in batch:
                kwargs[key] = batch[key]
        for key in ('support_prompt_points', 'support_prompt_views', 'prompt_views'):
            if key in batch:
                kwargs[key] = batch[key]
        attention = self._select_reference_attention(batch, model, phase)
        with attention[0] if attention is not None else nullcontext():
            prediction = model(**kwargs)
        if attention is not None:
            self._log_reference_attention(attention, prediction, batch)
        losses = self._compute_loss(prediction, batch, phase)
        per_instance = losses.get('_instance_metrics')
        self._update_and_log_scalars({**prediction, **losses, **batch}, phase,
                                    self.steps[phase], loss_meters, write_step=advance_step)
        if phase == 'train':
            if 'requested_instance_count' in batch and cpu_metadata is None:
                n = int(batch['gt_id'].shape[1])
                assert (batch['requested_instance_count'] == n).all()
                assert all(row.unique().numel() == n for row in batch['instance_id'])
                assert batch['instance_masks'].shape[1] == batch['layout'].shape[1] == n
                assert batch['prompt_points'].shape[1] == n
            if cpu_metadata is None:
                counts = torch.bincount(batch['bank_ids'], minlength=len(self._library_sources()))
                if counts.numel() != len(self._library_sources()) or not counts.sum():
                    raise RuntimeError(f'Invalid mixed batch: {counts.tolist()}')
                if (getattr(self, 'library_sampling', 'scene_proportional') == 'balanced'
                        and (not torch.all(counts == counts[0]) or not counts[0])):
                    raise RuntimeError(f'Unbalanced mixed batch: {counts.tolist()}')
                if batch['target_unseen_asset'].any():
                    raise RuntimeError('Heldout target entered training')
                cpu_metadata = dict(banks=batch['bank_ids'].tolist(),
                    instance_count=int(batch['gt_id'].shape[1]),
                    instances=batch['instance_id'].tolist() if 'instance_id' in batch else None,
                    scenes=batch['seq_name'], assets=batch['gt_id'].tolist(), frames=batch['ids'].tolist(),
                    scene_indices=batch['scene_global_index'].tolist() if 'scene_global_index' in batch else None,
                    scene_fallbacks=batch['scene_fallback'].tolist() if 'scene_fallback' in batch else None)
            self.visits.write(json.dumps(dict(step=int(self.steps[phase]),
                micro_step=self._micro_step_index, epoch=int(getattr(self, 'epoch', 0)),
                **cpu_metadata)) + '\n')
            self._micro_step_index += 1
            with torch.no_grad():
                target = batch['target_candidate_index']
                logits = prediction['cls_logits']
                if per_instance is None:
                    ce = F.cross_entropy(logits.float().flatten(0, 1), target.flatten(), reduction='none').reshape_as(target)
                    correct = logits.argmax(-1) == target
                    top5 = (logits.topk(min(5, logits.shape[-1]), dim=-1).indices == target[..., None]).any(-1)
                for bank, name in enumerate(self._library_sources()):
                    mask = (batch['bank_ids'] == bank)[:, None].expand_as(target)
                    stat = (torch.stack([mask.sum(), *(torch.where(mask, per_instance[key].double(), 0.).sum()
                                                       for key in LAYOUT_CORE_METRICS)])
                            if per_instance is not None else
                            torch.stack([correct[mask].float().sum(), top5[mask].float().sum(),
                                         ce[mask].sum(), mask.sum()]))
                    self._train_group_stats[name] = self._train_group_stats.get(name, 0) + stat
                if advance_step:
                    frequency = max(1, int(getattr(getattr(self, 'logging_conf', None),
                                                   'group_metric_frequency', 1)))
                    next_step = int(self.steps[phase]) + 1
                    val_frequency = int(getattr(self, 'val_step_freq', 0))
                    flush = (next_step % frequency == 0
                             or next_step == getattr(self, 'max_train_steps', None)
                             or (val_frequency > 0 and next_step % val_frequency == 0))
                    if flush:
                        names = list(self._train_group_stats)
                        packed = torch.stack([self._train_group_stats[name] for name in names])
                        if dist.is_initialized():
                            dist.all_reduce(packed)
                        totals = packed[:, 0] if per_instance is not None else packed[:, 3]
                        reduced = ((packed[:, 1:] / totals[:, None].clamp_min(1)) if per_instance is not None
                                   else (packed[:, :3] / totals[:, None].clamp_min(1))).cpu().tolist()
                        values = {}
                        for name, stat, count in zip(names, reduced, totals.cpu().tolist()):
                            if not count:
                                continue
                            prefix = f'train/{name}/seen'
                            values.update({f'{prefix}/{key}': value for key, value in zip(
                                LAYOUT_CORE_METRICS if per_instance is not None else
                                ('acc_classification', 'acc_top5', 'loss_classification'), stat)})
                        if per_instance is not None:
                            combined = packed.sum(0)
                            values.update({f'train/seen/{key}': float(value / combined[0])
                                           for key, value in zip(LAYOUT_CORE_METRICS, combined[1:])})
                        if self.rank == 0:
                            self.wandb_writer.log_dict(values, int(self.steps[phase]))
                        self._train_group_stats.clear()
                    self._micro_step_index = 0
                    if self.steps[phase] % 100 == 0:
                        self.visits.flush()
        elif self._bank_metrics is not None:
            self._accumulate_eval(prediction, batch, per_instance)
        self._log_mixed_visuals(prediction, batch, phase, advance_step=advance_step)
        if advance_step:
            self.steps[phase] += 1
        if phase == 'train' and '_scene_ddp_weight' in batch:
            losses['_ddp_scene_weight'] = batch['_scene_ddp_weight']
        return losses

    def _select_reference_attention(self, batch, model, phase):
        if (phase != 'val' or self.rank != 0
                or not getattr(self.logging_conf, 'log_reference_attention', False)
                or getattr(self, '_cur_data_iter', -1) != getattr(self, '_reference_attention_batch', -2)):
            return None
        eligible = (batch['gt_id'] >= 0).nonzero().tolist()
        if not eligible:
            return None
        identity = (int(self.steps['train']), getattr(self, '_val_pass_idx', 0))
        choice = int(hashlib.sha256(repr(identity).encode()).hexdigest(), 16) % len(eligible)
        row, instance = eligible[choice]
        candidate = int(batch['target_candidate_index'][row, instance])
        net = model.module if hasattr(model, 'module') else model
        matcher = net.instance_latent_decoder.reference_candidates
        tokens = matcher.tokens_per_candidate
        scorer = matcher.attention_scorer
        read = scorer.extra_reads[-1] if getattr(scorer, 'extra_reads', None) else scorer.scene_read
        capture = SelectedReferenceAttention(read,
            instance=row * batch['gt_id'].shape[1] + instance,
            candidate=candidate, tokens_per_candidate=tokens)
        return capture, row, instance, net

    def _log_reference_attention(self, attention, prediction, batch):
        import wandb
        from visualize_reference_attention import scene_maps, render, crop_rgb_images

        capture, row, instance, net = attention
        sample = {key: batch[key][row].detach().cpu()
                  for key in ('images', 'instance_masks', 'prompt_points', 'crop_source_image',
                              'crop_source_points', 'crop_source_scale') if key in batch and batch[key] is not None}
        mode = net.instance_latent_decoder.reference_candidates.memory_mode
        maps, _, cameras, _, metrics = scene_maps(capture.weights(), mode, sample, net, instance)
        step = int(self.steps['train'])
        source = self._library_sources()[int(batch['bank_ids'][row])]
        bank = {'ase': 'ASE', 'internscenes': 'InternScenes'}.get(source, source)
        cohort = 'unseen' if bool(batch['target_unseen_asset'][row, instance]) else 'seen'
        target = int(batch['gt_id'][row, instance])
        predicted_index = int(prediction['cls_logits'][row, instance].argmax())
        predicted = int(batch['candidate_ids'][row, predicted_index])
        scene = batch['seq_name'][row]
        title = (f'Step {step} | {bank} {cohort} | {scene} | click {instance}\n'
                 f'Observed reference = GT asset {target}; predicted asset = {predicted}')
        directory = Path(self.logging_conf.log_dir) / 'reference_attention'
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f'reference_to_memory_step_{step:06d}.png'
        crop_images = crop_rgb_images(sample, net, instance) if getattr(net, 'point_crop_scales', ()) else None
        render(path, sample, {'instance': instance}, maps, cameras, mode, title, metrics, crop_images)
        self.wandb_writer.log_dict({
            'val/attention/reference_to_memory': wandb.Image(str(path), caption=title +
                '\nGT candidate selection and mask outlines are diagnostics only; no GT classification input.')
        }, step)
        logging.info('Reference-to-memory attention image: %s', path)

    @staticmethod
    def _visual_scene(prediction, batch, row, instances):
        batch_fields = {'images', 'instance_masks', 'prompt_points', 'gt_id', 'layout', 'bank_ids',
                        'target_unseen_asset', 'obs_centroid', 'obs_instance_valid'}
        prediction_fields = {'cls_logits', 'cls_leaf_logits', 'cls_mask_logits', 'candidate_ids', 'layout',
                             'layout_pred_basis',
                             'layout_center_residual', 'layout_basis_valid'}
        scene_fields = {'images', 'bank_ids', 'candidate_ids'}
        def select(source, fields):
            result = {}
            for key in fields:
                value = source.get(key)
                if not torch.is_tensor(value):
                    continue
                value = value[row:row + 1].detach()
                if key not in scene_fields:
                    value = value[:, instances.to(value.device)]
                result[key] = value.cpu()
            return result
        small = select(batch, batch_fields)
        small['visual_instance_indices'] = instances.detach().cpu().nonzero(as_tuple=True)[0][None]
        names = batch.get('seq_name')
        if names is not None:
            small['seq_name'] = [names[row]]
        return select(prediction, prediction_fields), small

    @torch.no_grad()
    def _log_mixed_visuals(self, prediction, batch, phase, *, advance_step=True):
        conf = getattr(self, 'logging_conf', None)
        if not getattr(conf, 'log_visuals', False):
            return
        frequency = int(conf.log_visual_frequency.get(phase, 0))
        if frequency <= 0:
            return
        if phase == 'train' and (
            self.rank != 0 or not advance_step or (
                self.steps['train'] % frequency != 0
                and self.steps['train'] != getattr(self, '_resume_visual_step', None)
            )
        ):
            return
        banks = batch['bank_ids'].detach().cpu()
        ids = batch['gt_id'].detach().cpu()
        unseen = batch['target_unseen_asset'].detach().cpu().bool()
        groups = ('seen', 'unseen') if phase == 'val' else ('seen',)
        if phase == 'val' and not hasattr(self, '_visual_examples'):
            self._visual_examples = {}
        for bank, source in enumerate(self._library_sources()):
            for group in groups:
                mask = (banks == bank)[:, None] & (unseen == (group == 'unseen')) & (ids >= 0)
                rows = mask.any(dim=1).nonzero(as_tuple=True)[0].tolist()
                for row in rows:
                    if phase == 'train':
                        small_pred, small_batch = self._visual_scene(prediction, batch, row, mask[row])
                        self._render_mixed_visuals(small_pred, small_batch, phase,
                                                  f'{phase}/{source}/{group}')
                        break
                    identity = (getattr(self, '_val_pass_idx', 0), bank, group,
                                self.rank, getattr(self, '_cur_data_iter', 0), row)
                    priority = hashlib.sha256(repr(identity).encode()).hexdigest()
                    key = (bank, group)
                    previous = self._visual_examples.get(key)
                    if previous is not None and previous['priority'] <= priority:
                        continue
                    small_pred, small_batch = self._visual_scene(prediction, batch, row, mask[row])
                    self._visual_examples[key] = dict(priority=priority,
                        prediction=small_pred, batch=small_batch)

    def _render_mixed_visuals(self, prediction, batch, phase, prefix):
        step = int(self.steps.get('train', 0))
        uses_gt = phase == 'train' and getattr(self, 'layout_train_conditioning', 'gt') == 'gt'
        conditioning = 'layout_gt_id' if uses_gt else 'layout_predicted_id'
        tag = f'{prefix}/{conditioning}'
        if not getattr(self.logging_conf, 'predicted_layout_only', False):
            self._log_tb_visuals(batch, phase, step, force=True,
                                 predictions=prediction, log_prefix=tag)
        self._log_3d_instance_viz(prediction, batch, phase, step,
                                  force=True, log_prefix=tag)

    def _flush_validation_visuals(self):
        conf = getattr(self, 'logging_conf', None)
        if not getattr(conf, 'log_visuals', False) or conf.log_visual_frequency.get('val', 0) <= 0:
            return
        local = getattr(self, '_visual_examples', {})
        if dist.is_initialized():
            group = getattr(self, '_visual_gather_group', None)
            if group is None:
                group = self._visual_gather_group = dist.new_group(backend='gloo')
            gathered = [None] * dist.get_world_size() if self.rank == 0 else None
            dist.gather_object(local, gathered, dst=0, group=group)
        else:
            gathered = [local]
        self._visual_examples = {}
        if self.rank != 0:
            return
        selected = {}
        for candidates in gathered:
            for key, value in candidates.items():
                if key not in selected or value['priority'] < selected[key]['priority']:
                    selected[key] = value
        for (bank, group), value in sorted(selected.items()):
            source = self._library_sources()[bank]
            self._render_mixed_visuals(value['prediction'], value['batch'], 'val',
                                      f'val/{source}/{group}')

    def _accumulate_eval(self, prediction, batch, per_instance=None):
        target = batch['target_candidate_index']
        logits = prediction['cls_logits'].float()
        ce = F.cross_entropy(logits.flatten(0, 1), target.flatten(), reduction='none').reshape_as(target)
        correct = logits.argmax(-1) == target
        top5 = (logits.topk(5, dim=-1).indices == target[..., None]).any(-1)
        for bank in range(len(self._library_sources())):
            rows = batch['bank_ids'] == bank
            if not rows.any():
                continue
            if per_instance is None:
                small = {key: batch[key][rows] for key in ('gt_id', 'layout', 'target_unseen_asset', 'bank_ids')}
                layout_conf = OmegaConf.to_container(self.loss_conf.layout, resolve=True)
                layout_conf.pop('weight', None)
                small_prediction = {key: prediction[key][rows] for key in (
                    'layout', 'layout_base', 'layout_candidates_initial', 'layout_candidates',
                    'pose_scores', 'pose_selected_index') if key in prediction}
                pred_loss = compute_layout_loss(small_prediction, small, **layout_conf)
            for group, name in enumerate(('seen', 'unseen')):
                mask = rows[:, None].expand_as(target) & (batch['target_unseen_asset'] == bool(group))
                if per_instance is not None:
                    self._bank_metrics[bank, group] += torch.stack([
                        mask.sum(), *(per_instance[key][mask].double().sum() for key in LAYOUT_CORE_METRICS)])
                else:
                    self._bank_metrics[bank, group, :4] += torch.stack([
                        mask.sum(), correct[mask].sum(), top5[mask].sum(), ce[mask].sum()]).double()
                    self._bank_metrics[bank, group, 4] += pred_loss[f'asset_eval_{name}_layout_loss_sum']
                    self._bank_metrics[bank, group, 5] += pred_loss[f'asset_eval_{name}_layout_meshl1_sum']
            codes = batch['gt_id'][rows].flatten()
            self._asset_metrics[bank, :, 0] += torch.bincount(codes, minlength=self._asset_metrics.shape[1])
            self._asset_metrics[bank, :, 1] += torch.bincount(codes, weights=correct[rows].flatten().double(), minlength=self._asset_metrics.shape[1])
            self._asset_metrics[bank, :, 2] += torch.bincount(codes, weights=batch['target_unseen_asset'][rows].flatten().double(), minlength=self._asset_metrics.shape[1])

    @torch.no_grad()
    def val_epoch(self, loader):
        model = self.model.module if hasattr(self.model, 'module') else self.model
        count = max(b.count for b in model.instance_latent_decoder.reference_bank.banks.values())
        core_metrics = getattr(self, '_core_group_metrics', False)
        bank_count = len(self._library_sources())
        self._bank_metrics = torch.zeros(bank_count, 2, 1 + len(LAYOUT_CORE_METRICS) if core_metrics else 6,
                                        dtype=torch.float64, device=self.device)
        self._asset_metrics = torch.zeros(bank_count, count, 3, dtype=torch.float64, device=self.device)
        self._visual_examples = {}
        if getattr(self.logging_conf, 'log_reference_attention', False):
            batches = min(len(loader), self.limit_val_batches or len(loader))
            self._reference_attention_batch = (getattr(self, '_val_pass_idx', -1) + 1) % max(1, batches)
        result = super().val_epoch(loader)
        if dist.is_initialized():
            dist.all_reduce(self._bank_metrics)
            dist.all_reduce(self._asset_metrics)
        summary = {}
        names = ['count', 'acc_classification', 'acc_top5', 'loss_classification',
                 'layout_predicted_id/loss', 'layout_predicted_id/meshl1']
        if core_metrics:
            names = ['count', *LAYOUT_CORE_METRICS]
        for bank, source in enumerate(self._library_sources()):
            assets = self._asset_metrics[bank]
            for group, cohort in enumerate(('seen', 'unseen')):
                values = self._bank_metrics[bank, group]
                n = values[0].item()
                if not n:
                    continue
                prefix = f'val/{source}/{cohort}'
                for j, name in enumerate(names):
                    summary[f'{prefix}/{name}'] = values[j].item() / (n if j else 1)
                mask = (assets[:, 0] > 0) & ((assets[:, 2] > 0) == bool(group))
                summary[f'{prefix}/asset_count'] = mask.sum().item()
                summary[f'{prefix}/macro_asset_top1'] = (assets[mask, 1] / assets[mask, 0]).mean().item()
        if core_metrics:
            for group, cohort in enumerate(('seen', 'unseen')):
                values = self._bank_metrics[:, group].sum(0)
                if values[0] > 0:
                    summary.update({f'val/{cohort}/{key}': float(value / values[0])
                                    for key, value in zip(LAYOUT_CORE_METRICS, values[1:])})
        if self.rank == 0:
            self.wandb_writer.log_dict(summary, int(self.steps['train']))
            path = Path(self.logging_conf.log_dir) / 'mixed_validation.jsonl'
            with path.open('a') as f:
                f.write(json.dumps(dict(step=int(self.steps['train']), **summary)) + '\n')
            logging.info('Mixed-library validation: %s', json.dumps(summary))
        self._flush_validation_visuals()
        self._bank_metrics = self._asset_metrics = None
        return result


def parameter_sha256(module):
    digest = hashlib.sha256()
    for name, parameter in module.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    cfg = OmegaConf.load(args.config)
    import numpy as np
    print(f'CPU allocation policy: NUMPY_MADVISE_HUGEPAGE=0; NumPy advice={np._core.multiarray._get_madvise_hugepage()}', flush=True)
    disable_forward_memory_saving(cfg.model.config)
    if cfg.model.config.get('samv') is not None and int(cfg.get('gradient_accumulation_steps', 1)) != 1:
        raise ValueError('SAM-V training requires a physical batch with gradient_accumulation_steps=1')
    assert cfg.loss.layout.weight > 0
    if not cfg.checkpoint.resume_model_only:
        assert str(cfg.checkpoint.resume_checkpoint_path).endswith('.pt')
    trainer = MixedTrainer(**cfg)
    observed, handles, before = {}, [], {}
    model = trainer.model.module if hasattr(trainer.model, 'module') else trainer.model
    samv = getattr(model.instance_latent_decoder, 'samv_instance', None) is not None
    encoder = model.reference_encoder
    encoder_probes = (() if encoder is None or not args.smoke else
                      tuple('reference_encoder.' + name for name in encoder.gradient_probe_names()))
    trainable_encoder_probes = tuple(name for name in encoder_probes
                                    if model.get_parameter(name).requires_grad)
    frozen_encoder = encoder is not None and not any(p.requires_grad for p in encoder.parameters())
    frozen_feature_modules = {}
    frozen_feature_checks = {}
    encoder_digest_before = None
    reference_memory_token_counts = set()
    layout_memory_token_counts = set()
    backbone_input_shapes = set()
    reference_pool_input_tokens = set()
    stage_observations = []
    conditioning_observations = []
    samv_mask_bias_checks = []
    shared_instance_memory_checks = []
    shared_memory_audit = {}
    pose_search_checks = []
    layout_projection_checks = []
    pose_loss_checks = []
    camera_loss_checks = []
    library_loss_checks = []
    instance_batch_checks = []
    train_peak_cuda_gib = [0.]
    pose_search = getattr(model.instance_latent_decoder, 'pose_search', None)
    shared_instance_memory = model.instance_latent_decoder.layout_memory_mode == 'shared_instance'
    if args.smoke:
        task_head = model.instance_latent_decoder
        if not task_head.layout_projection_enabled:
            assert cfg.model.config.layout_shape_projection_path is None
            assert task_head._orbit_projection_banks is task_head._orthographic_orbit_banks is None
            assert task_head._projection_libraries is None
            def reject_projection(module, inputs):
                raise AssertionError('Disabled layout projection path was executed')
            handles.append(task_head.proj_patchify.register_forward_pre_hook(reject_projection))
            if pose_search is not None:
                handles.append(pose_search.asset_projection.register_forward_pre_hook(reject_projection))
                def verify_no_pose_asset(module, inputs):
                    assert inputs[2].shape[1] == 0
                handles.append(pose_search.register_forward_pre_hook(verify_no_pose_asset))
            def verify_no_layout_projection(module, inputs):
                assert inputs[0].shape[1] == task_head.n_layout_tokens + 1
                layout_projection_checks.append(dict(training=model.training,
                    projection_enabled=False, projection_tokens=0,
                    layout_query_tokens=int(inputs[0].shape[1])))
            handles.append(task_head.layout_decoder.register_forward_pre_hook(verify_no_layout_projection))
        if len(trainer._library_sources()) > 2:
            def verify_library_loss(module, inputs, output):
                prediction, batch = inputs
                if not cfg.model.config.get('camera_supervision', False):
                    assert 'camera_pose_encoding' not in prediction and 'loss_camera' not in output
                    assert all(not p.requires_grad for p in model.cam_dec.parameters())
                for bank in batch['bank_ids'].unique().tolist():
                    rows = batch['bank_ids'] == bank
                    value = output['_instance_metrics']['loss_layout'][rows]
                    assert torch.isfinite(value).all() and value.mean() > 0
                    library_loss_checks.append(dict(bank=bank, training=model.training,
                        instances=value.numel(), loss_layout=float(value.mean())))
            handles.append(trainer.loss.register_forward_hook(verify_library_loss))
        if samv and not cfg.model.config.get('mask_query', {}).get('enabled', False):
            assert getattr(model.instance_latent_decoder.reference_candidates, 'mask_query', None) is None
        if cfg.model.config.get('camera_supervision', False):
            assert cfg.loss.camera.weight > 0 and 'cam_dec' not in cfg.optim.frozen_module_names
            def verify_camera_loss(module, inputs, output):
                prediction, batch = inputs
                assert prediction['camera_pose_encoding'].shape == (*batch['images'].shape[:2], 9)
                values = {key: float(output[key].detach()) for key in
                          ('loss_camera', 'loss_camera_rotation', 'loss_camera_translation', 'loss_camera_fov')}
                assert all(np.isfinite(value) and value >= 0 for value in values.values()), values
                camera_loss_checks.append(dict(training=model.training, **values))
            handles.append(trainer.loss.register_forward_hook(verify_camera_loss))
        if pose_search is not None:
            def verify_pose_search(module, inputs, output):
                scores = output['pose_scores']
                selected = scores.argmax(-1)
                assert torch.equal(selected, output['pose_selected_index'])
                chosen = output['layout_candidates'].gather(
                    2, selected[..., None, None].expand(-1, -1, 1, 10)).squeeze(2)
                torch.testing.assert_close(chosen, output['layout'], rtol=0, atol=0)
                assert torch.isfinite(chosen).all() and torch.isfinite(scores).all()
                pose_search_checks.append(dict(training=module.training, score_selected=True,
                                               candidates=int(scores.shape[-1])))
            handles.append(pose_search.register_forward_hook(verify_pose_search))
            if cfg.loss.layout.pose_search.get('rank_loss') == 'set_ce':
                def verify_pose_loss(module, inputs, output):
                    keys = ('loss_layout_pose_set_ce', 'pose_selection_set_hit',
                            'pose_acceptable_probability', 'pose_refine_candidates',
                            'pose_oracle_meshl1', 'pose_selection_gap', 'debug_loss_layout_weighted')
                    if cfg.loss.layout.pose_search.get('regret_weight', 0) > 0:
                        keys += ('loss_layout_pose_regret', 'pose_expected_excess_meshl1')
                    metrics = {key: float(output[key].detach()) for key in keys}
                    assert all(torch.isfinite(output[key]).all() for key in keys), metrics
                    assert metrics['debug_loss_layout_weighted'] > 0
                    assert metrics['loss_layout_pose_set_ce'] >= 0
                    assert 0 <= metrics['pose_selection_set_hit'] <= 1
                    assert 0 <= metrics['pose_acceptable_probability'] <= 1.000001
                    assert 1 <= metrics['pose_refine_candidates'] <= pose_search.num_candidates
                    pose_loss_checks.append(dict(training=model.training, rank_loss='set_ce',
                                                 mode=cfg.loss.layout.pose_chamfer_mode, metrics=metrics))
                handles.append(trainer.loss.register_forward_hook(verify_pose_loss))
        for name in ('backbone', 'sam_image_encoder', 'reference_encoder.vit'):
            try:
                module = model.get_submodule(name)
            except AttributeError:
                continue
            if module is not None and not any(p.requires_grad for p in module.parameters()):
                assert not module.training, name
                frozen_feature_modules[name] = module
                frozen_feature_checks[name] = dict(sha256_before=parameter_sha256(module))
        if samv and cfg.model.config.samv.get('refinement_layers', 0):
            expected_frozen = {'sam_image_encoder', 'reference_encoder.vit'}
            if 'backbone' in cfg.optim.frozen_module_names:
                expected_frozen.add('backbone')
            assert set(frozen_feature_modules) == expected_frozen
            allowed = ('instance_latent_decoder.', 'reference_encoder.pool.', 'backbone.')
            if cfg.model.config.get('camera_supervision', False):
                allowed += ('cam_dec.',)
            assert all(not p.requires_grad or name.startswith(allowed)
                       for name, p in model.named_parameters()), 'Only decoder/pooling parameters may train'
        if cfg.data.train.get('instance_count_range'):
            def verify_instance_batch(module, inputs, output):
                prediction, batch = inputs
                n = int(batch['gt_id'].shape[1])
                per = output['_instance_metrics']
                assert all(per[key].shape == batch['gt_id'].shape for key in LAYOUT_CORE_METRICS)
                assert all(torch.isfinite(per[key]).all() for key in LAYOUT_CORE_METRICS)
                assert not any(per[key].requires_grad for key in per)
                assert prediction['layout'].shape[:2] == batch['gt_id'].shape
                assert all(row.unique().numel() == n for row in batch['instance_id'])
                if model.training:
                    assert (batch['requested_instance_count'] == n).all()
                instance_batch_checks.append(dict(
                    training=model.training, count=n, batch_size=int(batch['gt_id'].shape[0]),
                    unique_instances=True, metrics=list(per), loss=float(output['loss'].detach())))
            handles.append(trainer.loss.register_forward_hook(verify_instance_batch))
        def capture_train_peak(optimizer, args, kwargs):
            train_peak_cuda_gib[0] = max(train_peak_cuda_gib[0], torch.cuda.max_memory_allocated() / 2**30)
        handles.append(trainer.optims[0].optimizer.register_step_post_hook(capture_train_peak))
        def capture_conditioning(module, args, kwargs):
            if shared_instance_memory:
                shared_memory_audit.clear()
            mode = trainer.layout_train_conditioning if module.training else 'predicted'
            ids = kwargs.get('ref_code_id')
            assert (ids is None) == (mode == 'predicted'), (mode, ids)
            conditioning_observations.append(dict(training=module.training, mode=mode,
                                                  supplied_gt_ids=ids is not None))
        handles.append(model.instance_latent_decoder.register_forward_pre_hook(
            capture_conditioning, with_kwargs=True))
        if shared_instance_memory:
            task_head = model.instance_latent_decoder
            assert task_head.samv_instance.bias_strength == 0
            assert all(not p.requires_grad for module in (task_head.input_proj, task_head.norm)
                       for p in module.parameters())

            def capture_shared_instance(module, inputs, output):
                assert output['memory_bias'] is None
                shared_memory_audit['instance_calls'] = shared_memory_audit.get('instance_calls', 0) + 1
                shared_memory_audit['condition_ptr'] = output['condition'].data_ptr()

            def capture_shared_normalization(module, inputs, output):
                shared_memory_audit['normalizations'] = shared_memory_audit.get('normalizations', 0) + 1
                shared_memory_audit['memory_id'] = id(output)

            def verify_shared_layout(module, inputs, kwargs):
                assert id(inputs[1]) == shared_memory_audit['memory_id']
                assert kwargs.get('attention_bias') is None
                assert shared_memory_audit['instance_calls'] == shared_memory_audit['normalizations'] == 1
                assert shared_memory_audit.get('matching_reads', 0) > 0
                shared_instance_memory_checks.append(dict(
                    training=module.training, same_memory=True, attention_bias=False,
                    instance_calls=1, normalizations=1, tokens=int(inputs[1].shape[1])))

            handles += [task_head.samv_instance.register_forward_hook(capture_shared_instance),
                        task_head.reference_candidates.object_norm.register_forward_hook(capture_shared_normalization),
                        task_head.layout_decoder.register_forward_pre_hook(verify_shared_layout, with_kwargs=True)]
        if trainer.layout_training_stage is not None:
            stage = trainer.layout_training_stage
            assert 0 < stage.classification_steps < cfg.max_train_steps
            layout_parameters = [(n, p) for n, p in model.named_parameters() if is_layout_parameter(n)]
            def layout_digest():
                digest = hashlib.sha256()
                for name, parameter in layout_parameters:
                    digest.update(name.encode())
                    digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
                return digest.hexdigest()
            initial_layout_digest = layout_digest()
            def verify_stage_before(optimizer, args, kwargs):
                step = int(trainer.steps['train']) - 1
                enabled = stage.layout_enabled(step)
                if not enabled:
                    assert all(p.grad is None for _, p in layout_parameters), 'Frozen layout has gradients'
                    assert all(p not in optimizer.state for _, p in layout_parameters), 'Frozen layout has Adam state'
                else:
                    assert all(p.grad is not None and torch.isfinite(p.grad).all()
                               for _, p in layout_parameters), 'Joint layout gradients are missing/nonfinite'
                stage_observations.append(dict(step=step, layout_enabled=enabled,
                    learning_rates=[group['lr'] for group in optimizer.param_groups]))
            def verify_stage_after(optimizer, args, kwargs):
                record = stage_observations[-1]
                record['layout_parameters_changed'] = layout_digest() != initial_layout_digest
                assert record['layout_parameters_changed'] == record['layout_enabled'], record
                if not record['layout_enabled']:
                    assert all(p not in optimizer.state for _, p in layout_parameters)
            assert len(trainer.optims) == 1
            handles += [trainer.optims[0].optimizer.register_step_pre_hook(verify_stage_before),
                        trainer.optims[0].optimizer.register_step_post_hook(verify_stage_after)]
        def capture_backbone_input(module, inputs):
            backbone_input_shapes.add(tuple(inputs[0].shape))
        handles.append(model.backbone.register_forward_pre_hook(capture_backbone_input))
        handles.append(model.instance_latent_decoder.layout_decoder.register_forward_pre_hook(
            lambda module, inputs: layout_memory_token_counts.add(int(inputs[1].shape[1]))))
        if cfg.model.config.get('reference_scoring_mode', 'relation') == 'attention':
            def capture_reference_memory(module, inputs):
                reference_memory_token_counts.add(int(inputs[1].shape[1]))
                if shared_instance_memory:
                    assert id(inputs[1]) == shared_memory_audit['memory_id']
                    shared_memory_audit['matching_reads'] = shared_memory_audit.get('matching_reads', 0) + 1
                if cfg.model.config.get('reference_memory_mode') == 'full_scene_click':
                    assert inputs[1] is inputs[2], 'Click-feature scorer must not add positional memory PE'
            scorer = model.instance_latent_decoder.reference_candidates.attention_scorer
            decoder49 = cfg.model.config.get('reference_matcher_architecture', 'legacy') == 'decoder49'
            if decoder49:
                assert len(scorer.layers) == 12 and scorer.width == 768
                def capture_decoder_memory(module, inputs, kwargs):
                    query, memory = inputs
                    assert query.shape[-2:] == (49, 768)
                    reference_memory_token_counts.add(int(memory.shape[1]))
                    if shared_instance_memory:
                        assert id(memory) == shared_memory_audit['memory_id']
                        shared_memory_audit['matching_reads'] = shared_memory_audit.get('matching_reads', 0) + 1
                    enabled = model.instance_latent_decoder.samv_instance.bias_strength > 0
                    present = kwargs.get('attention_bias') is not None
                    assert present == enabled
                    samv_mask_bias_checks.append(dict(training=model.training, enabled=present))
                for layer in scorer.layers:
                    handles.append(layer.register_forward_pre_hook(capture_decoder_memory, with_kwargs=True))
            else:
                handles.append(scorer.scene_read.register_forward_pre_hook(capture_reference_memory))
            if samv and not decoder49:
                def capture_mask_bias(module, inputs, kwargs):
                    enabled = model.instance_latent_decoder.samv_instance.bias_strength > 0
                    present = kwargs.get('attn_bias') is not None
                    assert present == enabled, 'Matcher soft-mask setting was not applied'
                    samv_mask_bias_checks.append(dict(training=module.training, enabled=present))
                handles.append(model.instance_latent_decoder.reference_candidates.attention_scorer.scene_read
                               .register_forward_pre_hook(capture_mask_bias, with_kwargs=True))
        if cfg.model.config.get('reference_memory_mode') == 'full_scene_click':
            def capture_click_cue(module, inputs):
                assert inputs[2] is None
                cue = inputs[3]
                if shared_instance_memory:
                    assert cue.data_ptr() == shared_memory_audit['condition_ptr']
                if cue.requires_grad:
                    def click_gradient(grad):
                        assert torch.isfinite(grad).all()
                        observed['interpolated_click_feature'] = max(
                            observed.get('interpolated_click_feature', 0), float(grad.float().norm()))
                    cue.register_hook(click_gradient)
            handles.append(model.instance_latent_decoder.reference_candidates.attention_scorer
                           .register_forward_pre_hook(capture_click_cue))
        if encoder is not None and getattr(encoder, 'pool', None) is not None:
            handles.append(encoder.pool.register_forward_pre_hook(
                lambda module, inputs: reference_pool_input_tokens.add(int(inputs[0].shape[1]))))
        if frozen_encoder:
            assert not encoder.training
            encoder_digest_before = parameter_sha256(encoder)
        for name, parameter in trainer.model.named_parameters():
            if (any(name.endswith(key) for key in encoder_probes)
                    or 'reference_candidates.patch_proj.' in name
                    or (cfg.model.config.get('camera_supervision', False) and 'cam_dec.fc_' in name)):
                before[name] = parameter.detach().cpu().clone()
            probes = ('layout_head', 'reference_candidates', 'proj_patchify', 'reference_encoder', 'cls_point_crop_scale_embed', 'pose_search')
            if cfg.model.config.get('camera_supervision', False):
                probes += ('cam_dec.',)
            if samv:
                probes += ('samv_instance', 'backbone.pretrained.blocks.23')
            if parameter.requires_grad and any(key in name for key in probes):
                def hook(grad, name=name):
                    if not torch.isfinite(grad).all():
                        raise RuntimeError(f'Nonfinite gradient: {name}')
                    observed[name] = max(observed.get(name, 0), float(grad.float().norm()))
                handles.append(parameter.register_hook(hook))
    try:
        trainer.run()
        if args.smoke:
            if len(trainer._library_sources()) > 2:
                for phase in (True, False):
                    assert {r['bank'] for r in library_loss_checks if r['training'] == phase} == set(
                        range(len(trainer._library_sources()))), library_loss_checks
            if trainer.layout_training_stage is not None:
                assert {record['layout_enabled'] for record in stage_observations} == {False, True}
            groups = ['layout_head', 'reference_candidates.patch_proj']
            if model.instance_latent_decoder.layout_projection_enabled:
                groups.append('proj_patchify')
            else:
                assert any(r['training'] for r in layout_projection_checks)
                assert any(not r['training'] for r in layout_projection_checks)
                excluded = [p for name, p in model.instance_latent_decoder.named_parameters()
                            if name.startswith(('proj_', 'pose_search.asset_projection.'))]
                assert excluded and all(not p.requires_grad and p.grad is None for p in excluded)
                assert all(p not in optim.optimizer.state for optim in trainer.optims for p in excluded)
            if cfg.model.config.get('camera_supervision', False):
                groups += ['cam_dec.fc_t', 'cam_dec.fc_qvec', 'cam_dec.fc_fov']
                assert any(r['training'] for r in camera_loss_checks)
                assert any(not r['training'] for r in camera_loss_checks)
            if pose_search is not None:
                groups += [f'pose_search.{name}' for name in ('refiner', 'delta_head', 'ranker', 'score_head')]
                assert any(r['training'] for r in pose_search_checks)
                assert any(not r['training'] for r in pose_search_checks)
            if samv:
                groups += ['samv_instance.dense_fusion',
                           'samv_instance.prompt_fusion', 'samv_instance.mask_decoder.transformer',
                           'samv_instance.recognition_tokens', 'samv_instance.memory_proj']
                if 'backbone' not in frozen_feature_modules:
                    groups.append('backbone.pretrained.blocks.23')
                scorer = model.instance_latent_decoder.reference_candidates.attention_scorer
                if cfg.model.config.get('reference_matcher_architecture', 'legacy') == 'decoder49':
                    groups += [f'attention_scorer.layers.{i}' for i in range(len(scorer.layers))]
                elif hasattr(scorer, 'extra_reads'):
                    groups += ['attention_scorer.extra_reads', 'attention_scorer.extra_fusions']
                else:
                    groups += [f'attention_scorer.fusion.resblocks.{i}'
                               for i in range(len(scorer.fusion.resblocks))]
                refinement = model.instance_latent_decoder.samv_instance.refinement
                if refinement is not None:
                    groups += [f'samv_instance.refinement.layers.{i}' for i in range(refinement.depth)]
                    groups += ['samv_instance.mask_memory_residual', 'samv_instance.mask_token_residual']
                assert not model.sam_image_encoder.training
                assert all(not p.requires_grad and p.grad is None
                           for p in model.sam_image_encoder.parameters())
            if cfg.model.config.get('layout_conditioning_mode', 'xy_cls') == 'click_match':
                task_head = model.instance_latent_decoder
                assert not hasattr(task_head, 'cls_query_tokens')
                assert not hasattr(task_head, 'cls_sam_position_pe')
                assert len(task_head.reference_candidates.classification_to_memory) == 0
                if model.point_crop_scales:
                    groups.append('cls_point_crop_scale_embed')
            else:
                groups.append('classification_to_memory')
            if cfg.model.config.get('reference_matching_mode', 'alternating') == 'pairwise_rgb':
                groups += ['reference_candidates.' + (
                    'direction_proj' if cfg.model.config.get('reference_view_encoding') == 'direction' else 'view_embed')]
                if cfg.model.config.get('reference_scoring_mode', 'relation') == 'attention':
                    names = (('layers', 'match_token', 'reference_type', 'score_head')
                             if cfg.model.config.get('reference_matcher_architecture', 'legacy') == 'decoder49'
                             else ('scene_read', 'fusion', 'match_token', 'reference_type', 'evidence_type', 'score_head'))
                    groups += [f'reference_candidates.attention_scorer.{name}' for name in names]
                else:
                    groups += ['reference_candidates.pair_layers', 'reference_candidates.token_weight',
                               'reference_candidates.token_score']
            else:
                groups += ['reference_candidates.pool_attn', 'reference_candidates.alternating_decoder']
            for group in groups:
                assert any(v > 0 for k, v in observed.items() if group in k), group
            if cfg.model.config.get('reference_memory_mode') == 'full_scene_click':
                assert observed.get('interpolated_click_feature', 0) > 0
            if encoder is not None and not frozen_encoder:
                for group in trainable_encoder_probes:
                    assert any(v > 0 for k, v in observed.items() if k.endswith(group)), group
            path = Path(args.config).parent / 'smoke_report.json'
            updates = {name: float((parameter.detach().cpu() - before[name]).abs().max())
                       for name, parameter in trainer.model.named_parameters() if name in before}
            reference_updates = {name: value for name, value in updates.items() if 'reference_encoder' in name}
            projector_updates = {name: value for name, value in updates.items() if 'reference_candidates.patch_proj.' in name}
            camera_updates = {name: value for name, value in updates.items() if 'cam_dec.' in name}
            if cfg.model.config.get('camera_supervision', False):
                for group in ('fc_t', 'fc_qvec', 'fc_fov'):
                    assert any(value > 0 for name, value in camera_updates.items() if group in name), group
            assert projector_updates and all(value > 0 for value in projector_updates.values()), projector_updates
            encoder_digest_after = None
            if frozen_encoder:
                assert not encoder.training
                assert all(not p.requires_grad and p.grad is None for p in encoder.parameters())
                assert reference_updates and all(value == 0 for value in reference_updates.values())
                encoder_digest_after = parameter_sha256(encoder)
                assert encoder_digest_before == encoder_digest_after, 'Frozen DINO weights changed'
            else:
                assert all(value > 0 if any(name.endswith(probe) for probe in trainable_encoder_probes)
                           else value == 0 for name, value in reference_updates.items()), reference_updates
            for name, module in frozen_feature_modules.items():
                assert not module.training, name
                assert all(not p.requires_grad and p.grad is None for p in module.parameters()), name
                assert all(p not in optim.optimizer.state for optim in trainer.optims
                           for p in module.parameters()), name
                check = frozen_feature_checks[name]
                check.update(sha256_after=parameter_sha256(module), no_gradients=True, no_optimizer_state=True)
                assert check['sha256_before'] == check['sha256_after'], name
            if cfg.model.config.get('reference_memory_mode') == 'crop_only_xy':
                expected = len(model.point_crop_scales) * (model.point_crop_size // int(cfg.patch_size)) ** 2
                assert reference_memory_token_counts == {expected}, reference_memory_token_counts
            if model.point_crop_scales and cfg.model.config.get('layout_conditioning_mode') == 'click_match':
                expected = int(cfg.model.config.cls_sam_num_views) * ((int(cfg.img_size) // int(cfg.patch_size)) ** 2 + 1)
                expected += len(model.point_crop_scales) * (model.point_crop_size // int(cfg.patch_size)) ** 2
                assert reference_memory_token_counts == layout_memory_token_counts == {expected}
                assert any(shape[1:] == (1, 3, 112, 112) for shape in backbone_input_shapes)
            if not model.point_crop_scales:
                read_views = 1 if cfg.model.config.get('reference_memory_mode') == 'anchor_view_xy' else int(cfg.model.config.cls_sam_num_views)
                expected = read_views * ((int(cfg.img_size) // int(cfg.patch_size)) ** 2 + (0 if samv else 1))
                assert reference_memory_token_counts == {expected}, reference_memory_token_counts
                if samv:
                    assert layout_memory_token_counts == {expected if shared_instance_memory else expected + read_views}
                if shared_instance_memory:
                    assert any(r['training'] for r in shared_instance_memory_checks)
                    assert any(not r['training'] for r in shared_instance_memory_checks)
                assert backbone_input_shapes and all(shape[1] == 4 for shape in backbone_input_shapes)
                assert model.instance_latent_decoder.cls_point_crop_scale_embed is None
            attention_images = sorted((Path(cfg.logging.log_dir) / 'reference_attention').glob('*.png'))
            if cfg.logging.get('log_reference_attention', False):
                assert attention_images, 'Validation must render the requested reference attention image'
            path.write_text(json.dumps(dict(status='passed', steps=trainer.steps, gradients=observed,
                                            samv_enabled=samv,
                                            samv_mask_bias_checks=samv_mask_bias_checks,
                                            shared_instance_memory_checks=shared_instance_memory_checks,
                                            pose_search_checks=pose_search_checks,
                                            layout_projection_checks=layout_projection_checks,
                                            pose_loss_checks=pose_loss_checks,
                                            camera_loss_checks=camera_loss_checks,
                                            library_loss_checks=library_loss_checks,
                                            camera_parameter_updates=camera_updates,
                                            instance_batch_checks=instance_batch_checks,
                                            train_peak_cuda_gib=train_peak_cuda_gib[0],
                                            staged_training_checks=stage_observations,
                                            layout_conditioning_checks=conditioning_observations,
                                            reference_attention_images=[str(p) for p in attention_images],
                                            reference_parameter_updates=reference_updates,
                                             reference_projector_parameter_updates=projector_updates,
                                            reference_encoder_frozen=frozen_encoder,
                                            frozen_feature_checks=frozen_feature_checks,
                                            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                                            frozen_parameters=sum(p.numel() for p in model.parameters() if not p.requires_grad),
                                            reference_encoder_sha256_before=encoder_digest_before,
                                            reference_encoder_sha256_after=encoder_digest_after,
                                            reference_memory_token_counts=sorted(reference_memory_token_counts),
                                            layout_memory_token_counts=sorted(layout_memory_token_counts),
                                            reference_pool_input_tokens=sorted(reference_pool_input_tokens),
                                            point_crops_enabled=bool(model.point_crop_scales),
                                            backbone_input_shapes=sorted(backbone_input_shapes),
                                            peak_cuda_gib=torch.cuda.max_memory_allocated() / 2**30), indent=2))
            print('MIXED SMOKE PASSED', flush=True)
    finally:
        trainer.visits.close()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
