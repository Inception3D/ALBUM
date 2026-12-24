from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('src', 'training')]
from data.reference_candidates import candidate_collate
from review_runtime import build_model, forward_batch, load_config, move_batch


class AttentionCapture:
    def __init__(self, module, tokens_per_candidate=48):
        self.tokens = tokens_per_candidate
        self.chunks = []
        self.handle = module.register_forward_pre_hook(self.capture, with_kwargs=True)

    def capture(self, module, inputs, kwargs):
        query, key = inputs[:2]
        q = module._split_heads(module.q_proj(query)).detach().cpu().float()
        k = module._split_heads(module.k_proj(key)).detach().cpu().float()
        assert q.shape[-2] % self.tokens == 0
        bias = kwargs.get('attn_bias')
        self.chunks.append((q, k, None if bias is None else bias.detach().cpu().float()))

    def candidate(self, instance, candidate):
        offset = 0
        for q, k, bias in self.chunks:
            count = q.shape[-2] // self.tokens
            if offset <= candidate < offset + count:
                start = (candidate - offset) * self.tokens
                query = q[instance:instance+1, :, start:start+self.tokens]
                scores = query @ k[instance:instance+1].transpose(-1, -2) / query.shape[-1] ** .5
                if bias is not None:
                    expanded = torch.broadcast_to(bias, (q.shape[0], q.shape[1], q.shape[-2], k.shape[-2]))
                    scores += expanded[instance:instance+1, :, start:start+self.tokens]
                return scores.softmax(-1)[0]
            offset += count
        raise IndexError(candidate)

    def close(self):
        self.handle.remove()
        self.chunks.clear()


def choose_cases(panel, per_group=2):
    groups, cases = defaultdict(int), []
    for path in sorted(Path(panel).glob('sample_*.pt')):
        sample = torch.load(path, map_location='cpu', weights_only=False)
        bank = int(sample['bank_ids'])
        for cohort in (False, True):
            key = (bank, cohort)
            if groups[key] >= per_group:
                continue
            eligible = [i for i,u in enumerate(sample['target_unseen_asset'].tolist())
                        if bool(u) == cohort and int((sample['instance_masks'][i].flatten(1).sum(1) > 0).sum()) >= 2]
            if eligible:
                cases.append(dict(sample=int(path.stem.split('_')[-1]), instance=eligible[0],
                                  bank=bank, unseen=cohort, path=str(path)))
                groups[key] += 1
        if all(groups[(b,u)] >= per_group for b in (0,1) for u in (False,True)):
            break
    if not all(groups[(b,u)] == per_group for b in (0,1) for u in (False,True)):
        raise ValueError(f'Not enough cross-view-visible examples: {dict(groups)}')
    return cases


def diagnostic_crops(sample, model, instance, *, masks=False):
    from types import SimpleNamespace
    from album.model.album import ALBUM
    spec = SimpleNamespace(point_crop_scales=tuple(model.point_crop_scales),
                           point_crop_size=getattr(model, 'point_crop_size', 112))
    images = sample['instance_masks'][instance, :, None].float() if masks else sample['images'].float()
    height, width = images.shape[-2:]
    xy = (sample['prompt_points'][None, instance:instance+1] + .5) / torch.tensor([width, height])
    kwargs = {}
    if not masks and sample.get('crop_source_image') is not None:
        source = sample['crop_source_image']
        sh, sw = source.shape[-2:]
        kwargs = dict(source_view=source[None], source_points_01=(
            sample['crop_source_points'][None, instance:instance+1] + .5) / torch.tensor([sw, sh]),
            source_scale=sample['crop_source_scale'][None] if sample.get('crop_source_scale') is not None else None)
    crops, windows = ALBUM._point_object_crops(spec, images[None], xy, **kwargs)
    return crops[:, 0], windows[0, 0].tolist()


def crop_rgb_images(sample, model, instance):
    crops, _ = diagnostic_crops(sample, model, instance)
    mean = crops.new_tensor([.485, .456, .406])[None, :, None, None]
    std = crops.new_tensor([.229, .224, .225])[None, :, None, None]
    return (crops * std + mean).clamp(0, 1).permute(0, 2, 3, 1).numpy()


def scene_maps(attention, mode, sample, model, instance):
    per_reference_view = attention.reshape(attention.shape[0], 3, 16, -1).mean((0,2))
    masks = sample['instance_masks'][instance].float()
    if mode in ('full_scene_xy', 'full_scene_click', 'anchor_view_xy'):
        views = 1 if mode == 'anchor_view_xy' else 4
        crop_count = len(getattr(model, 'point_crop_scales', ())) if mode == 'full_scene_click' else 0
        crop_side = getattr(model, 'point_crop_size', 112) // 14
        samv = getattr(getattr(model, 'instance_latent_decoder', None), 'samv_instance', None) is not None
        camera_count = 0 if samv else views
        expected = views * 256 + camera_count + crop_count * crop_side ** 2
        assert attention.shape[-1] == expected, (attention.shape, mode)
        maps = per_reference_view[:, :views*256].reshape(3, views, 16, 16)
        target = F.adaptive_avg_pool2d(masks[:views,None], 16)[:,0]
        cameras = per_reference_view[:, views*256:views*256+camera_count]
        windows = None
        if crop_count:
            crops = per_reference_view[:, views*257:].reshape(3, crop_count, crop_side, crop_side)
            crop_masks, windows = diagnostic_crops(sample, model, instance, masks=True)
            crop_targets = F.adaptive_avg_pool2d(crop_masks, crop_side)[:, 0]
            maps = [*maps.unbind(1), *crops.unbind(1)]
            target = [*target.unbind(0), *crop_targets.unbind(0)]
    elif mode == 'crop_only_xy':
        assert attention.shape[-1] == 192
        maps = per_reference_view.reshape(3, 3, 8, 8)
        crops, windows = diagnostic_crops(sample, model, instance, masks=True)
        target = F.adaptive_avg_pool2d(crops, 8)[:,0]
        cameras = per_reference_view[:, :0]
    else:
        raise ValueError(f'Unsupported diagnostic memory mode {mode}')
    mean_map = [column.mean(0) for column in maps] if isinstance(maps, list) else maps.mean(0)
    metrics = []
    for j, (values, mask) in enumerate(zip(mean_map, target)):
        mass = float(values.sum())
        inside = float((values * mask).sum())
        area = float(mask.mean())
        metrics.append(dict(index=j, attention_mass=mass, gt_instance_attention_mass=inside,
                            visible_target_fraction=area,
                            target_mass_given_view=inside / max(mass, 1e-12),
                            enrichment_over_uniform=(inside / max(mass, 1e-12)) / area if area else None,
                            peak_patch_target_coverage=float(mask.flatten()[values.argmax()])))
    return ([column.numpy() for column in maps] if isinstance(maps, list) else maps.numpy(),
            [column.numpy() for column in target] if isinstance(target, list) else target.numpy(),
            cameras.numpy(), windows, metrics)


def render(path, sample, case, maps, cameras, mode, title, metrics, crop_images=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    mean = torch.tensor([.485,.456,.406])[:,None,None]
    std = torch.tensor([.229,.224,.225])[:,None,None]
    rgb = (sample['images'].cpu() * std + mean).clamp(0,1).permute(0,2,3,1).numpy()
    inst = case['instance']
    masks = sample['instance_masks'][inst].numpy()
    point = sample['prompt_points'][inst].tolist()
    combined = isinstance(maps, list)
    columns = len(maps) if combined else maps.shape[1]
    plot_columns = max(4, columns)
    values_at = lambda ref, view: maps[view][ref] if combined else maps[ref, view]
    fig, axes = plt.subplots(4, plot_columns, figsize=(4 * plot_columns,15), squeeze=False)
    for view in range(4):
        ax = axes[0,view]
        ax.imshow(rgb[view])
        if masks[view].any() and not masks[view].all():
            ax.contour(masks[view], levels=[.5], colors=['lime'], linewidths=.8)
        if view == 0:
            ax.scatter([point[0]], [point[1]], c='red', marker='+', s=130, linewidths=2)
        ax.set_title(f'Scene view {view}; GT instance outline')
        ax.axis('off')
    for column in range(4, plot_columns):
        ax = axes[0, column]
        if crop_images is not None:
            ax.imshow(crop_images[column - 4])
            side = crop_images[column - 4].shape[0]
            ax.scatter([(side-1)/2], [(side-1)/2], c='red', marker='+', s=100)
        ax.set_title(f'Clicked view crop; scale {[.5,.25,.125][column-4]}')
        ax.axis('off')
    vmax = max(max(float(column.max()) for column in maps) if combined else float(maps.max()), 1e-8)
    for ref in range(3):
        for view in range(plot_columns):
            ax = axes[1+ref,view]
            if view >= columns:
                ax.text(.05,.5, 'NOT READ by classifier', transform=ax.transAxes)
                ax.axis('off')
                continue
            values = values_at(ref, view)
            if mode == 'crop_only_xy' or (combined and view >= 4):
                crop_index = view - 4 if combined else view
                if crop_images is not None:
                    ax.imshow(crop_images[crop_index])
                ax.imshow(values, vmin=0, vmax=vmax, cmap='magma', interpolation='nearest',
                          extent=(-.5,111.5,111.5,-.5) if crop_images is not None else None,
                          alpha=.65 if crop_images is not None else 1)
                label = f'Anchor crop scale {[.5,.25,.125][crop_index]}'
            else:
                ax.imshow(rgb[view])
                height, width = rgb[view].shape[:2]
                ax.imshow(values, extent=(-.5,width-.5,height-.5,-.5),
                          vmin=0, vmax=vmax, cmap='magma', alpha=.65, interpolation='nearest')
                if masks[view].any() and not masks[view].all():
                    ax.contour(masks[view], levels=[.5], colors=['lime'], linewidths=.8)
                if view == 0:
                    ax.scatter([point[0]], [point[1]], c='cyan', marker='+', s=80)
                label = f'Scene view {view}'
            camera_label = f'; camera={cameras[ref,view]:.3f}' if view < cameras.shape[1] else ''
            ax.set_title(f'Reference view {ref} -> {label}\n'
                         f'patch mass={values.sum():.3f}{camera_label}; '
                         f'enrich(all refs)={metrics[view]["enrichment_over_uniform"] or 0:.2f}x', fontsize=9)
            ax.axis('off')
    cue = 'DA3 click feature' if mode == 'full_scene_click' else 'XY'
    fig.suptitle(title + f'\nReference + {cue} QK attention; mean over heads and 16 queries per reference view.\n'
                 'Joint softmax over all memory keys (including cameras); shared color scale: purple=low, yellow=high.\n'
                 'Masks are diagnostic labels only. Instance overlap is NOT exact 3D point correspondence.', fontsize=10)
    fig.tight_layout(rect=(0,0,1,.93))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--per-group', type=int, default=2)
    ap.add_argument('--limit-scenes', type=int)
    ap.add_argument('--extended', action='store_true', help='Also capture fusion, layout CLS, DA3 and click-change maps')
    ap.add_argument('--interventions', action='store_true', help='Inference-only key masks with unchanged encoded features')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    cfg = load_config(args.config)
    cases = choose_cases(cfg.data.val.panel, args.per_group)
    (out / 'cases.json').write_text(json.dumps(cases, indent=2))
    cfg.model.config.reference_encoder_chunk_size = 16 if args.device == 'cpu' else 128
    cfg.model.config.reference_pair_chunk_size = 25 if args.device == 'cpu' else 200
    model = build_model(cfg, args.checkpoint, torch.device(args.device))
    checkpoint_meta = torch.load(args.checkpoint, map_location='cpu', weights_only=False, mmap=True)
    checkpoint_step = checkpoint_meta.get('steps', {}).get('train')
    del checkpoint_meta
    mode = cfg.model.config.reference_memory_mode
    report = dict(config=args.config, checkpoint=args.checkpoint, checkpoint_step=checkpoint_step,
                  device=args.device, dtype='bfloat16', candidate_count=200, memory_mode=mode,
                  attention='Actual shared candidate read: reference+XY queries, scene/crop keys.',
                  limitation='Mask overlap proves neither exact physical-point correspondence nor causal reliance; '
                             'anchor features may already contain cross-view DA3 context. CPU BF16 may differ numerically from GPU validation.',
                  selection='First eligible multi-view-visible clicks, two per dataset/cohort by default; '
                            'selection does NOT depend on either checkpoint prediction.',
                  cases=[], samples=[])
    if args.extended:
        from reference_attention_diagnostics import (
            FusionCapture, LayoutClickCapture, BackboneCapture, ReadoutInterventions,
            render_heads, render_fusion, render_query_detail, render_backbone,
            render_layout_clicks, render_xy_comparison, render_context, crop_rgb, prediction_stats,
        )
    elif args.interventions:
        raise ValueError('--interventions requires --extended')
    grouped = defaultdict(list)
    for case in cases:
        grouped[case['sample']].append(case)
    for number, group in enumerate(grouped.values()):
        if args.limit_scenes is not None and number >= args.limit_scenes:
            break
        started = time.monotonic()
        sample = torch.load(group[0]['path'], map_location='cpu', weights_only=False)
        batch = candidate_collate([sample])
        bank = model.instance_latent_decoder.reference_bank
        images, indices = bank.lookup_packed_cpu(batch['candidate_ids'], bank_ids=batch['bank_ids'], training=False)
        batch.update(reference_images=images, reference_image_indices=indices)
        batch = move_batch(batch, torch.device(args.device))
        capture = AttentionCapture(model.instance_latent_decoder.reference_candidates.attention_scorer.scene_read)
        extra = []
        if args.extended:
            matcher = model.instance_latent_decoder.reference_candidates
            fusion = FusionCapture(matcher.attention_scorer)
            layout = LayoutClickCapture(matcher)
            backbone = BackboneCapture(model)
            masks = ReadoutInterventions(matcher.attention_scorer)
            extra = [fusion, layout, backbone, masks]
        try:
            with torch.inference_mode(), torch.autocast(device_type=torch.device(args.device).type, dtype=torch.bfloat16):
                prediction = forward_batch(model, batch, teacher_force_shape=False)
            capture.handle.remove()
            for diagnostic in extra:
                diagnostic.close()
            interventions = {}
            if args.extended and args.interventions:
                with torch.inference_mode(), torch.autocast(device_type=torch.device(args.device).type, dtype=torch.bfloat16):
                    interventions = masks.run(mode)
            logits = prediction['cls_logits'][0].float().cpu()
            for case in group:
                inst = case['instance']
                gt = int(sample['target_candidate_index'][inst])
                pred = int(logits[inst].argmax())
                wrong_scores = logits[inst].clone()
                wrong_scores[gt] = -torch.inf
                wrong = int(wrong_scores.argmax())
                choices = [('gt',gt), ('highest_wrong',wrong)]
                case_stem = f'bank{case["bank"]}_{"unseen" if case["unseen"] else "seen"}_scene{case["sample"]:04d}_click{inst}'
                actual_crop_images = crop_rgb_images(sample, model, inst) if model.point_crop_scales else None
                if args.extended:
                    files = {key:case_stem+'_'+key+'.png' for key in ('context','backbone','layout_cls','change_click')}
                    reference_rgbs = {c:images[indices[0,c]].float().permute(0,2,3,1).numpy() for _,c in choices}
                    render_context(out/files['context'], sample, inst, choices, reference_rgbs, logits[inst], interventions)
                    bb_metrics, bb_data = render_backbone(out/files['backbone'], backbone.records, sample, inst)
                    cls_metrics, cls_arrays = render_layout_clicks(out/files['layout_cls'], layout, sample, inst, model)
                    xy_metrics, xy_arrays = render_xy_comparison(out/files['change_click'], capture, sample, inst, gt, logits, mode, model)
                    np.savez_compressed(out/(case_stem+'_diagnostic.npz'), layout_cls_attention=cls_arrays,
                        different_click_attention=xy_arrays,
                        **{f'backbone_layer_{r["layer_idx"]}':v[0] for r,v in zip(backbone.records,bb_data)},
                        **{f'intervention_{k}_logits':v.numpy() for k,v in interventions.items()})
                    sample_record = dict(**case, files=files, original=prediction_stats(logits[inst],gt),
                        interventions={k:prediction_stats(v[inst],gt) for k,v in interventions.items()},
                        backbone=bb_metrics, layout_cls=cls_metrics, different_click=xy_metrics)
                    report['samples'].append(sample_record)
                for label, candidate in choices:
                    attn = capture.candidate(inst, candidate)
                    maps, target, cameras, windows, metrics = scene_maps(attn, mode, sample, model, inst)
                    stem = case_stem+'_'+label
                    record = dict(**case, candidate_index=candidate,
                                  role=label,
                                  candidate_asset=int(sample['candidate_ids'][candidate]),
                                  gt_index=gt, pred_index=pred, correct=gt == pred,
                                  png=stem+'.png', arrays=stem+'.npz', view_metrics=metrics,
                                  camera_mass=cameras.mean(0).tolist(), windows=windows)
                    extra_arrays = {}
                    if args.extended:
                        f_attn = fusion.candidate(inst,candidate,len(logits))
                        record['detail_files'] = {k:stem+'_'+k+'.png' for k in ('heads','fusion','queries')}
                        render_heads(out/record['detail_files']['heads'],sample,inst,attn,mode,model)
                        record['fusion'] = render_fusion(out/record['detail_files']['fusion'],f_attn,reference_rgbs[candidate])
                        record['query_metrics'] = render_query_detail(out/record['detail_files']['queries'],attn,f_attn,mode)
                        extra_arrays['fusion_attention'] = f_attn.numpy()
                    map_arrays = (dict(**{f'maps_{j}': col for j, col in enumerate(maps)},
                                       **{f'target_patch_coverage_{j}': col for j, col in enumerate(target)})
                                  if isinstance(maps, list) else dict(maps=maps, target_patch_coverage=target))
                    np.savez_compressed(out / (stem+'.npz'), attention=attn.numpy(), **map_arrays,
                                        camera_attention=cameras,
                                        logits=logits[inst].numpy(), **extra_arrays)
                    render(out / (stem+'.png'), sample, case, maps, cameras, mode,
                           f'{mode}; step {checkpoint_step}; scene {case["sample"]} click {inst}; {label} candidate {record["candidate_asset"]}; '
                           f'GT index={gt}, predicted index={pred}, correct={gt == pred}', metrics, actual_crop_images)
                    report['cases'].append(record)
            (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        finally:
            capture.close()
            for diagnostic in extra:
                diagnostic.close()
        print(json.dumps(dict(sample=group[0]['sample'], seconds=time.monotonic()-started,
                              saved=len(report['cases']))), flush=True)
    (out / 'README.md').write_text('# Reference/XY attention diagnosis\n\n' + report['limitation'] + '\n\n'
        'Green outlines: the same GT instance across scene views; red/cyan cross: the input click. '
        'All heatmaps in a figure share one color scale. Three heatmap rows correspond to the three asset reference views. '
        'Crop-only maps are in crop coordinates, never other scene views. Full per-head/per-reference-patch probabilities '
        'are retained in NPZ. See report.json for cross-view mass and target-mask enrichment.\n')
    print('ATTENTION DIAGNOSTICS PASSED', flush=True)


if __name__ == '__main__':
    main()
