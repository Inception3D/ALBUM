from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


class FusionCapture:
    def __init__(self, scorer):
        self.layers = [[] for _ in scorer.fusion.resblocks]
        self.handles = []
        for layer, block in enumerate(scorer.fusion.resblocks):
            def hook(module, args, kwargs, layer=layer):
                packed = args[0]
                b, n, three_d = packed.shape
                q, k, _ = packed.reshape(b, n, module.heads, -1).split(
                    three_d // module.heads // 3, dim=-1)
                q = module.q_norm(q).transpose(1, 2).detach().cpu()
                k = module.k_norm(k).transpose(1, 2).detach().cpu()
                if kwargs.get('attention_bias') is not None:
                    raise ValueError('Unexpected fusion bias; do not silently ignore it')
                self.layers[layer].append((q, k))
            self.handles.append(block.attn.attention.register_forward_pre_hook(hook, with_kwargs=True))

    def candidate(self, instance, candidate, instances):
        result = []
        for chunks in self.layers:
            offset = 0
            for q, k in chunks:
                count = len(q) // instances
                if offset <= candidate < offset + count:
                    row = instance * count + candidate - offset
                    a = (q[row].float() @ k[row].float().transpose(-1, -2) / math.sqrt(q.shape[-1])).softmax(-1)
                    result.append(a)
                    break
                offset += count
            else:
                raise IndexError(candidate)
        return torch.stack(result)

    def close(self):
        for handle in self.handles:
            handle.remove()


class LayoutClickCapture:
    def __init__(self, matcher):
        self.layers = {}
        self.handles = []
        for layer, block in enumerate(matcher.classification_to_memory):
            def hook(module, args, kwargs, layer=layer):
                q = module._split_heads(module.q_proj(args[0])).detach().float().cpu()
                k = module._split_heads(module.k_proj(args[1])).detach().float().cpu()
                with torch.autocast(device_type='cpu', enabled=False):
                    scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
                    if kwargs.get('attn_bias') is not None:
                        scores += kwargs['attn_bias'].detach().float().cpu()
                    self.layers[layer] = scores.softmax(-1)
            self.handles.append(block.reference_to_memory.register_forward_pre_hook(hook, with_kwargs=True))

    def close(self):
        for handle in self.handles:
            handle.remove()


class BackboneCapture:
    def __init__(self, model):
        self.records = []
        self.last_classification_layer = int(model.backbone.out_layers[0])
        def pre(module, args, kwargs):
            kwargs = dict(kwargs)
            kwargs['record_global_attn'] = args[0].shape[1] == 4
            return args, kwargs
        def post(module, args, output):
            if args[0].shape[1] == 4:
                self.records = [{k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in record.items()}
                                for record in module.get_global_attn_records(consume=True)
                                if record['layer_idx'] <= self.last_classification_layer]
        self.handles = [model.backbone.register_forward_pre_hook(pre, with_kwargs=True),
                        model.backbone.register_forward_hook(post)]

    def close(self):
        for handle in self.handles:
            handle.remove()


def backbone_click_maps(record, point):
    order = record['view_order'][0].tolist()
    tokens, offset = record['tokens_per_view'], record['patch_offset']
    h, w = record['patch_hw']
    x = min(w-1, max(0, int((float(point[0]) + .5) * w / 224)))
    y = min(h-1, max(0, int((float(point[1]) + .5) * h / 224)))
    query = order.index(0) * tokens + offset + y*w+x
    row = record['attn'][0, query].float().reshape(len(order), tokens)
    row = row[torch.tensor([order.index(i) for i in range(len(order))])]
    return row[:, offset:].reshape(len(order), h, w).numpy(), row[:, :offset].numpy()


class ReadoutInterventions:
    def __init__(self, scorer):
        self.scorer, self.calls = scorer, []
        def pre(module, args, kwargs):
            if kwargs or len(args) not in (4, 5):
                raise ValueError('Unexpected scorer call')
            if len(args) == 5 and args[4] is not None:
                raise ValueError('Intervention must preserve existing masks explicitly')
            self.calls.append(tuple(a.detach() for a in args[:4]))
        self.handle = scorer.register_forward_pre_hook(pre, with_kwargs=True)

    def close(self):
        self.handle.remove()

    def run(self, mode):
        if mode == 'full_scene_xy':
            variants = dict(anchor_view_only=list(range(256))+[1024],
                            other_views_only=list(range(256,1024))+[1025,1026,1027],
                            no_camera_tokens=list(range(1024)))
        elif mode == 'crop_only_xy':
            variants = dict(largest_crop_only=list(range(64)),
                            middle_crop_only=list(range(64,128)),
                            smallest_crop_only=list(range(128,192)))
        else:
            return {}
        result = {}
        for label, indices in variants.items():
            chunks = []
            for references, memory, pe, condition in self.calls:
                bias = memory.new_full((1,1,1,memory.shape[1]), -torch.inf)
                bias[..., indices] = 0
                chunks.append(self.scorer(references, memory, pe, condition, bias).detach().float().cpu())
            result[label] = torch.cat(chunks, dim=-1)
        return result


def plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 10})
    return plt


def rgb_images(sample):
    mean = torch.tensor([.485,.456,.406])[:,None,None]
    std = torch.tensor([.229,.224,.225])[:,None,None]
    return (sample['images'].cpu()*std+mean).clamp(0,1).permute(0,2,3,1).numpy()


def overlay(ax, rgb, values=None, vmax=None, mask=None, point=None):
    ax.imshow(rgb)
    if values is not None:
        ax.imshow(values, extent=(-.5, rgb.shape[1]-.5, rgb.shape[0]-.5, -.5),
                  vmin=0, vmax=vmax, cmap='magma', alpha=.65, interpolation='nearest')
    if mask is not None and mask.any() and not mask.all():
        ax.contour(mask, levels=[.5], colors=['lime'], linewidths=.65)
    if point is not None:
        ax.scatter([point[0]], [point[1]], c='cyan', marker='+', s=95, linewidths=1.8)
    ax.axis('off')


def crop_rgb(sample, instance, model):
    from album.model.album import ALBUM
    from types import SimpleNamespace
    spec = SimpleNamespace(point_crop_scales=model.point_crop_scales, point_crop_size=112)
    kwargs = {}
    if 'crop_source_image' in sample:
        h,w=sample['crop_source_image'].shape[-2:]
        kwargs = dict(source_view=sample['crop_source_image'][None],
                      source_points_01=(sample['crop_source_points'][None,instance:instance+1]+.5)/torch.tensor([w,h]),
                      source_scale=sample['crop_source_scale'][None])
    crops,_=ALBUM._point_object_crops(spec, sample['images'][None],
        (sample['prompt_points'][None,instance:instance+1]+.5)/224, **kwargs)
    return rgb_images(dict(images=crops[:,0]))


def render_heads(path, sample, instance, attention, mode, model):
    plt=plotting(); a=attention.mean(1).numpy()
    views=4 if mode=='full_scene_xy' else 3
    side=16 if mode=='full_scene_xy' else 8
    maps=a[:,:views*side*side].reshape(len(a),views,side,side)
    rgb=rgb_images(sample) if mode=='full_scene_xy' else crop_rgb(sample,instance,model)
    fig,axes=plt.subplots(len(a),views,figsize=(views*3,len(a)*2.5),squeeze=False)
    for head in range(len(a)):
        for v in range(views):
            mask=sample['instance_masks'][instance,v].numpy() if mode=='full_scene_xy' else None
            point=sample['prompt_points'][instance] if mode=='full_scene_xy' and v==0 else None
            overlay(axes[head,v],rgb[v],maps[head,v],maps.max(),mask,point)
            axes[head,v].set_title(f'Head {head} / {"view" if views==4 else "anchor crop"} {v}; mass={maps[head,v].sum():.3f}')
    fig.suptitle('Classifier reference+XY read: EACH head, averaged over 48 reference queries\nCommon color scale across every head and view; no per-map normalization.')
    fig.tight_layout(rect=(0,0,1,.96));fig.savefig(path,dpi=110);plt.close(fig)


def render_fusion(path, attention, reference_rgb):
    plt=plotting(); avg=attention.mean(1).numpy(); rows=len(avg)
    fig,axes=plt.subplots(rows,5,figsize=(19,4.6*rows),squeeze=False)
    for layer,a in enumerate(avg):
        ax=axes[layer,0];im=ax.imshow(a,cmap='magma',vmin=0,vmax=avg.max())
        for edge in (.5,48.5):ax.axhline(edge,c='cyan',lw=.6);ax.axvline(edge,c='cyan',lw=.6)
        ax.set_title(f'Fusion L{layer+1}: all 97 x 97');ax.set_xlabel('key: match | reference | evidence',fontsize=8);ax.set_ylabel('query')
        fig.colorbar(im,ax=ax,fraction=.045)
        masses=[a[0,0],a[0,1:49].sum(),a[0,49:].sum()]
        axes[layer,1].bar(['match','ref48','evidence48'],masses,color=['grey','#38bdf8','#f59e0b'])
        axes[layer,1].set_ylim(0,1);axes[layer,1].set_title('match row: attention mass (not attribution)')
        for v in range(3):
            ax=axes[layer,v+2]
            ref=a[0,1:49].reshape(3,4,4)[v];ev=a[0,49:].reshape(3,4,4)[v]
            overlay(ax,reference_rgb[v],ref,max(float(a[0,1:].max()),1e-8))
            ax.set_title(f'Asset orbit {[20,140,260][v]}: match -> reference\nref={ref.sum():.3f}, paired evidence={ev.sum():.3f}')
    fig.suptitle('Candidate-internal fusion only; candidates NEVER attend each other\nDirect attention does not include residual/MLP paths and is NOT a causal contribution score.')
    fig.tight_layout(rect=(0,0,1,.92),h_pad=3.5);fig.savefig(path,dpi=120,bbox_inches='tight');plt.close(fig)
    return [{'layer':i+1,'match_self_mass':float(a[0,0]),'reference_mass':float(a[0,1:49].sum()),
             'evidence_mass':float(a[0,49:].sum())} for i,a in enumerate(avg)]


def render_query_detail(path, attention, fusion, mode):
    plt=plotting(); a=attention.mean(0).numpy(); side=16 if mode=='full_scene_xy' else 8
    views=4 if mode=='full_scene_xy' else 3
    mass=a[:,:views*side*side].reshape(48,views,-1).sum(-1)
    entropy=-(a*np.log(np.maximum(a,1e-12))).sum(-1)/math.log(a.shape[-1])
    fig,axes=plt.subplots(1,4,figsize=(18,9),gridspec_kw={'width_ratios':[5,2,1,2]})
    axes[0].imshow(a,aspect='auto',cmap='magma',vmin=0,vmax=a.max());axes[0].set_title('Every reference query -> memory')
    for v in range(1,views):axes[0].axvline(v*side*side-.5,c='cyan',lw=.7)
    im=axes[1].imshow(mass,aspect='auto',vmin=0,vmax=1,cmap='viridis');axes[1].set_title('Mass per view / crop');fig.colorbar(im,ax=axes[1])
    axes[1].set_xticks(range(views),[str(i) for i in range(views)])
    axes[2].imshow(entropy[:,None],aspect='auto',vmin=0,vmax=1,cmap='viridis');axes[2].set_title('Entropy\n1=uniform')
    evidence=fusion.mean(1)[:,0,49:].T.numpy()
    axes[3].imshow(evidence,aspect='auto',cmap='magma',vmin=0,vmax=evidence.max());axes[3].set_title('match -> evidence\nper fusion layer')
    for ax in axes:
        for edge in (15.5,31.5):ax.axhline(edge,c='red',lw=.7)
        ax.set_ylabel('48 query rows: orbit 020 / 140 / 260, each 4x4')
    fig.suptitle('Token-level detail: look for query collapse, broad attention, or unused evidence tokens')
    fig.tight_layout(rect=(0,0,1,.95));fig.savefig(path,dpi=120);plt.close(fig)
    return {'normalized_entropy_mean':float(entropy.mean()),'normalized_entropy_min':float(entropy.min()),
            'normalized_entropy_max':float(entropy.max())}


def render_backbone(path, records, sample, instance):
    plt=plotting();rgb=rgb_images(sample);point=sample['prompt_points'][instance]
    fig,axes=plt.subplots(len(records)+1,4,figsize=(15,3.4*(len(records)+1)),squeeze=False)
    for v in range(4):
        overlay(axes[0,v],rgb[v],mask=sample['instance_masks'][instance,v].numpy(),point=point if v==0 else None)
        axes[0,v].set_title(f'Original scene view {v}')
    data=[backbone_click_maps(r,point) for r in records];vmax=max(float(m.max()) for m,_ in data)
    metrics=[]
    for row,(r,(maps,special)) in enumerate(zip(records,data),1):
        masks=F.adaptive_avg_pool2d(sample['instance_masks'][instance,None].float(),16)[0].numpy()
        metrics.append(dict(layer=r['layer_idx'],view_order=r['view_order'][0].tolist(),
                            view_patch_mass=maps.sum((1,2)).tolist(),special_mass=special.sum(1).tolist(),
                            target_instance_mass=(maps*masks).sum((1,2)).tolist()))
        for v in range(4):
            overlay(axes[row,v],rgb[v],maps[v],vmax,sample['instance_masks'][instance,v].numpy(),point if v==0 else None)
            axes[row,v].set_title(f'DA3 block {r["layer_idx"]} / view {v}\npatch mass={maps[v].sum():.3f}, special={special[v].sum():.3f}')
    fig.suptitle('DA3 global self-attention: query = the patch containing the input click\nNot a prompt-conditioned query. Original view order restored; same-instance outline is NOT exact point correspondence.')
    fig.tight_layout(rect=(0,0,1,.92));fig.savefig(path,dpi=120);plt.close(fig)
    return metrics, data


def render_layout_clicks(path, capture, sample, instance, model):
    plt=plotting();layers=sorted(capture.layers);a=torch.stack([capture.layers[i][instance] for i in layers])
    avg=a.mean((1,2)).numpy();with_crops=avg.shape[-1]>1028
    rgb=rgb_images(sample);crop=crop_rgb(sample,instance,model) if with_crops else []
    fig,axes=plt.subplots(len(layers),7 if with_crops else 4,figsize=(21 if with_crops else 14,3*len(layers)),squeeze=False)
    vmax=avg.max();masses=[]
    for row,layer in enumerate(layers):
        scene=avg[row,:1024].reshape(4,16,16);local=avg[row,1028:].reshape(-1,8,8)
        masses.append(dict(layer=layer,scene_mass=scene.sum((1,2)).tolist(),camera_mass=avg[row,1024:1028].tolist(),crop_mass=local.sum((1,2)).tolist()))
        for v in range(4):
            overlay(axes[row,v],rgb[v],scene[v],vmax,sample['instance_masks'][instance,v].numpy(),sample['prompt_points'][instance] if v==0 else None)
            axes[row,v].set_title(f'Layer {layer+1}, scene {v}; mass={scene[v].sum():.3f}')
        for v in range(len(local)):
            overlay(axes[row,4+v],crop[v],local[v],vmax);axes[row,4+v].set_title(f'Anchor crop {v}; mass={local[v].sum():.3f}')
    fig.suptitle('LAYOUT-supporting eight click CLS -> memory, averaged over queries/heads\nThese maps do NOT produce current classification logits. All layers; common color scale.')
    fig.tight_layout(rect=(0,0,1,.96));fig.savefig(path,dpi=100);plt.close(fig)
    return masses,a.numpy()


def render_xy_comparison(path, capture, sample, instance, candidate, logits, mode, model):
    plt=plotting();views=4 if mode=='full_scene_xy' else 3
    side=16 if views==4 else 8
    arrays=torch.stack([capture.candidate(i,candidate).mean(0) for i in range(len(logits))])
    mean=arrays.mean(1).numpy();maps=mean[:,:views*side*side].reshape(len(logits),views,side,side)
    fig,axes=plt.subplots(len(logits),views,figsize=(views*3.5,len(logits)*3.3),squeeze=False)
    for i in range(len(logits)):
        rgb=rgb_images(sample) if views==4 else crop_rgb(sample,i,model)
        for v in range(views):
            overlay(axes[i,v],rgb[v],maps[i,v],maps.max(),
                    sample['instance_masks'][instance,v].numpy() if views==4 else None,
                    sample['prompt_points'][i] if views==4 and v==0 else None)
            axes[i,v].set_title(f'Click {i} {"(target)" if i==instance else ""} / {"view" if views==4 else "crop"} {v}\nSAME candidate logit={logits[i,candidate]:.3f}')
    fig.suptitle('Same candidate, four different input clicks: does retrieval move with XY?\nFull: scene keys fixed. Crop: BOTH XY and retrieved crop pixels change; grids are not spatially comparable.')
    fig.tight_layout(rect=(0,0,1,.94));fig.savefig(path,dpi=110);plt.close(fig)
    metrics=[]
    if mode=='full_scene_xy':
        p=arrays[instance].clamp_min(1e-12)
        for i,q in enumerate(arrays.clamp_min(1e-12)):
            m=(p+q)/2
            js=.5*((p*(p.log()-m.log())).sum(-1)+(q*(q.log()-m.log())).sum(-1))
            metrics.append(dict(other_click=i,mean_query_js_nats=float(js.mean()),
                                same_candidate_logit=float(logits[i,candidate])))
    return metrics,arrays.numpy()


def prediction_stats(logits, target):
    logits=logits.float().cpu();target=int(target);pred=int(logits.argmax())
    return dict(predicted_index=pred,gt_rank=int((logits>logits[target]).sum())+1,
                gt_probability=float(logits.softmax(-1)[target]),
                gt_logit=float(logits[target]),correct=pred==target)


def render_context(path,sample,instance,candidates,reference_rgbs,logits,interventions):
    plt=plotting();fig,axes=plt.subplots(3,4,figsize=(16,11));rgb=rgb_images(sample)
    for v in range(4):
        overlay(axes[0,v],rgb[v],mask=sample['instance_masks'][instance,v].numpy(),point=sample['prompt_points'][instance] if v==0 else None)
        axes[0,v].set_title(f'Scene view {v}: green = target instance')
    for row,(role,candidate) in enumerate(candidates,1):
        for view in range(3):
            overlay(axes[row,view],reference_rgbs[candidate][view]);axes[row,view].set_title(f'{role}: ID {int(sample["candidate_ids"][candidate])}, orbit {[20,140,260][view]}')
    gt=candidates[0][1];top=logits.argsort(descending=True)[:5]
    axes[1,3].barh(range(5),logits.softmax(-1)[top].numpy(),color=['#10b981' if int(i)==gt else '#ef4444' for i in top])
    axes[1,3].set_yticks(range(5),[f'ID {int(sample["candidate_ids"][i])}{" GT" if int(i)==gt else ""}' for i in top]);axes[1,3].invert_yaxis();axes[1,3].set_title('200-way prediction: Top-5 probability')
    variants={'original':logits,**{k:v[instance] for k,v in interventions.items()}}
    labels=list(variants);ranks=[prediction_stats(v,gt)['gt_rank'] for v in variants.values()]
    axes[2,3].barh(range(len(labels)),ranks,color='#38bdf8');axes[2,3].set_yticks(range(len(labels)),[k.replace('_',' ') for k in labels]);axes[2,3].invert_yaxis();axes[2,3].set_title('Inference-only readout masks\nGT rank (lower better)')
    fig.suptitle('Inputs / actual asset RGB / prediction / fixed-feature readout interventions\nDA3 remains four-view. Intervention masks change only classifier key access; no retraining, not a new validation result.')
    fig.tight_layout(rect=(0,0,1,.92));fig.savefig(path,dpi=120,bbox_inches='tight');plt.close(fig)
