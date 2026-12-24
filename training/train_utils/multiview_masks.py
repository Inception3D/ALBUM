from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F


@torch.no_grad()
def render_multiview_masks(prediction, batch, *, max_instances=4, step=0):
    logits = prediction.get('cls_mask_logits')
    if not torch.is_tensor(logits):
        return None
    images, masks, ids = (batch.get(key) for key in ('images', 'instance_masks', 'gt_id'))
    if not all(torch.is_tensor(value) for value in (images, masks, ids)):
        return None
    if (logits.ndim != 5 or masks.ndim != 5 or images.ndim != 5
            or logits.shape[:3] != masks.shape[:3]
            or logits.shape[:2] != ids.shape
            or logits.shape[0] != images.shape[0] or logits.shape[2] != images.shape[1]):
        raise ValueError('Mask visualization expects aligned B,I,V masks and B,V,3,H,W images')
    eligible = (ids.detach().cpu() >= 0)
    rows = eligible.any(-1).nonzero(as_tuple=True)[0]
    if not len(rows):
        return None
    row = int(rows[0])
    queries = eligible[row].nonzero(as_tuple=True)[0][:max(1, int(max_instances))]
    rgb = images[row].detach().float().cpu()
    mean = rgb.new_tensor([.485, .456, .406])[:, None, None]
    std = rgb.new_tensor([.229, .224, .225])[:, None, None]
    rgb = ((rgb * std + mean).clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
    views, height, width = rgb.shape[:3]
    prob = logits[row, queries.to(logits.device)].detach().float().cpu().sigmoid()
    prob = F.interpolate(prob, size=(height, width), mode='bilinear', align_corners=False).numpy()
    target = masks[row, queries.to(masks.device)].detach().float().cpu()
    target = F.interpolate(target, size=(height, width), mode='nearest').numpy() > .5
    binary = prob >= .5
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 16)
    except OSError:
        font = ImageFont.load_default()
    margin, gap, title_height, query_height, label_height = 116, 6, 56, 36, 25
    block_height = query_height + 3 * (height + label_height + gap)
    canvas = Image.new('RGB', (margin + views * (width + gap), title_height + len(queries) * block_height), '#171b24')
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), f'Multiview instance masks | step {step}', font=font, fill='white')
    draw.text((8, 30), 'Pred: P >= 0.5 | Probability: blue=0, red=1 | Yellow cross: input click in view 0', font=font, fill='#c5cad4')
    scene = batch.get('seq_name', ['scene'] * images.shape[0])[row]
    captions = [f'{scene}; step {step}; columns are all {views} scene views.']
    points = batch.get('prompt_points')
    candidates = prediction.get('candidate_ids', batch.get('candidate_ids'))
    scores = prediction.get('cls_logits')
    query_indices = batch.get('visual_instance_indices')
    for index, query in enumerate(queries.tolist()):
        query_id = int(query_indices[row, query]) if torch.is_tensor(query_indices) else query
        title = f'Query {query_id} | GT asset {int(ids[row, query])}'
        if torch.is_tensor(scores) and torch.is_tensor(candidates):
            slot = int(scores[row, query].argmax())
            asset = candidates[row, slot] if candidates.ndim == 2 else candidates[row, query, slot]
            title += f' | Predicted asset {int(asset)}'
        y_base = title_height + index * block_height
        draw.text((8, y_base + 7), title, font=font, fill='white')
        captions.append(title)
        for view in range(views):
            intersection = np.count_nonzero(binary[index, view] & target[index, view])
            union = np.count_nonzero(binary[index, view] | target[index, view])
            iou = intersection / union if union else 1.0
            p = prob[index, view]
            heat = np.stack((p, .35 * (1 - np.abs(2 * p - 1)), 1 - p), -1) * 255
            tiles = []
            for mask, color in ((target[index, view], [40, 225, 100]), (binary[index, view], [255, 85, 55])):
                overlay = rgb[view].astype(np.float32).copy()
                overlay[mask] = .45 * overlay[mask] + .55 * np.asarray(color)
                tiles.append(overlay.astype(np.uint8))
            tiles.append((.4 * rgb[view] + .6 * heat).clip(0, 255).astype(np.uint8))
            for band, (label, tile) in enumerate(zip(('GT', 'Pred', 'Probability'), tiles)):
                x = margin + view * (width + gap)
                y = y_base + query_height + band * (height + label_height + gap)
                if view == 0:
                    draw.text((8, y + label_height + height // 2), label, font=font, fill='white')
                label_text = f'View {view}'
                if band == 0 and not target[index, view].any():
                    label_text += ' | GT absent'
                if band == 1:
                    label_text += f' | IoU {iou:.3f}'
                draw.text((x, y + 3), label_text, font=font, fill='#dce1e9')
                canvas.paste(Image.fromarray(tile), (x, y + label_height))
                if view == 0 and torch.is_tensor(points):
                    point = points[row, query].detach().float().cpu()
                    cx = x + min(max(float(point[0]), 0), width - 1)
                    cy = y + label_height + min(max(float(point[1]), 0), height - 1)
                    draw.line((cx - 6, cy, cx + 6, cy), fill='yellow', width=2)
                    draw.line((cx, cy - 6, cx, cy + 6), fill='yellow', width=2)
    captions.append('GT and predicted masks remain separate for each query, including views where GT is absent. '
                    'Probabilities are sigmoid(logits), bilinearly resized to the image; threshold 0.5. '
                    'GT masks are labels for comparison only.')
    return np.asarray(canvas), '\n'.join(captions)
