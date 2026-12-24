import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import front_policy

BANK = Path('/home/huachen/projects/Instant3D-codebook/ASE_V26_DepthEXR_Random20K_20260908')
MODEL = '/home/share/public_nas/pretrained/Qwen3-VL-8B-Instruct'
DIRS = ['-Y', '+X', '+Y', '-X']
TILE = 256
CELLS = [(0, 0), (0, TILE), (0, 2 * TILE), (TILE, 0)]
BACKGROUND = np.array([219, 224, 232], np.uint8)
try:
    FONT = ImageFont.load_default(size=24)
except TypeError:
    FONT = ImageFont.load_default()

SINGLE = """This picture shows a 3D model of a {cat}. Is this picture the object's FRONT view, the side a person normally faces when using it and the view a product catalogue photo would use? Rule: {rule}
Answer Yes or No."""

COMPARE = """These four pictures show the same 3D model of a {cat} from four sides, labelled A, B, C and D. Which picture shows the object's FRONT, the side a person normally faces when using it and the view a product catalogue photo would use? Rule: {rule}
Answer with one letter: A, B, C or D."""


def tiles_of(path):
    a = np.asarray(Image.open(path).convert('RGB')).copy()
    out = []
    for r, c in CELLS:
        t = a[r:r + TILE, c:c + TILE].copy()
        t[:30, :30] = BACKGROUND
        out.append(t)
    return out


def grid_of(tiles, order):
    out = []
    for label, src in zip('ABCD', order):
        img = Image.fromarray(tiles[src].copy())
        d = ImageDraw.Draw(img)
        d.rectangle((0, 0, 34, 34), fill=(255, 220, 0))
        d.text((9, 4), label, fill=(0, 0, 0), font=FONT)
        out.append(np.asarray(img))
    return Image.fromarray(np.concatenate([np.concatenate(out[:2], 1), np.concatenate(out[2:], 1)], 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--views', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--codes', type=int, nargs='*')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=1)
    args = ap.parse_args()
    from transformers import AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained(MODEL)
    processor.tokenizer.padding_side = 'left'
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map='cuda:0').eval()
    tok = processor.tokenizer
    yes_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ('Yes', 'yes', 'YES', ' Yes')})
    no_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ('No', 'no', 'NO', ' No')})
    letter_ids = [tok.encode(c, add_special_tokens=False)[0] for c in 'ABCD']

    def last_logits(images, text):
        msgs = [[{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': text}]}] for _ in images]
        prompts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        inputs = processor(text=prompts, images=images, padding=True, return_tensors='pt').to(model.device)
        with torch.no_grad():
            return model(**inputs).logits[:, -1].float()

    names = {a['code_id']: a['training_semantic'] for a in json.loads((BANK / 'assets.json').read_text())}
    paths = sorted(args.views.glob('*.png'))
    if args.codes:
        keep = set(args.codes)
        paths = [p for p in paths if int(p.stem) in keep]
    paths = [p for p in paths if int(p.stem) % args.num_shards == args.shard]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        done = {json.loads(line)['code'] for line in args.out.read_text().splitlines() if line.strip()}
    orders = [[(slot + shift) % 4 for slot in range(4)] for shift in range(4)]
    with args.out.open('a') as stream:
        for n, path in enumerate(paths):
            code = int(path.stem)
            if code in done:
                continue
            cat = names[code]
            grp = front_policy.group(cat)
            rule = front_policy.RULES[grp]
            tiles = tiles_of(path)
            logits = last_logits([Image.fromarray(t) for t in tiles], SINGLE.format(cat=cat.replace('_', ' '), rule=rule))
            p_single = torch.sigmoid(torch.logsumexp(logits[:, yes_ids], -1) - torch.logsumexp(logits[:, no_ids], -1))
            logits = last_logits([grid_of(tiles, o) for o in orders], COMPARE.format(cat=cat.replace('_', ' '), rule=rule))
            probs = torch.softmax(logits[:, letter_ids], -1).cpu().numpy()
            per_view = np.zeros(4)
            for o, p in zip(orders, probs):
                for slot, src in enumerate(o):
                    per_view[src] += p[slot] / len(orders)
            stream.write(json.dumps(dict(code=code, category=cat, group=grp,
                                         p_single=dict(zip(DIRS, map(float, p_single.cpu().numpy()))),
                                         p_compare=dict(zip(DIRS, map(float, per_view))),
                                         slot_bias=probs.mean(0).round(4).tolist())) + '\n')
            stream.flush()
            if n % 100 == 0:
                print(f'shard {args.shard}: {n}/{len(paths)}', flush=True)
    print(f'JUDGE_DONE shard={args.shard}', flush=True)


if __name__ == '__main__':
    main()
