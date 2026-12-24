<p align="center">
  <a href="https://gaohchen.github.io/ALBUM/">
    <img src="docs/media/album-wordmark.webp" width="320" alt="ALBUM">
  </a>
</p>

<h1 align="center">
  <img src="docs/media/album-icon.png" width="34" height="34" align="absmiddle" alt="">&nbsp;<a href="https://gaohchen.github.io/ALBUM/">Asset Localization By Unified Matching</a>
</h1>

<p align="center">
  <a href="https://gaohchen.github.io/ALBUM/"><img src="https://img.shields.io/badge/Project-Page-2b6cb0?style=flat-square" alt="Project Page"></a>&nbsp;
  <a href="https://arxiv.org/abs/2612.39740"><img src="https://img.shields.io/badge/arXiv-2612.39740-b31b1b?style=flat-square" alt="arXiv Paper"></a>&nbsp;
  <a href="https://huggingface.co/Infinite888/ALBUM"><img src="https://img.shields.io/badge/Weights-Hugging%20Face-ff9d00?style=flat-square" alt="Model Weights"></a>&nbsp;
  <a href="https://huggingface.co/datasets/Infinite888/ALBUM-Dataset"><img src="https://img.shields.io/badge/Dataset-Coming%20Soon-2f855a?style=flat-square" alt="Dataset"></a>
</p>

<p align="center">
  <a href="https://gaohchen.github.io/">Huachen Gao</a><sup>1</sup>,
  <a href="https://scholar.google.com/citations?user=RpvgCYoAAAAJ&hl=zh-CN&oi=sra">Xin Zhang</a><sup>2</sup>,
  <a href="https://youjiazhang.github.io/">Youjia Zhang</a><sup>3</sup>,
  <a href="https://www.sibowu.com">Sibo Wu</a><sup>1</sup>,
  Wending Zhou<sup>4</sup>,
  <a href="https://scholar.google.com/citations?user=-rCulKwAAAAJ&hl=en">Bingbing Liu</a><sup>4</sup>,
  <a href="https://apchenstu.github.io/">Anpei Chen</a><sup>1</sup>
</p>

<p align="center">
  <sup>1</sup>Westlake University &nbsp;&middot;&nbsp;
  <sup>2</sup>Zhejiang University &nbsp;&middot;&nbsp;
  <sup>3</sup>Huazhong University of Science and Technology &nbsp;&middot;&nbsp;
  <sup>4</sup>Huawei Noah's Ark Lab
</p>

https://github.com/user-attachments/assets/941bfed5-66f8-4e2d-8e26-467ff68463a0

From unposed multi-view RGB images and point prompts, **ALBUM** retrieves exact object assets from a customized library and estimates their **7DoF 3D layout** in a **single feed-forward pass**.

Each reconstructed object keeps its complete unobserved surfaces, authored PBR materials, and articulation joints. Because retrieval is performed via **unified reference matching** against rendered candidate views, you can **swap in entirely unseen asset libraries at inference time without updating network weights**.

- **Unified Matching & Layout**: Shared multi-view instance tokens simultaneously guide candidate reference matching and canonical-render-conditioned 7DoF layout decoding with orientation refinement.
- **Zero-Shot Library Transfer**: Evaluates arbitrary candidate pools at inference time with fixed weights, reaching **72.21% Top-1 / 93.45% Top-5** on unseen ALBUM-Bench assets, **63.50% exact-identity joint success** on ALBUM-Bench, and **48.4% instance alignment accuracy** on Scan2CAD.
- **Curated Dataset & Scene Generator**: Built with **6,961 textured assets** (4,236 static + 2,725 articulated across 97 categories) and **100,414 furnished room layouts** with RGB, metric depth, surface normals, camera poses, and cross-view instance masks.

<p align="center">
  <a href="https://gaohchen.github.io/ALBUM/#method">
    <img src="docs/media/album-pipeline.webp" width="100%" alt="ALBUM architecture overview">
  </a>
</p>

## Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .

# Optional dependencies for training or scene generation
python -m pip install -e ".[train]"
python -m pip install -e ".[scene-gen]"
```

## Checkpoints and Inference

| Checkpoint | Click Support | Status | Link |
| --- | --- | --- | --- |
| `album.pt` | Anchor view & arbitrary-view clicks | Available | [Infinite888/ALBUM](https://huggingface.co/Infinite888/ALBUM) |

```bash
python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('Infinite888/ALBUM', 'album.pt'))"

CUDA_VISIBLE_DEVICES=0 python scripts/infer.py \
  --checkpoint /path/to/album.pt \
  --config configs/album_train.yaml \
  --help
```

<details>
<summary><b>Programmatic Model Instantiation</b></summary>

```python
from omegaconf import OmegaConf
from album import ALBUM, create_object

cfg = OmegaConf.load("configs/album_train.yaml")
model = create_object(cfg.model.config)
```

</details>

## Data & Caches

- **ALBUM Dataset**: [Infinite888/ALBUM-Dataset](https://huggingface.co/datasets/Infinite888/ALBUM-Dataset) (*Coming Soon* — 6,961 textured 3D assets and 100K+ multi-view indoor scenes)
- **Scene Generation & Cycles Rendering**: See **[scene_generation/README.md](scene_generation/README.md)** for asset front curation, room shell construction, layout generation, Blender Cycles rendering, and panorama-to-perspective conversion.

Update dataset and cache paths in [configs/album_train.yaml](configs/album_train.yaml) before running training or custom-library inference.

<details>
<summary><b>Reference Bank & Cache Preparation Commands</b></summary>

<br>

1. **Scene metadata `.npz` caches** (`camera_meta_cache_dir`, `instance_meta_cache_dir`, `mask_visibility_cache_dir`):
   ```bash
   python scripts/prepare/build_camera_meta.py --roots /path/to/rendering/ase --out-dir /path/to/camera_meta
   python scripts/prepare/build_instance_meta.py --roots /path/to/rendering/ase --out-dir /path/to/instance_meta
   python scripts/prepare/build_mask_visibility.py --roots /path/to/rendering/ase --out-dir /path/to/mask_visibility_v2
   ```

2. **3-view orbit classification reference bank** (`model.config.cls_reference_bank_path`):
   ```bash
   blender --background --python scripts/prepare/render_reference_orbit_blender.py -- --tasks /path/to/reference_tasks.json
   ```

3. **Frozen DINOv3 patch cache** (`model.config.reference_patch_cache`, optional for training acceleration):
   ```bash
   python scripts/prepare/cache_reference_patches.py --config configs/album_train.yaml --bank 0 --output /path/to/reference_patches/rgb
   python scripts/prepare/cache_reference_patches.py --config configs/album_train.yaml --bank 0 --white --output /path/to/reference_patches/white
   ```

4. **$256\times 256$ canonical orthographic layout cache** (`model.config.canonical_layout_cache`):
   ```bash
   CUDA_VISIBLE_DEVICES=0 blender --background --python scripts/prepare/render_canonical_layout_blender.py -- --tasks /path/to/canonical_tasks.json --resolution 256 --background white
   python scripts/prepare/pack_canonical_layout_cache.py --plan /path/to/pack_plan.json --output /path/to/canonical_layout_packed
   ```

</details>

## Train

```bash
torchrun --standalone --nproc-per-node=8 \
  scripts/train.py \
  --config configs/album_train.yaml
```

Set `checkpoint.resume_checkpoint_path` in [configs/album_train.yaml](configs/album_train.yaml) to resume from an existing checkpoint (or `null` when training from scratch).

## Repository Structure

```text
ALBUM/
├── configs/           # Model and training configuration (album_train.yaml)
├── src/album/         # Core ALBUM network, unified matcher, and canonical layout heads
├── training/          # Trainer loop, multitask losses, datasets, and runtime utilities
├── scripts/           # Training, inference, and offline bank/cache preparation scripts
├── scene_generation/  # Asset front curation, room shells, layouts, Cycles & pano rendering
└── docs/media/        # Project figures and logos
```

## Citation

```bibtex
@article{gao2026album,
  title   = {ALBUM: Asset Localization By Unified Matching},
  author  = {Gao, Huachen and Zhang, Xin and Zhang, Youjia and Wu, Sibo and Zhou, Wending and Liu, Bingbing and Chen, Anpei},
  journal = {arXiv preprint arXiv:2612.39740},
  year    = {2026}
}
```

## License

This project is released under the [Apache License 2.0](LICENSE). Pretrained upstream backbones and weights (including SAM 3.1, Depth Anything 3, and DINOv3) remain subject to their respective upstream licenses and terms of use.
