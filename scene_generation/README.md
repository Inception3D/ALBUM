# ALBUM Scene Generation & Rendering Pipeline

This directory contains the room construction, semantic layout generation, occurrence balancing, Blender Cycles rendering, and panorama-to-perspective conversion pipeline from **[ALBUM: Asset Localization By Unified Matching](https://arxiv.org/abs/2612.39740)**, used to construct the **[ALBUM Dataset](https://huggingface.co/datasets/Infinite888/ALBUM-Dataset)** (100K+ furnished indoor rooms built from 6,961 curated textured assets, including 2,725 articulated assets across 97 categories).

## Directory Structure

```text
scene_generation/
├── curation/               # Asset canonical-front alignment using Qwen3-VL-8B & geometric rules
│   ├── render_front_views.py       # Renders 4 horizontal views (-Y/+X/+Y/-X) + top view via pyrender
│   ├── yaw_geometry.py             # Normal 4-fold peaks, minimum-area rect & upper-centroid geometry
│   ├── plan_yaw.py                 # Arbitrary-angle yaw snapping candidate planner
│   ├── front_policy.py             # VLM prompt templates and direction voting policies
│   ├── judge_front.py              # Qwen3-VL-8B-Instruct 4-permutation semantic front judgement
│   ├── handle_dirs.py              # Handle-direction canonicalization rules
│   ├── decide_front.py             # Combines VLM proposals, geometric rules & review verdicts
│   ├── front_fix.py                # Canonical transform Cfix = S(1/e') T(-c') Rz(yaw) computation
│   └── build_release.py            # Applies Cfix to meshes, symmetry tables, instance metadata & panels
├── shell/                  # Room shell geometry, textures, opening fitting & mesh repair
│   ├── ase_room_shell.py           # Wall, floor, ceiling, door & window shell geometry builder
│   ├── ase_room_textures.py        # PBR wall/floor/ceiling material and texture assignment
│   ├── ase_build_shells.py         # Batch shell assembly entrypoint in Blender
│   ├── ase_fit_opening_assets.py   # Door and window asset fitting into structural openings
│   ├── ase_shell_camera_fallback.py# Camera trajectory fallback validation for shells
│   ├── ase_render_shell_video.py   # Turntable / preview video rendering for shell inspection
│   ├── repair_shell_batch.py       # Constrained Delaunay polygon repair for room shells
│   └── paths.py                    # Path helpers for shell repair batches
├── layout/                 # Semantic layout generation, placement rules & UID balancing
│   ├── engine.py                   # V25 UID-budgeted layout reconstruction engine
│   ├── batch.py                    # Sharded batch builder with atomic publication
│   ├── run.py                      # Main layout generation launcher
│   ├── rebuild_engine.py           # Core OBB-to-asset layout reconstruction helpers
│   ├── release_geometry.py         # Readback support-height and opening-fit geometry checks
│   ├── semantic_layout_v20.py      # Support-furniture-first semantic placement rules
│   ├── migrate_layouts_v19.py      # Layout migration and contact normalization utilities
│   ├── audit_sizes.py              # Physical size policy and dimension audits
│   ├── ase_balance_layouts_v4.py   # Constrained UID occurrence balancing across scenes
│   ├── ase_repair_and_densify_layout_v4.py # Collision repair and attachment/clutter densification
│   ├── ase_asset_taxonomy.py       # Asset category and placement-role taxonomy
│   ├── build_adaptive_fine110_full_v18.py  # Adaptive fine-category sampling helpers
│   └── common.py                   # Atomic JSON I/O utilities
├── rendering/              # Blender Cycles rendering, lighting, depth/normal export & QA
│   ├── blender_render_dataset.py   # Direct Cycles renderer (RGB, depth, normal, instance IDs)
│   ├── blender_populate_prebuilt.py# Prebuilt shell loader, asset instancing & camera setup
│   ├── ase_natural_lighting.py     # Natural indoor lighting profile configuration
│   ├── frame_sampling.py           # Deterministic viewpoint sampling along room trajectories
│   ├── depth_half.py               # Float16 metric depth serialization and validation
│   ├── normal_exr.py               # Surface normal EXR decoding
│   ├── normal_png.py               # Surface normal 16-bit PNG encoding and verification
│   ├── validate_scene.py           # Per-scene output contract & geometric consistency QA
│   ├── input_guard.py              # Read-only input integrity guard
│   ├── stop_control.py             # Graceful worker stop signaling
│   ├── common.py                   # Shared serialization helpers
│   └── worker.py                   # Multi-GPU distributed rendering worker
└── panorama/               # Equirectangular panorama to perspective dataset conversion
    ├── convert_ase_pano_to_perspective.py # Single-scene pano-to-perspective projection (RGB/depth/ID/normal)
    └── convert_ase_pano_full.py           # Parallel dataset-wide conversion driver
```

## Pipeline Overview

### 0. Asset Curation & Semantic-Front Alignment (`curation/`)

Aligns directional assets so that $+Z$ points up and the semantic front faces $-Y$ using four horizontal renders (`-Y/+X/+Y/-X`), geometric symmetry cues, and `Qwen3-VL-8B-Instruct` permutation-invariant visual comparison, then propagates the resulting canonical transform $C_{\mathrm{fix}}$ consistently across meshes, symmetry tables, and instance metadata:

```bash
python scene_generation/curation/render_front_views.py --help
python scene_generation/curation/judge_front.py --help
python scene_generation/curation/decide_front.py --help
python scene_generation/curation/build_release.py --help
```

### 1. Room Shell Construction (`shell/`)

Builds watertight indoor room shells (walls, floors, ceilings, baseboards, door/window openings) from floorplan annotations with randomized PBR surface textures and repairs invalid floor/ceiling polygons via constrained Delaunay triangulation.

```bash
blender --background --python scene_generation/shell/ase_build_shells.py -- \
  --help
```

To repair shells with invalid floor/ceiling polygons:

```bash
blender --background --python scene_generation/shell/repair_shell_batch.py -- \
  --help
```

### 2. Semantic Layout Generation & UID Balancing (`layout/`)

Populates room shells using support-furniture-first ordering (structural openings and large furniture before supported attachments and clutter), enforces physical scale bounds and collision/support-height checks, and balances asset UID occurrences across the training split.

```bash
python scene_generation/layout/run.py --help
```

### 3. Cycles Rendering & Validation (`rendering/`)

Appends authored `.blend` assets into each prebuilt shell (`link=False` to preserve original PBR shader graphs), configures natural indoor lighting, and renders pixel-aligned **RGB**, **float16 metric depth**, **surface normals**, **instance segmentation masks**, and **camera parameters**.

Single-scene render inside Blender:

```bash
blender --background --python scene_generation/rendering/blender_render_dataset.py -- \
  --scene-key <SCENE_KEY> \
  --base-scene <BASE_SCENE_ID> \
  --base-blend /path/to/shell.blend \
  --layout /path/to/layout.json \
  --scene-meta /path/to/scene_meta.json \
  --catalog /path/to/asset_catalog.json
```

Distributed multi-GPU rendering worker:

```bash
python scene_generation/rendering/worker.py --help
```

Validate rendered outputs against the dataset contract:

```bash
python scene_generation/rendering/validate_scene.py --help
```

### 4. Panorama-to-Perspective Conversion (`panorama/`)

Projects rendered equirectangular panoramas (RGB, depth, surface normals, instance masks, and camera extrinsics/intrinsics) into perspective training views (e.g., 70° FoV, 256×256):

```bash
python scene_generation/panorama/convert_ase_pano_full.py --help
```

## Requirements

- **Blender 4.x** (with Cycles GPU support) for `shell/` and `rendering/`
- **Python 3.10+** with `numpy`, `scipy`, `shapely`, `orjson`, `opencv-python`, `pillow`
