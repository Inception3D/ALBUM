from __future__ import annotations

import glob
import json
import logging
import os
import os.path as osp
from pathlib import Path
from data.datasets.internscenes_io import _is_rank0
from data.datasets.scene_archive import path_isdir

_INTERNSCENES_SCAN_SKIP_VERSION = 1
_DEFAULT_SCAN_SKIP_FILE = "internscenes_missing_id_to_obj_skip_v1.json"


class SceneIndexMixin:

    def _apply_split(self, scene_ids):
        if self.split is None:
            return scene_ids
        if self.split not in ("train", "val", "test"):
            return scene_ids
        import hashlib

        scene_split = None
        if self.split_cache_file:
            if getattr(self, "_scene_split_map", None) is None:
                import torch

                payload = torch.load(self.split_cache_file, map_location="cpu", weights_only=False)
                self._scene_split_map = payload["scene_split"]
                logging.info(
                    "InternScenes coverage split loaded from %s (scheme=%s, %d scenes)",
                    self.split_cache_file,
                    payload.get("scheme", "?"),
                    len(self._scene_split_map),
                )
            scene_split = self._scene_split_map

        threshold = int(self.train_ratio * 100)
        want = "train" if self.split == "train" else "val"
        import os as _os

        _subset = _os.path.basename(str(self.ROOT).rstrip("/")) if self.ROOT else ""
        _matched = [0]

        def assign(scene):
            if scene_split is not None:
                for cand in (
                    f"{_subset}/{scene}",
                    f"{_subset}/{scene.replace('__', '/')}",
                    scene,
                ):
                    if cand in scene_split:
                        _matched[0] += 1
                        return scene_split[cand]
            bucket = int(hashlib.md5(scene.encode()).hexdigest(), 16) % 100
            return "train" if bucket < threshold else "val"

        kept = [s for s in scene_ids if assign(s) == want]
        logging.info(
            f"InternScenes split={self.split}: kept {len(kept)}/{len(scene_ids)} scenes"
            f" (coverage_map={'on' if scene_split is not None else 'off'},"
            f" map_hits={_matched[0]}/{len(scene_ids)},"
            f" threshold={threshold}, train_ratio={self.train_ratio})"
        )
        if scene_split is not None:
            logging.info(
                "InternScenes split is scene-level (not a view-range split): "
                "all sampled frames for a sample come from its assigned scene"
            )
        return kept

    def _resolve_scan_skip_file(self, scan_skip_file: str = None) -> str:
        if scan_skip_file:
            return str(scan_skip_file)
        training_root = Path(__file__).resolve().parents[2]
        return str(training_root / "codebooks" / _DEFAULT_SCAN_SKIP_FILE)

    def _scan_skip_cache_key(self) -> str:
        return osp.normpath(osp.abspath(osp.expanduser(str(self.ROOT))))

    def _read_scan_skip_payload(self) -> dict:
        if not self.scan_skip_file:
            return {}
        cache_path = Path(self.scan_skip_file)
        if not cache_path.exists():
            return {}
        try:
            with open(cache_path) as f:
                payload = json.load(f)
        except Exception as exc:
            if _is_rank0():
                logging.warning(
                    "Failed to read InternScenes scan skip cache %s: %s",
                    cache_path,
                    exc,
                )
            return {}
        if not isinstance(payload, dict):
            return {}
        if payload.get("version") != _INTERNSCENES_SCAN_SKIP_VERSION:
            return {}
        return payload

    def _load_missing_id_to_obj_skip(self) -> set[str]:
        payload = self._read_scan_skip_payload()
        root_entry = payload.get("roots", {}).get(self._scan_skip_cache_key(), {})
        missing_scenes = {
            str(scene_name) for scene_name in root_entry.get("missing_id_to_obj", [])
        }
        if missing_scenes and _is_rank0():
            logging.info(
                "InternScenes scan skip cache loaded: %d missing-id scenes for %s",
                len(missing_scenes),
                self.ROOT,
            )
        return missing_scenes

    def _save_missing_id_to_obj_skip(self, missing_scenes: set[str]) -> None:
        if not missing_scenes or not self.scan_skip_file or not _is_rank0():
            return

        cache_path = Path(self.scan_skip_file)
        payload = self._read_scan_skip_payload()
        roots = payload.setdefault("roots", {})
        root_key = self._scan_skip_cache_key()
        root_entry = roots.setdefault(root_key, {})
        old_missing = set(root_entry.get("missing_id_to_obj", []))
        merged_missing = old_missing | {str(scene_name) for scene_name in missing_scenes}
        if merged_missing == old_missing:
            return

        payload["version"] = _INTERNSCENES_SCAN_SKIP_VERSION
        root_entry["root"] = self.ROOT
        root_entry["missing_id_to_obj"] = sorted(merged_missing)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_name(f"{cache_path.name}.tmp.{os.getpid()}")
        with open(tmp_path, "w") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp_path, cache_path)
        logging.info(
            "InternScenes scan skip cache updated: %d missing-id scenes for %s -> %s",
            len(merged_missing),
            self.ROOT,
            cache_path,
        )

    def _load_dataset(self):
        if not path_isdir(getattr(self, "_scene_archive", None), self.ROOT):
            raise FileNotFoundError(f"Dataset root not found: {self.ROOT}")

        if self._camera_meta_idx is not None:
            scene_dirs = [osp.join(self.ROOT, str(rel)) for rel in self._camera_meta_scene_rels]
        else:
            scene_dirs = self._scene_directories()

        if not scene_dirs:
            raise FileNotFoundError(f"No scene directories under: {self.ROOT}")

        scene_frame_counts = {}
        skip_missing_id_scenes = self._load_missing_id_to_obj_skip()
        skipped_by_cache = 0
        self._missing_id_to_obj_scenes = set()
        for scene_dir in scene_dirs:
            scene_name = "__".join(Path(osp.relpath(scene_dir, self.ROOT)).parts)
            if scene_name in skip_missing_id_scenes:
                frame_count = 0
                skipped_by_cache += 1
            else:
                frame_count = self._scan_one_scene(scene_dir, scene_name)
            scene_frame_counts[scene_name] = frame_count
            self.scenes[scene_name] = scene_dir
        self._save_missing_id_to_obj_skip(self._missing_id_to_obj_scenes)

        self.scene_frame_counts = {
            k: v for k, v in scene_frame_counts.items() if v >= self.min_num_images
        }
        self.scenes = {k: self.scenes[k] for k in self.scene_frame_counts}
        if skipped_by_cache and _is_rank0():
            logging.info(
                "InternScenes scan skip cache skipped %d known missing-id scenes.",
                skipped_by_cache,
            )
        skipped = len(scene_frame_counts) - len(self.scenes)
        if skipped:
            logging.info(f"Skipped {skipped} scenes with < {self.min_num_images} frames.")
        if not self.scenes:
            raise FileNotFoundError(f"No valid scenes under: {self.ROOT}")

    def _scan_one_scene(self, scene_dir, scene_name):
        id_to_obj_path = osp.join(scene_dir, "id_to_obj.json")
        if self._scene_id_map_cache is not None:
            self.id_to_obj_cache[scene_name] = self._scene_id_map_cache[scene_name]
        else:
            if not osp.exists(id_to_obj_path):
                self._missing_id_to_obj_scenes.add(scene_name)
                if _is_rank0():
                    logging.debug(f"Missing id_to_obj.json: {scene_dir}")
                return 0
            with open(id_to_obj_path) as f:
                self.id_to_obj_cache[scene_name] = json.load(f)

        if (
            self._inst_meta_names_by_scene is not None
            and scene_name in self._inst_meta_names_by_scene
        ):
            self.available_instances_cache[scene_name] = self._inst_meta_names_by_scene[scene_name]
        else:
            objs_dir = osp.join(scene_dir, "clean_canonical_instances")
            if osp.isdir(objs_dir):
                npz_files = glob.glob(osp.join(objs_dir, "*.npz"))
                self.available_instances_cache[scene_name] = [
                    osp.splitext(osp.basename(f))[0] for f in npz_files
                ]
            else:
                self.available_instances_cache[scene_name] = []

        camera_meta = self._camera_meta_slice(scene_name)
        if camera_meta is not None:
            _, start, end = camera_meta
            frame_ids = [int(x) for x in self._camera_meta_frame_ids[start:end].tolist()]
            self.camera_order_cache[scene_name] = frame_ids
            return len(frame_ids)

        rgb_files = sorted(
            glob.glob(osp.join(scene_dir, "r_*.png")),
            key=lambda x: self._extract_frame_number(Path(x).name),
        )
        rgb_files = [
            f for f in rgb_files if "ID" not in Path(f).name and "_vis" not in Path(f).name
        ]

        frame_count = len(rgb_files)
        self.camera_order_cache[scene_name] = list(range(frame_count))

        return frame_count

    def _first_level_scene_directories(self):
        directories = sorted(
            d for d in glob.glob(osp.join(self.ROOT, "*")) if osp.isdir(d)
        )
        if not directories:
            raise FileNotFoundError(f"No scene directories under: {self.ROOT}")
        return directories
