from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import tempfile
import time

import cv2
import numpy as np


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def perspective_map(
    height: int,
    width: int,
    *,
    size: int = 512,
    fov: float = 80.0,
    yaw: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    if width != 2 * height:
        raise ValueError(f"expected a 2:1 panorama, got {width}x{height}")
    angle = math.radians(fov)
    if not 0 < angle < math.pi:
        raise ValueError("perspective FOV must be in (0, 180) degrees")
    focal = size / (2 * math.tan(angle / 2))
    y, x = np.mgrid[:size, :size]
    rays = np.stack(
        [(x - size / 2) / focal, -(y - size / 2) / focal, -np.ones_like(x)],
        axis=-1,
    )
    cosine, sine = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    rotation = np.array(
        [[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]],
        dtype=np.float64,
    )
    directions = rays @ rotation.T
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    longitude = np.arctan2(directions[..., 0], -directions[..., 2])
    latitude = np.arcsin(np.clip(directions[..., 1], -1, 1))
    map_x = ((longitude / (2 * math.pi) + 0.5) * width - 0.5).astype(np.float32)
    map_y = ((0.5 - latitude / math.pi) * height - 0.5).astype(np.float32)
    return map_x, map_y


def project(
    rgb: np.ndarray,
    instance: np.ndarray,
    mapping: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    if rgb.shape[:2] != instance.shape[:2]:
        raise ValueError("panorama RGB and instance map shapes differ")
    map_x, map_y = mapping
    image = cv2.remap(
        rgb,
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )
    mask = cv2.remap(
        instance,
        map_x,
        map_y,
        cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_WRAP,
    )
    return image, mask


def self_test() -> None:
    height, width = 128, 256
    rgb = np.zeros((height, width, 3), np.uint8)
    ids = np.zeros((height, width), np.uint16)
    rgb[:, width // 2 - 3 : width // 2 + 3, 1] = 255
    ids[:, width // 2 - 3 : width // 2 + 3] = 600
    mapping = perspective_map(height, width, size=64, fov=80, yaw=0)
    image, mask = project(rgb, ids, mapping)
    if image[32, 32, 1] < 250 or mask[32, 32] != 600:
        raise AssertionError("forward-view projection self-test failed")
    ids[:, :4] = ids[:, -4:] = 900
    _, back = project(rgb, ids, perspective_map(height, width, size=64, fov=80, yaw=180))
    if back[32, 32] != 900 or back.dtype != np.uint16:
        raise AssertionError("seam/instance projection self-test failed")


def parse_source(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("source must be LABEL=/absolute/dataset/root")
    label, raw_path = value.split("=", 1)
    path = Path(raw_path).resolve()
    if not label or not path.is_absolute():
        raise argparse.ArgumentTypeError("source must have a label and absolute path")
    return label, path


def completed_scenes(label: str, root: Path, limit: int) -> list[dict[str, str]]:
    queue = root / "_queue" / "done"
    if not queue.is_dir():
        raise FileNotFoundError(queue)
    selected: list[dict[str, str]] = []
    for job_path in sorted(queue.glob("*/*.json")):
        try:
            job = json.loads(job_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        source = Path(job.get("result", {}).get("output") or job.get("output", ""))
        if not source.is_dir():
            continue
        try:
            done = json.loads((source / ".done.json").read_text(encoding="utf-8"))
            summary = json.loads(
                (source / "direct_render_summary.json").read_text(encoding="utf-8")
            )
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        if not done.get("valid") or summary.get("camera_model") != "equirectangular":
            continue
        records = summary.get("renders", [])
        if not records or len(records) != int(done["frames"]):
            continue
        if not all(
            (source / record["rgb"]).is_file()
            and (source / record["instance"]).is_file()
            for record in records
        ):
            continue
        selected.append(
            {
                "dataset": label,
                "dataset_root": str(root),
                "scene": source.name,
                "source": str(source),
                "frames": len(records),
            }
        )
        if limit and len(selected) >= limit:
            break
    if limit and len(selected) < limit:
        raise RuntimeError(f"{label}: found only {len(selected)} complete scenes, need {limit}")
    return selected


def load_records(source: Path) -> list[dict]:
    summary = json.loads(
        (source / "direct_render_summary.json").read_text(encoding="utf-8")
    )
    if summary.get("camera_model") != "equirectangular":
        raise ValueError(f"{source}: not an equirectangular render")
    return summary["renders"]


def validate_scene(
    source: Path,
    destination: Path,
    records: list[dict],
    size: int,
) -> dict[str, object]:
    sample_indices = sorted({0, len(records) // 2, len(records) - 1})
    for index in sample_indices:
        record = records[index]
        src_ids = cv2.imread(str(source / record["instance"]), cv2.IMREAD_UNCHANGED)
        rgb = cv2.imread(str(destination / Path(record["rgb"]).name), cv2.IMREAD_UNCHANGED)
        ids = cv2.imread(
            str(destination / Path(record["instance"]).name), cv2.IMREAD_UNCHANGED
        )
        if rgb is None or ids is None:
            raise RuntimeError(f"{destination}: missing output at record {index}")
        if rgb.shape != (size, size, 3) or rgb.dtype != np.uint8:
            raise RuntimeError(f"{destination}: invalid RGB shape/dtype {rgb.shape}/{rgb.dtype}")
        if ids.shape != (size, size) or ids.dtype != np.uint16:
            raise RuntimeError(f"{destination}: invalid ID shape/dtype {ids.shape}/{ids.dtype}")
        if not set(np.unique(ids)).issubset(set(np.unique(src_ids))):
            raise RuntimeError(f"{destination}: interpolated/unknown instance ID detected")
    rgb_count = sum(1 for record in records if (destination / Path(record["rgb"]).name).is_file())
    id_count = sum(
        1 for record in records if (destination / Path(record["instance"]).name).is_file()
    )
    if rgb_count != len(records) or id_count != len(records):
        raise RuntimeError(
            f"{destination}: count mismatch rgb={rgb_count} id={id_count} expected={len(records)}"
        )
    return {
        "rgb_files": rgb_count,
        "instance_files": id_count,
        "sampled_validation_indices": sample_indices,
        "output_size": [size, size],
        "rgb_dtype": "uint8",
        "instance_dtype": "uint16",
    }


def convert_scene(job: dict[str, object]) -> dict[str, object]:
    cv2.setNumThreads(1)
    source = Path(str(job["source"]))
    output_root = Path(str(job["output_root"]))
    destination = output_root / str(job["scene"])
    size = int(job["size"])
    fov = float(job["fov"])
    yaw = float(job["yaw"])
    records = load_records(source)
    expected_meta = {
        "schema": "ase-pano2perspective-rgb-instance-v1",
        "dataset": job["dataset"],
        "dataset_root": job["dataset_root"],
        "source": str(source),
        "scene": job["scene"],
        "source_camera_model": "equirectangular",
        "size": size,
        "fov_degrees": fov,
        "yaw_degrees": yaw,
        "frames": len(records),
        "modalities": ["rgb", "instance"],
        "rgb_interpolation": "bilinear",
        "instance_interpolation": "nearest",
    }
    manifest_path = destination / "conversion.json"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key, value in expected_meta.items():
            if existing.get(key) != value:
                raise RuntimeError(f"refusing incompatible existing output: {destination}")
        validation = validate_scene(source, destination, records, size)
        return {**expected_meta, **validation, "status": "already_complete"}
    if destination.exists():
        raise FileExistsError(f"refusing unrecognized existing output: {destination}")

    staging_root = output_root / ".staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f"{job['scene']}.", dir=staging_root))
    try:
        mapping = None
        source_shape = None
        for record in records:
            rgb_name = Path(record["rgb"]).name
            instance_name = Path(record["instance"]).name
            if rgb_name != record["rgb"] or instance_name != record["instance"]:
                raise ValueError(f"nested or unsafe frame name in {source}")
            rgb = cv2.imread(str(source / rgb_name), cv2.IMREAD_COLOR)
            ids = cv2.imread(str(source / instance_name), cv2.IMREAD_UNCHANGED)
            if rgb is None or ids is None:
                raise RuntimeError(f"failed to read {source / rgb_name} or {source / instance_name}")
            if ids.ndim == 3:
                if not np.array_equal(ids[..., 0], ids[..., -1]):
                    raise RuntimeError(f"multi-channel instance map differs by channel: {source / instance_name}")
                ids = ids[..., 0]
            if ids.dtype != np.uint16:
                raise RuntimeError(f"expected uint16 instance map, got {ids.dtype}: {source / instance_name}")
            if source_shape is None:
                source_shape = list(rgb.shape[:2])
                mapping = perspective_map(*rgb.shape[:2], size=size, fov=fov, yaw=yaw)
            elif list(rgb.shape[:2]) != source_shape:
                raise RuntimeError(f"mixed panorama sizes in {source}")
            image, mask = project(rgb, ids, mapping)
            if not cv2.imwrite(
                str(staging / rgb_name), image, [cv2.IMWRITE_PNG_COMPRESSION, 3]
            ):
                raise RuntimeError(f"failed to write {staging / rgb_name}")
            if not cv2.imwrite(
                str(staging / instance_name), mask, [cv2.IMWRITE_PNG_COMPRESSION, 3]
            ):
                raise RuntimeError(f"failed to write {staging / instance_name}")
        id_to_obj = source / "id_to_obj.json"
        if id_to_obj.is_file():
            shutil.copy2(id_to_obj, staging / "id_to_obj.json")
        meta = {
            **expected_meta,
            "source_image_size": [source_shape[1], source_shape[0]],
            "created_unix": time.time(),
        }
        atomic_json(staging / "conversion.json", meta)
        validation = validate_scene(source, staging, records, size)
        atomic_json(staging / "validation.json", validation)
        os.replace(staging, destination)
        return {**meta, **validation, "status": "converted"}
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def write_rgb_preview(output_root: Path, results: list[dict], path: Path) -> None:
    thumb_size = 256
    label_height = 42
    columns = min(5, len(results))
    rows = math.ceil(len(results) / columns)
    sheet = np.full(
        (rows * (thumb_size + label_height), columns * thumb_size, 3),
        24,
        dtype=np.uint8,
    )
    for index, result in enumerate(results):
        records = load_records(Path(result["source"]))
        record = records[len(records) // 2]
        image = cv2.imread(
            str(output_root / result["scene"] / Path(record["rgb"]).name),
            cv2.IMREAD_COLOR,
        )
        if image is None:
            raise RuntimeError(f"failed to load preview frame for {result['scene']}")
        image = cv2.resize(image, (thumb_size, thumb_size), interpolation=cv2.INTER_AREA)
        row, column = divmod(index, columns)
        y = row * (thumb_size + label_height)
        x = column * thumb_size
        sheet[y : y + thumb_size, x : x + thumb_size] = image
        dataset = "Random20K" if str(result["dataset"]).startswith("Random20K") else "Rest80K"
        cv2.putText(
            sheet,
            dataset,
            (x + 5, y + thumb_size + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            sheet,
            str(result["scene"])[:28],
            (x + 5, y + thumb_size + 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
    if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise RuntimeError(f"failed to write preview: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", type=parse_source, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--pilot-per-source", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--fov", type=float, default=80.0)
    parser.add_argument("--yaw", type=float, default=0.0)
    args = parser.parse_args()
    if args.pilot_per_source < 0 or args.workers < 1 or args.size < 1:
        raise ValueError("pilot-per-source must be nonnegative; workers and size must be positive")

    self_test()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, root in args.source:
        rows.extend(completed_scenes(label, root, args.pilot_per_source))
    destinations: dict[str, str] = {}
    for row in rows:
        prior = destinations.setdefault(row["scene"], row["source"])
        if prior != row["source"]:
            raise RuntimeError(
                f"scene name collision for {row['scene']}: {prior} versus {row['source']}"
            )
        row.update(
            output_root=str(output_root),
            size=args.size,
            fov=args.fov,
            yaw=args.yaw,
        )
    manifest_dir = output_root / "_manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    run_name = (
        f"pilot_{len(rows)}" if args.pilot_per_source else f"full_{int(time.time())}"
    )
    atomic_json(
        manifest_dir / f"{run_name}.selected.json",
        {
            "schema": "ase-pano2perspective-selection-v1",
            "parameters": {
                "size": args.size,
                "fov_degrees": args.fov,
                "yaw_degrees": args.yaw,
                "workers": args.workers,
                "pilot_per_source": args.pilot_per_source,
            },
            "scenes": rows,
        },
    )

    results = []
    context = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        futures = {pool.submit(convert_scene, row): row for row in rows}
        for completed, future in enumerate(as_completed(futures), 1):
            row = futures[future]
            result = future.result()
            results.append(result)
            print(
                f"[convert] {completed}/{len(rows)} {row['dataset']} {row['scene']} "
                f"frames={result['frames']} status={result['status']}",
                flush=True,
            )
    results.sort(key=lambda row: (str(row["dataset"]), str(row["scene"])))
    preview_path = manifest_dir / f"{run_name}.rgb_preview.jpg"
    write_rgb_preview(output_root, results, preview_path)
    summary = {
        "schema": "ase-pano2perspective-run-v1",
        "status": "passed",
        "output_root": str(output_root),
        "scenes": len(results),
        "frames": sum(int(row["frames"]) for row in results),
        "rgb_files": sum(int(row["rgb_files"]) for row in results),
        "instance_files": sum(int(row["instance_files"]) for row in results),
        "rgb_preview": str(preview_path),
        "by_dataset": {
            label: {
                "scenes": sum(row["dataset"] == label for row in results),
                "frames": sum(int(row["frames"]) for row in results if row["dataset"] == label),
            }
            for label, _ in args.source
        },
        "results": results,
        "completed_unix": time.time(),
    }
    atomic_json(manifest_dir / f"{run_name}.summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
