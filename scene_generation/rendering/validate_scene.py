from __future__ import annotations

import argparse
import ast
import json
import math
import re
import struct
import sys
import time
import zipfile
import zlib
from pathlib import Path
from typing import Any

from common import SCHEMA_VERSION, atomic_json
from normal_png import validate_values, CONTRACT as NORMAL_CONTRACT
from frame_sampling import positive_int, sampling_plan


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
RGB_PATTERN = re.compile(r"^r_(\d+)\.png$")
ID_PATTERN = re.compile(r"^r_(\d+)ID\.png$")
CAMERA_PATTERN = re.compile(r"^r_(\d+)\.npz$")
DEPTH_PATTERN = re.compile(r"^r_(\d+)Depth\.exr$")
EXR_MAGIC = b"\x76\x2f\x31\x01"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("scene_dir", type=Path)
    parser.add_argument("--expected-frames", type=positive_int)
    parser.add_argument('--frame-divisor', type=positive_int)
    parser.add_argument('--scene-meta', type=Path, help='Original trajectory metadata for independent frame selection validation.')
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--projection", choices=("perspective", "equirectangular"), default="perspective")
    parser.add_argument("--deep-id-frames", type=int, default=5)
    parser.add_argument("--allow-fewer-trajectory-frames", action="store_true")
    parser.add_argument("--no-update-done", action="store_true")
    return parser.parse_args()


def png_info(path: Path, decode: bool = False) -> dict[str, Any]:
    payload = path.read_bytes()
    if not payload.startswith(PNG_SIGNATURE):
        raise ValueError(f"invalid PNG signature: {path}")
    offset = len(PNG_SIGNATURE)
    ihdr = None
    idat = []
    while offset + 12 <= len(payload):
        length = struct.unpack(">I", payload[offset : offset + 4])[0]
        chunk_type = payload[offset + 4 : offset + 8]
        data = payload[offset + 8 : offset + 8 + length]
        offset += 12 + length
        if chunk_type == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", data)
        elif chunk_type == b"IDAT":
            idat.append(data)
        elif chunk_type == b"IEND":
            break
    if ihdr is None:
        raise ValueError(f"PNG has no IHDR: {path}")
    width, height, bit_depth, color_type, compression, filtering, interlace = ihdr
    info: dict[str, Any] = {
        "width": width,
        "height": height,
        "bit_depth": bit_depth,
        "color_type": color_type,
        "compression": compression,
        "filter": filtering,
        "interlace": interlace,
        "bytes": len(payload),
    }
    if not decode:
        return info
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color_type)
    if channels is None or bit_depth not in {8, 16} or interlace != 0:
        raise ValueError(f"unsupported PNG encoding for deep validation: {info}")
    bytes_per_sample = bit_depth // 8
    bytes_per_pixel = max(1, channels * bytes_per_sample)
    row_bytes = width * channels * bytes_per_sample
    raw = zlib.decompress(b"".join(idat))
    expected = height * (row_bytes + 1)
    if len(raw) != expected:
        raise ValueError(f"PNG decompressed size mismatch: {len(raw)} != {expected}")
    previous = bytearray(row_bytes)
    cursor = 0
    values: set[int] = set()
    minimum = None
    maximum = None
    for _ in range(height):
        filter_type = raw[cursor]
        cursor += 1
        row = bytearray(raw[cursor : cursor + row_bytes])
        cursor += row_bytes
        for index in range(row_bytes):
            left = row[index - bytes_per_pixel] if index >= bytes_per_pixel else 0
            up = previous[index]
            upper_left = previous[index - bytes_per_pixel] if index >= bytes_per_pixel else 0
            if filter_type == 1:
                predictor = left
            elif filter_type == 2:
                predictor = up
            elif filter_type == 3:
                predictor = (left + up) // 2
            elif filter_type == 4:
                p = left + up - upper_left
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - upper_left)
                predictor = left if pa <= pb and pa <= pc else (up if pb <= pc else upper_left)
            elif filter_type == 0:
                predictor = 0
            else:
                raise ValueError(f"unsupported PNG filter {filter_type}: {path}")
            row[index] = (row[index] + predictor) & 255
        previous = row
        if color_type == 0 and bit_depth == 16:
            row_values = (value[0] for value in struct.iter_unpack(">H", row))
        elif color_type == 0 and bit_depth == 8:
            row_values = iter(row)
        else:
            raise ValueError(f"deep instance validation requires grayscale PNG, got {info}")
        for value in row_values:
            values.add(value)
            minimum = value if minimum is None else min(minimum, value)
            maximum = value if maximum is None else max(maximum, value)
    info.update({"unique_values": sorted(values), "minimum": minimum, "maximum": maximum})
    return info


def parse_npy(payload: bytes) -> dict[str, Any]:
    if payload[:6] != b"\x93NUMPY":
        raise ValueError("invalid NPY signature")
    major, minor = payload[6], payload[7]
    if major == 1:
        header_length = struct.unpack("<H", payload[8:10])[0]
        start = 10
    elif major in {2, 3}:
        header_length = struct.unpack("<I", payload[8:12])[0]
        start = 12
    else:
        raise ValueError(f"unsupported NPY version {major}.{minor}")
    header = ast.literal_eval(payload[start : start + header_length].decode("latin1").strip())
    body = payload[start + header_length :]
    result = {
        "descr": header["descr"],
        "fortran_order": bool(header["fortran_order"]),
        "shape": tuple(header["shape"]),
        "bytes": len(body),
    }
    descr = header["descr"]
    if descr in {"<f4", "=f4", "|f4"}:
        values = struct.iter_unpack("<f", body)
    elif descr in {"<f8", "=f8", "|f8"}:
        values = struct.iter_unpack("<d", body)
    elif descr in {"<i4", "=i4", "|i4"}:
        values = struct.iter_unpack("<i", body)
    else:
        values = None
    if values is not None:
        finite = True
        count = 0
        decoded = []
        for value in values:
            count += 1
            finite = finite and math.isfinite(value[0])
            decoded.append(float(value[0]))
        result["finite"] = finite
        result["values"] = count
        if count <= 16:
            result["data"] = decoded
    return result


def npz_info(path: Path) -> dict[str, dict[str, Any]]:
    with zipfile.ZipFile(path) as archive:
        return {
            (name[:-4] if name.endswith(".npy") else name): parse_npy(archive.read(name))
            for name in archive.namelist()
            if name.endswith(".npy")
        }


def exr_info(path: Path) -> dict[str, Any]:
    payload = path.read_bytes()
    if len(payload) < 16 or payload[:4] != EXR_MAGIC:
        raise ValueError(f"invalid OpenEXR magic: {path}")
    version = struct.unpack("<I", payload[4:8])[0]
    offset = 8
    attributes: dict[str, tuple[str, bytes]] = {}

    def c_string(start: int) -> tuple[str, int]:
        end = payload.find(b"\x00", start)
        if end < 0:
            raise ValueError(f"unterminated OpenEXR header string: {path}")
        return payload[start:end].decode("ascii"), end + 1

    while offset < len(payload) and payload[offset] != 0:
        name, offset = c_string(offset)
        kind, offset = c_string(offset)
        if offset + 4 > len(payload):
            raise ValueError(f"truncated OpenEXR attribute: {path}")
        size = struct.unpack("<I", payload[offset:offset + 4])[0]
        offset += 4
        if offset + size > len(payload):
            raise ValueError(f"truncated OpenEXR attribute payload: {path}")
        attributes[name] = (kind, payload[offset:offset + size])
        offset += size
    if "dataWindow" not in attributes or attributes["dataWindow"][0] != "box2i":
        raise ValueError(f"OpenEXR lacks dataWindow: {path}")
    x_min, y_min, x_max, y_max = struct.unpack("<4i", attributes["dataWindow"][1])
    channels: dict[str, int] = {}
    channel_payload = attributes.get("channels", (None, b""))[1]
    cursor = 0
    while cursor < len(channel_payload) and channel_payload[cursor] != 0:
        end = channel_payload.find(b"\x00", cursor)
        if end < 0 or end + 17 > len(channel_payload):
            raise ValueError(f"invalid OpenEXR channel list: {path}")
        name = channel_payload[cursor:end].decode("ascii")
        pixel_type = struct.unpack("<i", channel_payload[end + 1:end + 5])[0]
        channels[name] = pixel_type
        cursor = end + 17
    compression = attributes.get("compression", (None, b""))[1]
    return {
        "width": x_max - x_min + 1,
        "height": y_max - y_min + 1,
        "channels": channels,
        "compression": compression[0] if compression else None,
        "version": version,
        "bytes": len(payload),
    }


def evenly_spaced(values: list[str], count: int) -> list[str]:
    if count <= 0 or not values:
        return []
    if len(values) <= count:
        return values
    if count == 1:
        return [values[len(values) // 2]]
    return [values[round(index * (len(values) - 1) / (count - 1))] for index in range(count)]


def validate(args: argparse.Namespace) -> dict[str, Any]:
    scene_dir = args.scene_dir.resolve()
    expected_size = (args.resolution, args.resolution // 2) if args.projection == "equirectangular" else (args.resolution, args.resolution)
    errors: list[str] = []
    warnings: list[str] = []
    required_json = [
        ".done.json", "direct_render_summary.json", "id_to_obj.json",
        "instance_manifest.json", "material_audit.json", "scene_layout.json",
    ]
    docs = {}
    for name in required_json:
        path = scene_dir / name
        if not path.is_file():
            errors.append(f"missing {name}")
            continue
        try:
            docs[name] = json.loads(path.read_text(encoding="utf-8"))
        except Exception as error:
            errors.append(f"invalid JSON {name}: {error}")

    rgb = {match.group(1): path for path in scene_dir.iterdir() if (match := RGB_PATTERN.match(path.name))}
    instance = {match.group(1): path for path in scene_dir.iterdir() if (match := ID_PATTERN.match(path.name))}
    cameras = {match.group(1): path for path in scene_dir.iterdir() if (match := CAMERA_PATTERN.match(path.name))}
    depths = {match.group(1): path for path in scene_dir.iterdir() if (match := DEPTH_PATTERN.match(path.name))}
    normals = {p.name[2:-10]: p for p in scene_dir.glob("r_*Normal.png")}
    frame_ids = sorted(rgb, key=int)
    if set(normals) != set(rgb): errors.append("Normal/RGB frame IDs differ")
    if docs.get("direct_render_summary.json", {}).get("normal") != NORMAL_CONTRACT: errors.append("Raw normal contract mismatch")
    if set(rgb) != set(instance) or set(rgb) != set(cameras) or set(rgb) != set(depths):
        errors.append(
            f"frame modality mismatch rgb={len(rgb)} instance={len(instance)} "
            f"depth={len(depths)} camera={len(cameras)}"
        )
    expected_frames = args.expected_frames
    sampling = docs.get('direct_render_summary.json', {}).get('frame_sampling', {})
    divisor = args.frame_divisor
    if divisor is None and expected_frames is None and sampling.get('mode') == 'sequence_fraction':
        divisor = int(sampling['divisor'])
    if divisor is not None:
        try:
            if args.scene_meta is not None:
                total_frames = len(json.loads(args.scene_meta.read_text(encoding='utf-8'))['frames'])
            else:
                total_frames = int(docs.get('direct_render_summary.json', {}).get('trajectory_frames', 0))
            plan, selected = sampling_plan(total_frames, {'mode': 'sequence_fraction', 'divisor': divisor})
            if expected_frames is not None and expected_frames != plan['frame_count']:
                errors.append('job frame count disagrees with original trajectory fraction')
            expected_frames = plan['frame_count']
            if frame_ids != [str(i) for i in selected]:
                errors.append('frame IDs do not match uniform trajectory-fraction sampling')
            summary = docs.get('direct_render_summary.json', {})
            if summary.get('uniform_source_indices') != selected or summary.get('frame_sampling') != plan:
                errors.append('render summary frame selection/policy mismatch')
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(f'invalid trajectory frame policy: {error}')
    if expected_frames is None:
        expected_frames = 150
    if len(rgb) != expected_frames:
        summary_frames = int(docs.get("direct_render_summary.json", {}).get("trajectory_frames", 0))
        permitted = divisor is None and args.allow_fewer_trajectory_frames and len(rgb) == min(expected_frames, summary_frames)
        if not permitted:
            errors.append(f"rendered frames {len(rgb)} != expected {expected_frames}")

    rgb_bytes = 0
    id_bytes = 0
    camera_bytes = 0
    depth_bytes = 0
    normal_bytes = 0
    deep_normal_ids = set(evenly_spaced(frame_ids, 3))
    for frame_id in frame_ids:
        try:
            info = png_info(normals[frame_id])
            normal_bytes += info['bytes']
            if (info['width'], info['height']) != expected_size or info['bit_depth'] != 8 or info['color_type'] != 2:
                errors.append(f'Normal frame {frame_id} invalid PNG header: {info}')
            if frame_id in deep_normal_ids: validate_values(normals[frame_id])
        except Exception as error:
            errors.append(f'Normal frame {frame_id}: {error}')
        try:
            info = png_info(rgb[frame_id])
            rgb_bytes += info["bytes"]
            if (info["width"], info["height"]) != expected_size:
                errors.append(f"RGB frame {frame_id} resolution {info['width']}x{info['height']}")
            if info["bit_depth"] != 8 or info["color_type"] not in {2, 6}:
                errors.append(f"RGB frame {frame_id} encoding {info}")
        except Exception as error:
            errors.append(f"RGB frame {frame_id}: {error}")
        try:
            info = png_info(instance[frame_id])
            id_bytes += info["bytes"]
            if (info["width"], info["height"]) != expected_size:
                errors.append(f"ID frame {frame_id} resolution {info['width']}x{info['height']}")
            if info["bit_depth"] != 16 or info["color_type"] != 0:
                errors.append(f"ID frame {frame_id} must be grayscale uint16, got {info}")
        except Exception as error:
            errors.append(f"ID frame {frame_id}: {error}")
        try:
            info = exr_info(depths[frame_id])
            depth_bytes += info["bytes"]
            if (info["width"], info["height"]) != expected_size:
                errors.append(
                    f"Depth frame {frame_id} resolution {info['width']}x{info['height']}"
                )
            if len(info["channels"]) != 1 or set(info["channels"].values()) != {1}:
                errors.append(
                    f"Depth frame {frame_id} must be single-channel float16 OpenEXR, got {info}"
                )
            if info["compression"] != 3:
                errors.append(f"Depth frame {frame_id} must use ZIP compression, got {info}")
        except Exception as error:
            errors.append(f"Depth frame {frame_id}: {error}")
        try:
            camera_bytes += cameras[frame_id].stat().st_size
            arrays = npz_info(cameras[frame_id])
            if arrays.get("transform_matrix", {}).get("shape") != (4, 4):
                errors.append(f"camera frame {frame_id} transform shape {arrays.get('transform_matrix')}")
            if arrays.get("camera_angle_x", {}).get("shape") not in {(), (1,)}:
                errors.append(f"camera frame {frame_id} angle shape {arrays.get('camera_angle_x')}")
            if not arrays.get("transform_matrix", {}).get("finite", False):
                errors.append(f"camera frame {frame_id} transform contains non-finite values")
            if args.projection == "equirectangular":
                if arrays.get("projection_code", {}).get("data") != [1]:
                    errors.append(f"camera frame {frame_id} is not equirectangular")
                if arrays.get("image_size", {}).get("data") != list(expected_size):
                    errors.append(f"camera frame {frame_id} has incorrect panorama dimensions")
        except Exception as error:
            errors.append(f"camera frame {frame_id}: {error}")

    mapping = docs.get("id_to_obj.json", {})
    valid_ids = {int(value) for value in mapping.values()} if isinstance(mapping, dict) else set()
    if valid_ids != set(range(1, len(valid_ids) + 1)):
        errors.append("id_to_obj IDs must be unique contiguous integers starting at one")
    instance_doc = docs.get("instance_manifest.json", {})
    manifest_rows = instance_doc.get("instances", []) if isinstance(instance_doc, dict) else []
    if len(manifest_rows) != len(valid_ids):
        errors.append(f"instance manifest count {len(manifest_rows)} != ID count {len(valid_ids)}")

    canonical_dir = scene_dir / "clean_canonical_instances"
    canonical = list(canonical_dir.glob("*.npz")) if canonical_dir.is_dir() else []
    if len(canonical) != len(valid_ids):
        errors.append(f"canonical transform count {len(canonical)} != ID count {len(valid_ids)}")
    layout_doc = docs.get("scene_layout.json", {})
    layout_instances = layout_doc.get("instances", {}) if isinstance(layout_doc, dict) else {}
    maximum_canonical_pose_error = 0.0
    for row in manifest_rows:
        relative = row.get("canonical_npz")
        path = scene_dir / relative if relative else canonical_dir / "__missing__.npz"
        try:
            arrays = npz_info(path)
            transform = arrays.get("transform_matrix", {})
            if transform.get("shape") != (4, 4) or not transform.get("finite", False):
                errors.append(f"invalid canonical transform {path.name}: {transform}")
                continue
            layout_id = str(row.get("layout_instance_id"))
            pose = layout_instances.get(layout_id, {}).get("render_pose")
            if not pose:
                errors.append(f"missing render_pose for canonical transform {path.name}")
                continue
            tx, ty, tz = (float(value) for value in pose["bottom_center"])
            sx, sy, sz = (float(value) for value in pose["scale_xyz"])
            yaw = float(pose["yaw"])
            cosine, sine = math.cos(yaw), math.sin(yaw)
            expected = [
                cosine * sx, -sine * sy, 0.0, tx,
                0.0, 0.0, sz, tz,
                -sine * sx, -cosine * sy, 0.0, -ty,
                0.0, 0.0, 0.0, 1.0,
            ]
            actual = transform.get("data", [])
            if len(actual) != 16:
                errors.append(f"canonical transform has no decodable matrix {path.name}")
                continue
            pose_error = max(abs(left - right) for left, right in zip(actual, expected))
            maximum_canonical_pose_error = max(maximum_canonical_pose_error, pose_error)
            if pose_error > 1e-5:
                errors.append(
                    f"canonical transform disagrees with render_pose {path.name}: "
                    f"max_error={pose_error:.8g}"
                )
        except Exception as error:
            errors.append(f"canonical transform {path.name}: {error}")

    deep_ids: set[int] = set()
    deep_frames = evenly_spaced(frame_ids, args.deep_id_frames)
    for frame_id in deep_frames:
        try:
            info = png_info(instance[frame_id], decode=True)
            values = set(info["unique_values"])
            deep_ids.update(values)
            unknown = values - valid_ids - {0}
            if unknown:
                errors.append(f"ID frame {frame_id} has unknown IDs {sorted(unknown)[:20]}")
        except Exception as error:
            errors.append(f"deep ID frame {frame_id}: {error}")
    if frame_ids and valid_ids and not (deep_ids - {0}):
        warnings.append("sampled instance maps contain background only")

    material_doc = docs.get("material_audit.json", {})
    failures = material_doc.get("failures", []) if isinstance(material_doc, dict) else []
    if failures:
        errors.append(f"material audit reports {len(failures)} failures")
    summary = docs.get("direct_render_summary.json", {})
    if summary and summary.get("rendered_frames") != len(rgb):
        errors.append(f"summary frame count {summary.get('rendered_frames')} != files {len(rgb)}")
    if summary and summary.get("fixed_assets") != len(valid_ids):
        errors.append(f"summary instance count {summary.get('fixed_assets')} != IDs {len(valid_ids)}")
    if summary:
        settings = summary.get("render_settings", {})
        expected_settings = {
            "engine": "CYCLES",
            "resolution": list(expected_size),
            "samples": 64,
            "denoising": True,
            "denoiser": "OPENIMAGEDENOISE",
            "denoising_use_gpu": False,
            "adaptive_sampling": True,
            "persistent_data": True,
            "view_transform": "AgX",
            "look": "AgX - Medium High Contrast",
            "depth_enabled": True,
            "depth_pass": "Cycles Z",
            "depth_units": "meters",
            "depth_encoding": "single-channel float16 OpenEXR with ZIP compression",
        }
        for key, expected in expected_settings.items():
            if settings.get(key) != expected:
                errors.append(f"render setting {key}={settings.get(key)!r} != {expected!r}")
        if args.projection == "equirectangular" and summary.get("camera_model") != "equirectangular":
            errors.append("Missing equirectangular camera model")
        if summary.get("depth_distance") != "radial_meters":
            errors.append("Depth must be ray distance in meters")
        if not settings.get("depth_window_policy"):
            errors.append("render setting depth_window_policy is missing")
        if abs(float(settings.get("adaptive_threshold", -1)) - 0.01) > 1e-6:
            errors.append("adaptive threshold is not 0.01")
        if abs(float(settings.get("exposure", 99)) - (-0.45)) > 1e-6:
            errors.append("V10 shell exposure is not -0.45")
        lighting = settings.get("lighting", {})
        if lighting.get("preset") != "natural_practical":
            errors.append("V10 natural_practical lighting was not active")
        if lighting.get("lighting_release") != "natural_practical_r2_20260907":
            errors.append("V10 lighting release marker is missing")
        if summary.get("shell_lighting_release") != "natural_practical_r2_20260907":
            errors.append("render summary does not identify the V10 shell release")
        conventions = summary.get("camera_conventions", {})
        if conventions.get("source_pose") != "opencv_c2w":
            errors.append("source camera convention is not OpenCV c2w")
        if conventions.get("saved_transform_matrix") != "opengl_c2w_blender_camera_x_right_y_up_z_back":
            errors.append("saved camera convention is not the frozen OpenGL c2w contract")

    result = {
        "schema": SCHEMA_VERSION,
        "scene_dir": str(scene_dir),
        "scene_key": summary.get("scene_key") if isinstance(summary, dict) else None,
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "frames": len(rgb),
        "instances": len(valid_ids),
        "max_canonical_pose_error": maximum_canonical_pose_error,
        "deep_checked_frame_ids": deep_frames,
        "deep_observed_instance_ids": sorted(deep_ids),
        "bytes": {
            "rgb": rgb_bytes,
            "instance": id_bytes,
            "depth": depth_bytes,
            "normal": normal_bytes,
            "camera": camera_bytes,
        },
        "validated_unix": time.time(),
    }
    atomic_json(scene_dir / "validation.json", result)
    done_path = scene_dir / ".done.json"
    if not args.no_update_done and done_path.is_file():
        done = docs.get(".done.json", {})
        done["valid"] = result["valid"]
        done["validation"] = "validation.json"
        done["validated_unix"] = result["validated_unix"]
        atomic_json(done_path, done)
    return result


def main() -> None:
    args = arguments()
    try:
        result = validate(args)
    except Exception as error:
        result = {
            "schema": SCHEMA_VERSION,
            "scene_dir": str(args.scene_dir.resolve()),
            "valid": False,
            "errors": [f"validator exception: {type(error).__name__}: {error}"],
            "warnings": [],
            "validated_unix": time.time(),
        }
        args.scene_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(args.scene_dir / "validation.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
