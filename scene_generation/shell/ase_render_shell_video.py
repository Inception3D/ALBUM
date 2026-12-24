import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from fractions import Fraction

import bpy
from mathutils import Matrix


ROOT = Path(__file__).resolve().parent
CV2BL = Matrix.Diagonal((1.0, -1.0, -1.0, 1.0))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--shells", type=Path, default=ROOT / "shells")
    parser.add_argument("--wai-root", type=Path,
                        default=Path("/home/share/public_nas/Dataset/mapanything/wai_data/ase"))
    parser.add_argument("--raw-root", type=Path, default=ROOT / "train")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--res", type=int, default=512, help="Output width; keep input aspect ratio")
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--compute-device", choices=("cuda", "optix", "cpu"), default="cuda")
    parser.add_argument("--fps", type=float, help="Optional playback FPS override; default is CSV cadence")
    parser.add_argument("--start-frame", type=int, default=1, help="First animation frame, inclusive")
    parser.add_argument("--end-frame", type=int, help="Last animation frame, inclusive; default is full path")
    parser.add_argument("--frame-step", type=int, default=1,
                        help="Render every Nth source pose; default playback FPS is source FPS / N")
    parser.add_argument("--hdri-visibility", choices=("original", "full"), default="original",
                        help="full restores the shell's lighting HDRI for camera, transmission and reflections")
    parser.add_argument("--no-save-blend", action="store_true")
    parser.add_argument("--mode", choices=("animation-video", "multi-frame"),
                        default="animation-video",
                        help="multi-frame is a comparison: one load, repeated still renders, then encode")
    parser.add_argument("--no-persistent-data", action="store_true",
                        help="Only for timing comparisons; default keeps Cycles scene data cached")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = parser.parse_args(argv)
    if args.res < 16 or args.res % 2 or args.samples < 1:
        parser.error("--res must be even and >= 16; --samples must be positive")
    if args.fps is not None and (not math.isfinite(args.fps) or args.fps <= 0):
        parser.error("--fps must be finite and positive")
    if args.frame_step < 1:
        parser.error("--frame-step must be positive")
    return args


def trajectory_timing(frames, csv_path, override_fps=None):
    with csv_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    timestamps = [int(row["tracking_timestamp_us"]) for row in rows]
    indices = []
    for frame in frames:
        match = re.fullmatch(r"rgb_(\d+)", frame["frame_name"])
        if not match:
            raise ValueError(f"Cannot match pose to CSV: {frame['frame_name']}")
        indices.append(int(match.group(1)))
    if not indices or indices[-1] >= len(timestamps) or any(i < 0 for i in indices):
        raise ValueError("Camera frame indices are outside trajectory.csv")
    times = [timestamps[i] for i in indices]
    steps = [b - a for a, b in zip(times, times[1:])]
    if not steps or min(steps) <= 0:
        raise ValueError("Need at least two poses with increasing timestamps")
    interval = statistics.median(steps)
    if max(abs(dt - interval) for dt in steps) > 1:
        raise ValueError("Nonuniform trajectory cadence: resample by timestamps before CFR animation")
    source_fps = 1_000_000.0 / interval
    return times, source_fps, override_fps or source_fps


def configure_device(scene, requested):
    if requested == "cpu":
        scene.cycles.device = "CPU"
        return ["CPU"]
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = requested.upper()
    prefs.get_devices()
    enabled = []
    for device in prefs.devices:
        device.use = device.type == requested.upper()
        if device.use:
            enabled.append(device.name)
    if not enabled:
        raise RuntimeError(f"No {requested} devices available (CUDA_VISIBLE_DEVICES={os.getenv('CUDA_VISIBLE_DEVICES')})")
    scene.cycles.device = "GPU"
    return enabled


def restore_hdri_visibility(scene):
    if scene.world is None or not scene.world.use_nodes:
        raise ValueError("--hdri-visibility full requires an HDRI node-based World")
    tree = scene.world.node_tree
    environment = tree.nodes.get("HDRI_Lighting")
    background = tree.nodes.get("Background")
    if environment is None or environment.image is None or background is None:
        raise ValueError("This shell has no recognized HDRI lighting branch")
    if not any(link.from_node == environment for link in background.inputs["Color"].links):
        raise ValueError("HDRI_Lighting is not connected to the lighting Background")
    image_path = Path(bpy.path.abspath(environment.image.filepath)).resolve()
    if not image_path.is_file() and not environment.image.packed_file:
        raise FileNotFoundError(image_path)
    output = next((node for node in tree.nodes
                   if node.type == "OUTPUT_WORLD" and node.is_active_output), None)
    if output is None:
        raise ValueError("World has no active output")
    for link in list(output.inputs["Surface"].links):
        tree.links.remove(link)
    tree.links.new(background.outputs["Background"], output.inputs["Surface"])
    scene["ase_hdri_visibility"] = "full"
    scene["ase_hdri_background_mode"] = "hdri"
    scene["ase_hdri_background_strength"] = background.inputs["Strength"].default_value
    scene["ase_exterior_mode"] = "hdri-full:" + str(scene.get("ase_hdri_name", environment.image.name))
    return str(image_path)


def bake_camera(scene, meta):
    if meta.get("camera_convention") != "opencv" or meta.get("camera_model") != "PINHOLE":
        raise ValueError("Expected calibrated OpenCV pinhole camera poses")
    data = bpy.data.cameras.new("ASE_Trajectory_Camera")
    data.type = "PERSP"
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = 36.0
    width, height = meta["w"], meta["h"]
    aspect = meta["fl_x"] / meta["fl_y"]
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = aspect
    data.lens = meta["fl_x"] * data.sensor_width / width
    data.shift_x = -(meta["cx"] - (width - 1) / 2) / width
    data.shift_y = (meta["cy"] - (height - 1) / 2) * aspect / width
    data.clip_start = 0.01
    data.clip_end = 1000.0
    data.dof.use_dof = False
    camera = bpy.data.objects.new("ASE_Trajectory_Camera", data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.rotation_mode = "QUATERNION"
    previous = None
    targets = []
    for number, frame in enumerate(meta["frames"], 1):
        target = Matrix(frame["transform_matrix"]) @ CV2BL
        location, rotation, scale = target.decompose()
        if max(abs(x - 1.0) for x in scale) > 1e-4:
            raise ValueError(f"Pose {number} is not a rigid camera transform")
        if previous is not None and rotation.dot(previous) < 0:
            rotation.negate()
        camera.location = location
        camera.rotation_quaternion = rotation
        camera.keyframe_insert(data_path="location", frame=number, group="Trajectory")
        camera.keyframe_insert(data_path="rotation_quaternion", frame=number, group="Trajectory")
        previous = rotation.copy()
        targets.append(target)

    action = camera.animation_data.action
    if hasattr(action, "layers") and len(action.layers):
        curves = []
        for layer in action.layers:
            for strip in layer.strips:
                bag = strip.channelbag(camera.animation_data.action_slot)
                if bag:
                    curves.extend(bag.fcurves)
    else:
        curves = list(action.fcurves)
    for curve in curves:
        for key in curve.keyframe_points:
            key.interpolation = "LINEAR"

    max_error = 0.0
    for number, target in enumerate(targets, 1):
        scene.frame_set(number)
        actual = camera.matrix_world
        error = max(abs(actual[r][c] - target[r][c]) for r in range(4) for c in range(4))
        max_error = max(max_error, error)
    if max_error > 1e-4:
        raise RuntimeError(f"Baked camera differs from source trajectory: {max_error}")
    camera["ase_pose_source"] = "scene_meta.json (calibrated RGB camera, OpenCV -> Blender)"
    camera["ase_pose_max_abs_error"] = max_error
    return camera, max_error


def main():
    args = parse_args()
    started = time.perf_counter()
    output = args.out.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    video = output / "trajectory.mp4"
    if video.exists() or (output / "render_summary.json").exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    shell = (args.shells / args.scene / "shell.blend").resolve()
    meta_path = (args.wai_root / args.scene / "scene_meta.json").resolve()
    csv_path = (args.raw_root / args.scene / "trajectory.csv").resolve()
    with meta_path.open() as handle:
        meta = json.load(handle)
    times, source_fps, fps = trajectory_timing(meta["frames"], csv_path, args.fps)
    count = len(meta["frames"])
    last = args.end_frame or count
    if not 1 <= args.start_frame <= last <= count:
        raise ValueError(f"Frame range must lie in 1..{count}")
    selected_indices = list(range(args.start_frame - 1, last, args.frame_step))
    animation_meta = meta
    if args.frame_step > 1:
        animation_meta = dict(meta, frames=[meta["frames"][i] for i in selected_indices])
        if args.fps is None:
            fps = source_fps / args.frame_step

    bpy.ops.wm.open_mainfile(filepath=str(shell), load_ui=False)
    scene = bpy.context.scene
    source_hdri_visibility = scene.get("ase_hdri_visibility")
    if args.hdri_visibility == "full":
        restore_hdri_visibility(scene)
    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x = args.res
    scene.render.resolution_y = 2 * round(args.res * meta["h"] / meta["w"] / 2)
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.use_sequencer = False
    scene.render.use_persistent_data = not args.no_persistent_data
    scene.render.use_motion_blur = False
    devices = configure_device(scene, args.compute_device)
    camera, pose_error = bake_camera(scene, animation_meta)
    fraction = Fraction(fps).limit_denominator(1001)
    scene.render.fps = fraction.numerator
    scene.render.fps_base = float(fraction.denominator)
    scene.frame_start = args.start_frame if args.frame_step == 1 else 1
    scene.frame_end = last if args.frame_step == 1 else len(selected_indices)
    scene.frame_step = 1
    scene.frame_set(scene.frame_start)
    if hasattr(scene.render.image_settings, "media_type"):
        scene.render.image_settings.media_type = "VIDEO" if args.mode == "animation-video" else "IMAGE"
    scene.render.image_settings.file_format = "FFMPEG" if args.mode == "animation-video" else "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 15
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    scene.render.ffmpeg.audio_codec = "NONE"
    scene.render.use_file_extension = True
    scene.render.filepath = str(video)
    scene["ase_animation_source"] = str(meta_path)
    scene["ase_trajectory_csv"] = str(csv_path)
    scene["ase_trajectory_source_fps"] = source_fps
    scene["ase_animation_render_mode"] = args.mode

    summary = {
        "scene": args.scene, "source_shell": str(shell), "source_meta": str(meta_path),
        "source_trajectory": str(csv_path), "source_fps": source_fps, "playback_fps": fps,
        "trajectory_poses": count, "render_range": [scene.frame_start, scene.frame_end],
        "source_frame_range": [args.start_frame, last], "source_frame_step": args.frame_step,
        "render_frames": len(selected_indices),
        "duration_seconds": len(selected_indices) / fps,
        "resolution": [scene.render.resolution_x, scene.render.resolution_y],
        "samples": args.samples, "adaptive_sampling": scene.cycles.use_adaptive_sampling,
        "denoising": True, "engine": "CYCLES", "device": args.compute_device, "devices": devices,
        "persistent_data": scene.render.use_persistent_data, "blend_loads": 1,
        "mode": args.mode, "animation_render_calls": int(args.mode == "animation-video"),
        "still_render_calls": len(selected_indices) if args.mode == "multi-frame" else 0,
        "pose_max_abs_error": pose_error,
        "hdri": scene.get("ase_hdri_name"), "hdri_visibility": scene.get("ase_hdri_visibility"),
        "hdri_visibility_requested": args.hdri_visibility,
        "source_hdri_visibility": source_hdri_visibility,
        "hdri_strength": scene.get("ase_hdri_strength"),
        "hdri_rotation": scene.get("ase_hdri_rotation"),
        "hdri_background_mode": scene.get("ase_hdri_background_mode"),
        "exposure": scene.view_settings.exposure, "look": scene.view_settings.look,
    }
    if not args.no_save_blend:
        animation_file = output / "animation.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(animation_file), compress=True)
        summary["animation_blend"] = str(animation_file)
    if args.frame_step == 1:
        mapping = [{"animation_frame": i + 1, "source_frame": f["frame_name"],
                    "timestamp_us": times[i]} for i, f in enumerate(meta["frames"])]
    else:
        mapping = [{"animation_frame": number, "source_frame": meta["frames"][i]["frame_name"],
                    "source_animation_frame": i + 1, "timestamp_us": times[i]}
                   for number, i in enumerate(selected_indices, 1)]
    (output / "camera_frames.json").write_text(json.dumps(mapping, indent=2) + "\n")

    timings = []
    frame_start = [0.0]

    def before_frame(sc, *unused):
        frame_start[0] = time.perf_counter()

    def after_frame(sc, *unused):
        elapsed = time.perf_counter() - frame_start[0]
        timings.append({"frame": sc.frame_current, "render_seconds": elapsed})
        if len(timings) == 1 or len(timings) % 10 == 0 or sc.frame_current == sc.frame_end:
            print(f"[animation] {len(timings)}/{summary['render_frames']} "
                  f"frame={sc.frame_current} render={elapsed:.3f}s", flush=True)

    bpy.app.handlers.render_pre.append(before_frame)
    bpy.app.handlers.render_post.append(after_frame)
    render_started = time.perf_counter()
    print("[animation-start] " + json.dumps(summary), flush=True)
    try:
        if args.mode == "animation-video":
            bpy.ops.render.render(animation=True)
        else:
            frames_dir = output / "frames"
            frames_dir.mkdir()
            for frame in range(scene.frame_start, scene.frame_end + 1):
                scene.frame_set(frame)
                scene.render.filepath = str(frames_dir / f"frame_{frame:06d}.png")
                bpy.ops.render.render(write_still=True)
    finally:
        bpy.app.handlers.render_pre.remove(before_frame)
        bpy.app.handlers.render_post.remove(after_frame)
    summary["animation_seconds"] = time.perf_counter() - render_started
    summary["render_phase_seconds"] = summary["animation_seconds"]
    summary["separate_encoding_seconds"] = 0.0
    summary["completed_frames"] = len(timings)
    if len(timings) != summary["render_frames"]:
        raise RuntimeError(f"Animation incomplete: {len(timings)}/{summary['render_frames']}")
    if args.mode == "multi-frame":
        encode_started = time.perf_counter()
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-threads", "2",
            "-framerate", str(fps), "-start_number", str(scene.frame_start),
            "-i", str(output / "frames" / "frame_%06d.png"),
            "-frames:v", str(summary["render_frames"]), "-c:v", "libx264",
            "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p", "-threads", "2",
            "-movflags", "+faststart", str(video),
        ], check=True)
        summary["separate_encoding_seconds"] = time.perf_counter() - encode_started
    summary["render_and_encode_seconds"] = time.perf_counter() - render_started
    summary["total_seconds"] = time.perf_counter() - started
    if not video.exists():
        candidates = sorted(output.glob("trajectory*.mp4"))
        if len(candidates) != 1:
            raise RuntimeError(f"Cannot locate animation movie in {output}")
        candidates[0].rename(video)
    if video.stat().st_size == 0:
        raise RuntimeError("Empty animation movie")
    summary["video"] = str(video)
    summary["video_bytes"] = video.stat().st_size
    summary["first_frame_seconds"] = timings[0]["render_seconds"]
    summary["median_remaining_frame_seconds"] = (
        statistics.median(row["render_seconds"] for row in timings[1:]) if len(timings) > 1 else None)
    summary["frame_timings"] = timings
    (output / "render_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[animation-done] " + json.dumps({k: v for k, v in summary.items() if k != "frame_timings"}), flush=True)


if __name__ == "__main__":
    main()
