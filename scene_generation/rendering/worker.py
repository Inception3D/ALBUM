from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

from common import atomic_json, queue_bucket
from frame_sampling import renderer_frame_arguments, validator_frame_arguments
from input_guard import infrastructure_error, pause_shared_queue, require_job_inputs
from stop_control import stop_requested


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--blender", type=Path, required=True)
    parser.add_argument("--renderer", type=Path, required=True)
    parser.add_argument("--validator", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True, help="physical nvidia-smi GPU index")
    parser.add_argument('--slot', type=int, default=0, help='Independent worker slot on the same GPU')
    parser.add_argument('--threads', type=int, default=8, help='Blender CPU threads per process')
    parser.add_argument(
        "--compute-device", choices=("cuda", "optix"), default="cuda",
        help="Cycles backend used on this worker's GPU",
    )
    parser.add_argument("--min-free-mib", type=int, default=10240)
    parser.add_argument("--max-utilization", type=int, default=100)
    parser.add_argument("--allow-shared-gpu", action="store_true",
                        help="Allow other compute processes while retaining the free-memory guard")
    parser.add_argument("--stop-generation", type=int, default=2)
    parser.add_argument("--idle-confirm-seconds", type=float, default=5.0)
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--heartbeat-seconds", type=float, default=20.0)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument(
        "--max-fixed-assets", type=int,
        help="Only claim scenes at or below this instance count on memory-constrained shared GPUs.",
    )
    parser.add_argument("--stop-when-empty", action="store_true")
    return parser.parse_args()


def gpu_state(index: int) -> dict:
    result = subprocess.run(
        [
            "nvidia-smi", f"--id={index}",
            "--query-gpu=index,name,memory.total,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True, text=True, check=True, timeout=10,
    )
    values = [value.strip() for value in result.stdout.strip().split(",")]
    if len(values) != 5:
        raise RuntimeError(f"unexpected nvidia-smi output: {result.stdout!r}")
    apps = subprocess.run(
        ["nvidia-smi", f"--id={index}", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=10,
    )
    return {
        "index": int(values[0]), "name": values[1], "total_mib": int(values[2]),
        "free_mib": int(values[3]), "utilization": int(values[4]),
        "compute_apps": apps.stdout.strip(),
    }


def is_idle(state: dict, args: argparse.Namespace) -> bool:
    return (args.allow_shared_gpu or not state["compute_apps"]) and state["free_mib"] >= args.min_free_mib and state["utilization"] <= args.max_utilization


def confirmed_idle(args: argparse.Namespace) -> tuple[bool, dict]:
    first = gpu_state(args.gpu)
    if not is_idle(first, args):
        return False, first
    if args.idle_confirm_seconds > 0:
        time.sleep(args.idle_confirm_seconds)
    second = gpu_state(args.gpu)
    return is_idle(second, args), second


def job_paths(
    queue: Path,
    owner: str,
    offset: int,
    max_fixed_assets: int | None = None,
    resource_key: str | None = None,
):
    for delta in range(256):
        bucket = f"{(offset + delta) % 256:02x}"
        pending = queue / "pending" / bucket
        try:
            names = sorted(path.name for path in pending.iterdir() if path.suffix == ".json")
        except FileNotFoundError:
            continue
        for name in names:
            source = pending / name
            if max_fixed_assets is not None or resource_key is not None:
                try:
                    candidate = json.loads(source.read_text(encoding="utf-8"))
                except FileNotFoundError:
                    continue
                except Exception:
                    candidate = {}
                if (
                    max_fixed_assets is not None
                    and int(candidate.get("expected_fixed_assets", 10**9)) > max_fixed_assets
                ):
                    continue
                if (
                    resource_key is not None
                    and resource_key in candidate.get("resource_avoid_workers", {})
                ):
                    continue
            claimed = queue / "claimed" / bucket / name
            try:
                os.replace(source, claimed)
            except FileNotFoundError:
                continue
            except OSError:
                raise
            try:
                job = json.loads(claimed.read_text(encoding="utf-8"))
                job["claim"] = {"owner": owner, "claimed_unix": time.time()}
                atomic_json(claimed, job)
                return claimed, job
            except OSError:
                if not source.exists():
                    os.replace(claimed, source)
                raise
            except Exception:
                failed = queue / "failed" / bucket / name
                os.replace(claimed, failed)
                raise
    return None, None


def move_job(path: Path, queue: Path, state: str, job: dict) -> Path:
    destination = queue / state / queue_bucket(job["job_id"]) / f"{job['job_id']}.json"
    atomic_json(path, job)
    os.replace(path, destination)
    return destination


def run_with_heartbeat(command: list[str], environment: dict, log_path: Path,
                       claim_path: Path, heartbeat_seconds: float) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
        while True:
            try:
                return process.wait(timeout=heartbeat_seconds)
            except subprocess.TimeoutExpired:
                try:
                    os.utime(claim_path, None)
                except FileNotFoundError:
                    process.terminate()
                    return 99


def recoverable_move(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination = destination.with_name(f"{destination.name}.{int(time.time())}")
    os.replace(source, destination)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def process_job(args: argparse.Namespace, claim_path: Path, job: dict, owner: str) -> tuple[bool, dict]:
    started = time.time()
    job["attempts"] = int(job.get("attempts", 0)) + 1
    attempt = job["attempts"]
    identifier = job["job_id"]
    layout_path = Path(job["layout"])
    layout_sha256_before = sha256_file(layout_path)
    final_dir = Path(job["output"])
    staging = args.dataset_root / "_staging" / f"{identifier}.{owner}.attempt{attempt}"
    failed_output = args.dataset_root / "_failed_outputs" / f"{identifier}.{owner}.attempt{attempt}"
    if staging.exists():
        recoverable_move(staging, failed_output.with_name(f"{failed_output.name}.preexisting"))
    staging.mkdir(parents=True)
    log_path = args.dataset_root / "_logs" / "scenes" / queue_bucket(identifier) / f"{identifier}.attempt{attempt}.log"
    cache_key = hashlib.sha1(str(args.dataset_root).encode('utf-8')).hexdigest()[:12]
    local_log = Path('/home/huachen/.cache/ase_render_logs') / cache_key / owner / log_path.name
    settings = job["settings"]
    command = [
        str(args.blender), "--background", "--threads", str(args.threads),
        "--python-exit-code", "1", "--python", str(args.renderer), "--",
        "--scene-key", job["scene_key"], "--base-scene", job["base_scene"],
        "--base-blend", job["shell"], "--layout", job["layout"],
        "--scene-meta", job["scene_meta"], "--catalog", job["catalog"],
        "--out", str(staging), *renderer_frame_arguments(settings),
        "--resolution", str(settings["resolution"]), "--samples", str(settings["samples"]),
        "--projection", settings.get("projection", "perspective"),
        '--threads', str(args.threads),
        "--engine", settings["engine"], "--compute-device", args.compute_device, "--gpu-index", "0",
        "--lighting", settings["lighting"], "--exposure", str(settings["exposure"]),
        "--strict-materials", "--overwrite",
    ]
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    environment['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    environment['OMP_NUM_THREADS'] = str(args.threads)
    environment['OPENBLAS_NUM_THREADS'] = '1'
    image_map = args.dataset_root / '_runtime' / 'image_path_map.json'
    if image_map.is_file():
        environment['ASE_IMAGE_PATH_MAP'] = str(image_map)
    asset_map = args.dataset_root / '_runtime' / 'asset_path_map.json'
    if asset_map.is_file():
        environment['ASE_ASSET_PATH_MAP'] = str(asset_map)
    environment['ASE_PROGRESS_INTERVAL'] = '16'
    environment["ASE_RENDER_HELPER_ROOT"] = str(args.renderer.parent)
    environment["PYTHONUNBUFFERED"] = "1"
    render_code = run_with_heartbeat(
        command, environment, local_log, claim_path, args.heartbeat_seconds,
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(local_log, log_path)
    result = {
        "owner": owner, "gpu": args.gpu, "compute_device": args.compute_device, "attempt": attempt,
        "render_returncode": render_code, "log": str(log_path),
        'local_render_log': str(local_log),
        "layout_sha256_before": layout_sha256_before,
    }
    if render_code != 0:
        result["error"] = f"Blender exited {render_code}"
        try:
            log_tail = local_log.read_text(encoding="utf-8", errors="replace")[-200_000:].lower()
        except OSError:
            log_tail = ""
        if "out of gpu memory" in log_tail or "cuda_error_out_of_memory" in log_tail:
            result["gpu_oom"] = True
            result["retry_without_penalty"] = True
        recoverable_move(staging, failed_output)
        result["failed_output"] = str(failed_output)
        result["elapsed_seconds"] = round(time.time() - started, 3)
        return False, result

    require_job_inputs(job)

    validator_command = [
        sys.executable, str(args.validator), str(staging),
        "--expected-frames", str(settings["frames"]),
        "--resolution", str(settings["resolution"]),
        "--projection", settings.get("projection", "perspective"),
        "--deep-id-frames", "5", "--allow-fewer-trajectory-frames",
        *validator_frame_arguments(job),
    ]
    validation = subprocess.run(
        validator_command, capture_output=True, text=True, check=False,
        env={**os.environ, "PYTHONPATH": str(args.validator.parent)},
    )
    validation_log = log_path.with_suffix(".validation.log")
    validation_log.write_text(validation.stdout + validation.stderr, encoding="utf-8")
    result["validation_returncode"] = validation.returncode
    result["validation_log"] = str(validation_log)
    if validation.returncode != 0:
        result["error"] = f"validation exited {validation.returncode}"
        recoverable_move(staging, failed_output)
        result["failed_output"] = str(failed_output)
        result["elapsed_seconds"] = round(time.time() - started, 3)
        return False, result

    rendered_layout = staging / "scene_layout.json"
    layout_sha256_after = sha256_file(layout_path)
    rendered_layout_sha256 = sha256_file(rendered_layout)
    result.update({
        "layout_sha256_after": layout_sha256_after,
        "rendered_layout_sha256": rendered_layout_sha256,
    })
    if rendered_layout_sha256 != layout_sha256_after:
        result.update({
            "error": "source layout changed while the scene was rendering",
            "retry_without_penalty": True,
        })
        recoverable_move(
            staging,
            args.dataset_root / "_interrupted_outputs"
            / f"{identifier}.{owner}.attempt{attempt}.stale_layout",
        )
        result["elapsed_seconds"] = round(time.time() - started, 3)
        return False, result

    if final_dir.exists():
        raise FileExistsError('Refusing to replace an existing published scene: ' + str(final_dir))
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        done_doc = json.loads((staging / ".done.json").read_text(encoding="utf-8"))
    except Exception:
        done_doc = {}
    os.replace(staging, final_dir)
    result.update({
        "status": "complete", "output": str(final_dir),
        "rendered_frames": done_doc.get("frames"),
        "rendered_instances": done_doc.get("instances"),
        "elapsed_seconds": round(time.time() - started, 3),
        "completed_unix": time.time(),
    })
    return True, result


def main() -> None:
    args = arguments()
    if args.slot < 0 or args.threads < 1:
        raise ValueError('slot must be nonnegative and threads must be positive')
    if args.max_fixed_assets is not None and args.max_fixed_assets < 1:
        raise ValueError('max-fixed-assets must be positive')
    args.dataset_root = args.dataset_root.resolve()
    args.blender = args.blender.resolve()
    args.renderer = args.renderer.resolve()
    args.validator = args.validator.resolve()
    for path in (args.blender, args.renderer, args.validator):
        if not path.is_file():
            raise FileNotFoundError(path)
    queue = args.dataset_root / "_queue"
    hostname = socket.gethostname().split(".")[0]
    owner = f"{hostname}.gpu{args.gpu}.slot{args.slot}.pid{os.getpid()}"
    lock_key = hashlib.sha1(str(args.dataset_root).encode("utf-8")).hexdigest()[:12]
    suffix = '' if args.slot == 0 else f'_slot{args.slot}'
    lock_path = Path(f"/tmp/ase_render_{lock_key}_gpu{args.gpu}{suffix}.lock")
    lock = lock_path.open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another worker already owns GPU {args.gpu}: {lock_path}")
    lock.write(f"{owner}\n")
    lock.flush()
    print(f"[worker] owner={owner} dataset={args.dataset_root}", flush=True)
    rng = random.Random(f"{owner}:{args.dataset_root}")
    empty_scans = 0
    while not stop_requested(args.dataset_root):
        try:
            idle, state = confirmed_idle(args)
        except Exception as error:
            print(f"[gpu] query failed: {error}", flush=True)
            time.sleep(args.poll_seconds)
            continue
        if not idle:
            print(
                f"[gpu] waiting gpu={args.gpu} free={state['free_mib']}MiB "
                f"util={state['utilization']}%",
                flush=True,
            )
            time.sleep(args.poll_seconds)
            continue
        if stop_requested(args.dataset_root):
            return
        try:
            resource_key = f"{hostname}.gpu{args.gpu}"
            claim_path, job = job_paths(
                queue,
                owner,
                rng.randrange(256),
                max_fixed_assets=args.max_fixed_assets,
                resource_key=resource_key,
            )
        except OSError as error:
            pause_shared_queue(args.dataset_root, owner, error, 'claim_job')
            return
        if job is None:
            empty_scans += 1
            if args.stop_when_empty or empty_scans >= 3:
                print("[worker] queue empty; exiting", flush=True)
                return
            time.sleep(args.poll_seconds)
            continue
        empty_scans = 0
        if args.max_fixed_assets is not None and int(job.get("expected_fixed_assets", 10**9)) > args.max_fixed_assets:
            job.pop("claim", None)
            destination = move_job(claim_path, queue, "pending", job)
            print(
                f"[memory-tier-skip] scene={job['scene_key']} assets={job.get('expected_fixed_assets')} "
                f"limit={args.max_fixed_assets} record={destination}",
                flush=True,
            )
            time.sleep(0.5)
            continue
        if resource_key in job.get("resource_avoid_workers", {}):
            job.pop("claim", None)
            destination = move_job(claim_path, queue, "pending", job)
            print(f"[worker-resource-skip] scene={job['scene_key']} record={destination}", flush=True)
            time.sleep(0.5)
            continue
        print(
            f"[claim] job={job['job_id']} scene={job['scene_key']} "
            f"gpu={args.gpu} attempt={int(job.get('attempts', 0)) + 1}",
            flush=True,
        )
        attempts_before = int(job.get('attempts', 0))
        infrastructure_pause = False
        try:
            require_job_inputs(job)
            success, result = process_job(args, claim_path, job, owner)
        except Exception as error:
            success = False
            result = {
                "owner": owner, "gpu": args.gpu,
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
            if infrastructure_error(error):
                infrastructure_pause = True
                result['infrastructure_pause'] = pause_shared_queue(
                    args.dataset_root, owner, error, job['scene_key'])
                result['retry_without_penalty'] = True
        if result.get("validation_returncode", 0) != 0:
            infrastructure_pause = True
            result["infrastructure_pause"] = pause_shared_queue(
                args.dataset_root, owner,
                RuntimeError("Scene validation failed; inspect " + result["validation_log"]),
                job["scene_key"],
            )
            result["retry_without_penalty"] = True
        job["result"] = result
        if result.get("gpu_oom"):
            job.setdefault("resource_avoid_workers", {})[resource_key] = {
                "reason": "gpu_oom", "gpu": args.gpu, "unix": time.time(),
            }
        if infrastructure_pause:
            job['attempts'] = attempts_before
            job['last_failure'] = result
            job.pop('claim', None)
            try:
                destination = move_job(claim_path, queue, 'pending', job)
                print(f"[paused] scene={job['scene_key']} record={destination}", flush=True)
            except OSError as error:
                pause_shared_queue(args.dataset_root, owner, error, 'preserve_claim')
            return
        if success:
            destination = move_job(claim_path, queue, "done", job)
            print(
                f"[complete] scene={job['scene_key']} elapsed={result['elapsed_seconds']}s "
                f"record={destination}",
                flush=True,
            )
        elif (
            result.get("retry_without_penalty")
            or int(job.get("attempts", 0)) < args.max_attempts
        ):
            if result.get("retry_without_penalty"):
                job["attempts"] = max(0, int(job.get("attempts", 0)) - 1)
            job["last_failure"] = result
            job.pop("claim", None)
            destination = move_job(claim_path, queue, "pending", job)
            print(f"[retry] scene={job['scene_key']} error={result.get('error')} record={destination}", flush=True)
        else:
            destination = move_job(claim_path, queue, "failed", job)
            print(f"[failed] scene={job['scene_key']} error={result.get('error')} record={destination}", flush=True)


if __name__ == "__main__":
    main()
