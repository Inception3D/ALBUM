from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from convert_ase_pano_to_perspective import atomic_json, convert_scene, self_test


SOURCE_PARENT = Path('/home/share/public_nas/Dataset/3D_scene/Internscenes_dataset')
SOURCES = (
    ('Random20K_restpano_20260911', SOURCE_PARENT / 'ASE_InternScenes_V25_V26Assets_ShellV10_S64_QuarterFrames_DepthEXR_Random20K_restpano_20260911'),
    ('Rest80K_pano_normal', SOURCE_PARENT / 'ASE_InternScenes_V25_V26Assets_ShellV10_S64_QuarterFrames_DepthEXR_Rest80K_pano_normal'),
)
DEFAULT_OUTPUT = Path('/home/share/Dataset/3D_scene/ASE_scene_Rest80k_pano2perspect/_fov70_256_pano')


def scene_rows(limit_per_source: int, output_root: Path, size: int, fov: float):
    seen = set()
    for label, root in SOURCES:
        queue = root / '_queue/done'
        if not queue.is_dir():
            raise FileNotFoundError(queue)
        count = 0
        for bucket in sorted(path for path in queue.iterdir() if path.is_dir()):
            for job_path in sorted(bucket.glob('*.json')):
                job = json.loads(job_path.read_text())
                source = Path(job.get('result', {}).get('output') or job['output'])
                if source.parent != root / 'rendering/ase':
                    raise ValueError(f'{job_path}: source outside expected release')
                if source.name in seen:
                    raise ValueError(f'duplicate scene name between source releases: {source.name}')
                done_path = source / '.done.json'
                if not done_path.is_file():
                    raise FileNotFoundError(done_path)
                done = json.loads(done_path.read_text())
                if done.get('valid') is not True or int(done.get('frames', 0)) <= 0:
                    raise ValueError(f'{done_path}: missing valid completed frames')
                seen.add(source.name)
                count += 1
                yield {
                    'dataset': label, 'dataset_root': str(root), 'scene': source.name,
                    'source': str(source), 'frames': int(done['frames']),
                    'output_root': str(output_root), 'size': size, 'fov': fov, 'yaw': 0.0,
                }
                if limit_per_source and count >= limit_per_source:
                    break
            if limit_per_source and count >= limit_per_source:
                break


def expected_source_counts() -> dict[str, int]:
    return {
        label: sum(1 for bucket in (root / '_queue/done').iterdir()
                   if bucket.is_dir() for _ in bucket.glob('*.json'))
        for label, root in SOURCES
    }


def existing_result(row: dict) -> dict | None:
    destination = Path(row['output_root']) / row['scene']
    metadata = destination / 'conversion.json'
    validation = destination / 'validation.json'
    if not destination.exists():
        return None
    if not metadata.is_file() or not validation.is_file():
        raise FileExistsError(f'unrecognized existing output: {destination}')
    info = json.loads(metadata.read_text())
    checked = json.loads(validation.read_text())
    expected = {
        'dataset': row['dataset'], 'source': row['source'], 'size': row['size'],
        'fov_degrees': row['fov'], 'yaw_degrees': 0.0, 'frames': row['frames'],
    }
    if any(info.get(key) != value for key, value in expected.items()):
        raise ValueError(f'incompatible existing output: {destination}')
    if checked.get('rgb_files') != row['frames'] or checked.get('instance_files') != row['frames']:
        raise ValueError(f'incomplete existing output: {destination}')
    return {'status': 'already_complete', 'frames': row['frames'],
            'rgb_files': row['frames'], 'instance_files': row['frames']}


def convert_or_skip(row: dict) -> dict:
    prior = existing_result(row)
    return prior if prior is not None else convert_scene(row)


def run(args: argparse.Namespace) -> None:
    self_test()
    output_root = args.output_root.resolve()
    manifests = output_root / '_manifests'
    manifests.mkdir(parents=True, exist_ok=True)
    lock_path = manifests / 'full_256_fov70.lock'
    with lock_path.open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'conversion is already running: {lock_path}') from error
        counts = expected_source_counts()
        if args.max_scenes_per_source:
            counts = {label: min(value, args.max_scenes_per_source)
                      for label, value in counts.items()}
        status = {
            'state': 'running', 'size': args.size, 'fov_degrees': args.fov,
            'output_root': str(output_root), 'source_done_scenes_at_start': counts,
            'total_scenes_at_start': sum(counts.values()),
            'scenes_discovered': 0, 'frames_discovered': 0,
            'scenes_finished': 0, 'frames_finished': 0,
            'scenes_converted': 0, 'scenes_already_complete': 0,
            'scenes_failed': 0, 'by_dataset': {
                label: {'finished': 0, 'frames': 0, 'failed': 0} for label, _ in SOURCES
            },
            'started_unix': time.time(), 'updated_unix': time.time(),
        }
        progress_path = manifests / 'full_256_fov70.status.json'
        error_path = manifests / 'full_256_fov70.errors.jsonl'
        result_path = manifests / 'full_256_fov70.results.jsonl'
        atomic_json(progress_path, status)
        last_write = time.monotonic()
        rows = iter(scene_rows(args.max_scenes_per_source, output_root, args.size, args.fov))
        source_exhausted = False
        pending = {}
        context = mp.get_context('fork')
        with error_path.open('a') as errors, result_path.open('a') as results:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
                while pending or not source_exhausted:
                    while len(pending) < args.workers * 3 and not source_exhausted:
                        try:
                            row = next(rows)
                        except StopIteration:
                            source_exhausted = True
                            break
                        status['scenes_discovered'] += 1
                        status['frames_discovered'] += row['frames']
                        pending[pool.submit(convert_or_skip, row)] = row
                    if not pending:
                        break
                    completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in completed:
                        row = pending.pop(future)
                        try:
                            result = future.result()
                            status['scenes_finished'] += 1
                            status['frames_finished'] += row['frames']
                            status['by_dataset'][row['dataset']]['finished'] += 1
                            status['by_dataset'][row['dataset']]['frames'] += row['frames']
                            field = ('scenes_already_complete' if result['status'] == 'already_complete'
                                     else 'scenes_converted')
                            status[field] += 1
                            results.write(json.dumps({'dataset': row['dataset'], 'scene': row['scene'],
                                                      'frames': row['frames'], 'status': result['status']}) + '\n')
                            results.flush()
                        except Exception as error:
                            status['scenes_failed'] += 1
                            status['by_dataset'][row['dataset']]['failed'] += 1
                            errors.write(json.dumps({
                                'dataset': row['dataset'], 'scene': row['scene'],
                                'source': row['source'], 'error': repr(error),
                                'traceback': traceback.format_exc(), 'unix': time.time(),
                            }) + '\n')
                            errors.flush()
                            print(f'[failed] {row["dataset"]} {row["scene"]}: {error}', flush=True)
                        if (time.monotonic() - last_write > 30 or
                                (status['scenes_finished'] + status['scenes_failed']) % 50 == 0):
                            status['updated_unix'] = time.time()
                            atomic_json(progress_path, status)
                            last_write = time.monotonic()
                            print(f'[progress] {status["scenes_finished"]}/{status["total_scenes_at_start"]} '
                                  f'scenes, {status["frames_finished"]} frames, '
                                  f'{status["scenes_failed"]} failed', flush=True)
        status['state'] = 'complete' if status['scenes_failed'] == 0 else 'completed_with_errors'
        status['completed_unix'] = time.time()
        status['updated_unix'] = status['completed_unix']
        atomic_json(progress_path, status)
        print(json.dumps(status, ensure_ascii=False, indent=2), flush=True)
        if status['scenes_failed']:
            raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--fov', type=float, default=70.0)
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--max-scenes-per-source', type=int, default=0)
    parser.add_argument('--detach', action='store_true')
    args = parser.parse_args()
    if args.size <= 0 or not 0 < args.fov < 180 or args.workers <= 0 or args.max_scenes_per_source < 0:
        parser.error('invalid size, FOV, worker count, or scene limit')
    if args.detach:
        root = args.output_root.resolve()
        root.mkdir(parents=True, exist_ok=True)
        launcher_log = root / 'launcher.log'
        child_argv = [argument for argument in sys.argv[1:] if argument != '--detach']
        with launcher_log.open('a') as handle:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *child_argv],
                                     stdin=subprocess.DEVNULL, stdout=handle,
                                     stderr=subprocess.STDOUT, start_new_session=True,
                                     close_fds=True)
        atomic_json(root / 'launcher.json', {'pid': child.pid, 'log': str(launcher_log),
                                            'started_unix': time.time()})
        print(json.dumps({'pid': child.pid, 'log': str(launcher_log)}), flush=True)
        return
    run(args)


if __name__ == '__main__':
    main()
