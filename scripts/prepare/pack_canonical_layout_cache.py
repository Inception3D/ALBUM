import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from album.model.canonical64_protocol import COORDINATES, CAMERA_POLICY, render_policy, validate_rasters


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(8 << 20), b''):
            h.update(data)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def pack_bank(source_dir, target_dir, bank_id, label, resolution=256, background='white'):
    source_dir, target_dir = Path(source_dir), Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    identity = json.loads((source_dir / 'identity.json').read_text())
    count = int(identity['count'])
    offsets = np.zeros((count, 2), dtype=np.uint64)
    old_from_q = np.zeros((count, 4, 4), dtype=np.float64)
    row_hashes = []
    max_error = 0.0
    building = target_dir / 'rows.npzpack.building'
    with building.open('wb') as stream:
        for code in range(count):
            npz_path = source_dir / 'rows' / f'{code:05d}.npz'
            report = json.loads(npz_path.with_suffix('.json').read_text())
            raw = npz_path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != report['row_sha256']:
                raise ValueError(f'Corrupt canonical raster archive: {npz_path}')
            with np.load(io.BytesIO(raw)) as archive:
                audit = validate_rasters(archive['xyz'], archive['depth'], archive['valid'], resolution)
                for kind in ('rgb', 'white'):
                    if archive[kind].shape != (3, resolution, resolution, 3) or archive[kind].dtype != np.uint8:
                        raise ValueError(f'Invalid {kind} shape/dtype in {npz_path}')
            max_error = max(max_error, audit['ray_intersection_max_error'])
            offsets[code] = (stream.tell(), len(raw))
            stream.write(raw)
            old_from_q[code] = np.asarray(report['old_from_q'], dtype=np.float64)
            row_hashes.append(report['row_sha256'])
    building.replace(target_dir / 'rows.npzpack')
    np.save(target_dir / 'offsets.npy', offsets)
    np.save(target_dir / 'old_from_q.npy', old_from_q)
    tracked = ['rows.npzpack', 'offsets.npy', 'old_from_q.npy']
    for extra in ('canonical_points.pt', 'symmetry.pt'):
        if (source_dir / extra).is_file():
            shutil.copy2(source_dir / extra, target_dir / extra)
            tracked.append(extra)
    policy = render_policy(resolution, background, False)
    camera = dict(CAMERA_POLICY, resolution=resolution)
    meta = dict(
        schema_version=policy['schema'],
        coordinate_protocol=COORDINATES,
        render_policy=policy,
        storage='npzpack_v1',
        complete=True,
        count=count,
        bank=int(bank_id),
        names=identity['names'],
        asset_uids=identity['asset_uids'],
        camera_policy=camera,
        row_hashes_sha256=hashlib.sha256(''.join(row_hashes).encode()).hexdigest(),
        ray_error_max=max_error,
        file_sha256={name: sha256(target_dir / name) for name in tracked},
    )
    write_json(target_dir / 'layout.meta.json', meta)
    return dict(bank=int(bank_id), label=label, count=count)


def finalize_cache(packed_root, banks):
    packed_root = Path(packed_root)
    write_json(
        packed_root / 'layout_manifest.json',
        dict(complete=True, coordinate_protocol=COORDINATES, banks=banks),
    )
    files = [
        p for p in sorted(packed_root.rglob('*'))
        if p.is_file() and p.name != 'STAGED.json' and not p.name.endswith('.tmp')
    ]
    hashes = {str(p.relative_to(packed_root)): sha256(p) for p in files}
    write_json(
        packed_root / 'STAGED.json',
        dict(status='passed', files=hashes),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--resolution', type=int, default=256)
    ap.add_argument('--background', choices=('black', 'white'), default='white')
    args = ap.parse_args()
    plan = json.loads(args.plan.read_text())
    accepted = []
    for entry in plan['banks']:
        accepted.append(pack_bank(
            source_dir=Path(entry['source_dir']),
            target_dir=args.output / entry['label'],
            bank_id=entry['bank'],
            label=entry['label'],
            resolution=args.resolution,
            background=args.background,
        ))
    finalize_cache(args.output, accepted)
    print(json.dumps(dict(status='passed', output=str(args.output), banks=accepted)), flush=True)


if __name__ == '__main__':
    main()
