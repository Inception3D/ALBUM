import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import torch
import trimesh

from front_fix import BANK, compute_fix
from yaw_geometry import plain_mesh

W = Path('/home/huachen/projects/Instant3D-codebook/ASE_front_fix_20261027')
MERGED = Path('/home/huachen/projects/Instant3D-codebook/ASE_V26_Fov70_256_Training_20261009/merged_ase')
MESHPOINTS = BANK / 'artifacts/ase_meshpoints.pt'
SYMMETRY = Path('/home/share/huachen/layout_yaw_symmetry_20261018_human_review/ase_yaw_symmetry_v2_human_review.pt')
PANEL = Path('/home/share/huachen/training_runs/samv224_nomaskquery_pose12_frozen_3libs_inst1to8_8gpu_60k_20261024/inputs/panel_val')
REAL_PANEL = Path('/home/huachen/projects/Instant3D-codebook/ASE_front_fix_20261027/release/real_validation/panel.json')
COUNT = 6961


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_save(obj, path):
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def load_fix(release):
    return torch.load(release / 'fix_table.pt', map_location='cpu', weights_only=False)


def stage_fix_table(release):
    table = json.loads((release / 'front_table.json').read_text())
    changed = {int(k): v for k, v in table['assets'].items() if abs(v['yaw_deg']) > 1e-9}
    cfix = np.tile(np.eye(4), (COUNT, 1, 1))
    rotation = np.tile(np.eye(3), (COUNT, 1, 1))
    yaw = np.zeros(COUNT)
    rows = {}
    for code, entry in sorted(changed.items()):
        fix = compute_fix(code, entry['yaw_deg'])
        cfix[code], rotation[code], yaw[code] = fix['cfix'], fix['rotation'], fix['yaw_deg']
        rows[code] = dict(yaw_deg=fix['yaw_deg'], extent_ratio=1.0 / fix['extent'], center=fix['center'].tolist(),
                          bounds_new=fix['bounds_new'].tolist())
    out = dict(schema='ase_front_fix_v1', count=COUNT, changed_codes=sorted(changed), yaw_deg=yaw, cfix=cfix,
               rotation=rotation, rows=rows, front_table_sha256=sha256(release / 'front_table.json'),
               convention='p_new = cfix @ p_old (unit canonical, Z up, front -Y); can_to_world_new = can_to_world_old @ inv(cfix)')
    atomic_save(out, release / 'fix_table.pt')
    print(f'fix table: {len(changed)} changed codes')


def stage_instance_meta(release):
    fix = load_fix(release)
    src = MERGED / 'instance_meta/ase.npz'
    with np.load(src) as z:
        keys, mats = z['keys'], z['mats'].astype(np.float64)
    codes = np.load(W / 'instance_meta_codes.npy')
    assert len(codes) == len(keys) and (codes >= 0).all()
    inv = np.linalg.inv(fix['cfix'])
    hit = np.isin(codes, fix['changed_codes'])
    mats[hit] = mats[hit] @ inv[codes[hit]]
    out = release / 'instance_meta'
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / 'ase.tmp.npz'
    np.savez(tmp, keys=keys, mats=mats.astype(np.float32))
    tmp.replace(out / 'ase.npz')
    scenes = sorted({str(k).rsplit('/', 1)[0] for k in keys[hit]})
    (out / 'affected_scenes.txt').write_text('\n'.join(scenes) + '\n')
    report = dict(source=str(src), source_sha256=sha256(src), output_sha256=sha256(out / 'ase.npz'),
                  instances=int(len(keys)), changed_instances=int(hit.sum()), affected_scenes=len(scenes),
                  per_code_instances={int(c): int(n) for c, n in zip(*np.unique(codes[hit], return_counts=True))})
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    print(f'instance meta: {hit.sum()} / {len(keys)} instances in {len(scenes)} scenes')


def stage_meshpoints(release):
    fix = load_fix(release)
    bank = torch.load(MESHPOINTS, map_location='cpu', weights_only=False)
    points = bank['points'].double().numpy()
    cfix = fix['cfix']
    for code in fix['changed_codes']:
        points[code] = points[code] @ cfix[code, :3, :3].T + cfix[code, :3, 3]
    bank['points'] = torch.from_numpy(points).to(bank['points'].dtype)
    bank['front_fix'] = dict(source=str(MESHPOINTS), source_sha256=sha256(MESHPOINTS),
                             fix_table=str(release / 'fix_table.pt'), changed_codes=fix['changed_codes'])
    atomic_save(bank, release / 'ase_meshpoints.pt')
    print(f'meshpoints: {len(fix["changed_codes"])} rows transformed')


def stage_symmetry(release):
    fix = load_fix(release)
    table = torch.load(SYMMETRY, map_location='cpu', weights_only=False)
    rot = table['rotations'].double().numpy()
    for code in fix['changed_codes']:
        r = fix['rotation'][code]
        rot[code] = r @ rot[code] @ r.T
    table['rotations'] = torch.from_numpy(rot).to(table['rotations'].dtype)
    table['bank_path'] = str(release / 'ase_meshpoints.pt')
    table['front_fix'] = dict(source=str(SYMMETRY), source_sha256=sha256(SYMMETRY),
                              fix_table=str(release / 'fix_table.pt'), rule="S' = R S R^T")
    atomic_save(table, release / SYMMETRY.name)
    print(f'symmetry: {len(fix["changed_codes"])} rows conjugated')


def layout_matrix(vec):
    c, s, a1, a2 = vec[:3], vec[3], vec[4:7], vec[7:10]
    r = np.stack([a1, a2, np.cross(a1, a2)], 1)
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = s * r, c
    return m


def layout_vector(m):
    lin = m[:3, :3]
    scale = np.linalg.norm(lin, axis=0)
    u, _, vh = np.linalg.svd(lin / scale)
    r = u @ vh
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vh
    return np.concatenate([m[:3, 3], [scale.mean()], r[:, 0], r[:, 1]])


def stage_panel(release):
    fix = load_fix(release)
    changed = set(fix['changed_codes'])
    out = release / 'panel_val'
    out.mkdir(parents=True, exist_ok=True)
    patched = []
    for path in sorted(PANEL.iterdir()):
        if path.suffix != '.pt':
            shutil.copy2(path, out / path.name)
            continue
        sample = torch.load(path, map_location='cpu', weights_only=False)
        if int(sample['bank_ids']) == 0:
            layout = sample['layout'].double().numpy()
            for i, code in enumerate(sample['gt_id'].tolist()):
                if code in changed:
                    m = layout_matrix(layout[i]) @ np.linalg.inv(fix['cfix'][code])
                    layout[i] = layout_vector(m)
                    patched.append(dict(sample=path.name, slot=i, code=int(code)))
            sample['layout'] = torch.from_numpy(layout).to(sample['layout'].dtype)
        torch.save(sample, out / path.name)
    (out / 'front_fix_report.json').write_text(json.dumps(dict(source=str(PANEL), patched=patched), indent=1))
    print(f'panel: {len(patched)} ASE layout vectors patched')


def stage_canonical(release):
    fix = load_fix(release)
    out = release / 'canonical_meshes'
    out.mkdir(parents=True, exist_ok=True)
    changed = set(fix['changed_codes'])
    geometry_only = []
    for code in range(COUNT):
        for ext in ('.glb', '.json'):
            target = out / f'{code:05d}{ext}'
            if code not in changed and not target.exists():
                os.symlink(BANK / 'canonical_meshes' / f'{code:05d}{ext}', target)
    for code in sorted(changed):
        glb = out / f'{code:05d}.glb'
        if glb.exists() and not glb.is_symlink():
            continue
        scene = trimesh.load(BANK / 'canonical_meshes' / f'{code:05d}.glb', force='scene', process=False)
        scene.apply_transform(fix['cfix'][code])
        tmp = glb.with_suffix('.tmp.glb')
        sidecar = json.loads((W / 'render/sidecars' / f'{code:05d}.json').read_text())
        try:
            scene.export(tmp)
            sidecar['front_fix']['canonical_glb'] = 'trimesh re-export of the old canonical GLB with materials'
        except Exception as error:
            plain_mesh(scene).export(tmp)
            sidecar['front_fix']['canonical_glb'] = f'geometry only (material export failed: {error!r})'
            geometry_only.append(code)
        tmp.replace(glb)
        (out / f'{code:05d}.json').write_text(json.dumps(sidecar, indent=2))
    (out / 'front_fix_geometry_only.json').write_text(json.dumps(geometry_only))
    print(f'canonical meshes: {len(changed)} re-exported ({len(geometry_only)} geometry only), '
          f'{COUNT - len(changed)} symlinked')


def stage_real_panel(release):
    fix = load_fix(release)
    changed = set(fix['changed_codes'])
    manifest = json.loads(REAL_PANEL.read_text())
    out = release / 'real_validation'
    out.mkdir(parents=True, exist_ok=True)
    for target, source in [(out / 'scenes', REAL_PANEL.parent / 'scenes'),
                           (out / 'ase_runtime.meta.pt', release / 'reference/ase_real_validation_orbit.meta.pt')]:
        if not target.exists():
            target.symlink_to(source)
        assert target.resolve() == source.resolve(), target
    patched = []
    for key, asset in manifest['assets'].items():
        code = int(key)
        path = release / 'canonical_meshes' / f'{code:05d}.glb'
        if code in changed:
            mesh = plain_mesh(trimesh.load(path, force='scene', process=False, skip_materials=True))
            asset['bounds'] = mesh.bounds.tolist()
            asset['mesh_sha256'] = sha256(path)
            patched.append(code)
        else:
            assert sha256(path) == asset['mesh_sha256'], code
        asset['mesh'] = str(path)
    for file in manifest['files']:
        if file['path'] == 'ase_runtime.meta.pt':
            file['sha256'] = sha256(out / file['path'])
    bank = torch.load(out / 'ase_runtime.meta.pt', map_location='cpu', weights_only=False)
    manifest['provenance']['projection_meta_sha256'] = sha256(bank['projection_meta'])
    manifest['provenance']['front_fix'] = dict(source_panel=str(REAL_PANEL),
        source_panel_sha256=sha256(REAL_PANEL), fix_table=str(release / 'fix_table.pt'),
        changed_candidate_assets=sorted(patched), scene_inputs_and_scan_targets='unchanged')
    content = {key: value for key, value in manifest.items() if key != 'signature'}
    manifest['signature'] = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
    temporary = out / 'panel.json.tmp'
    temporary.write_text(json.dumps(manifest, indent=2) + '\n')
    temporary.replace(out / 'panel.json')
    print(f'real panel: {len(patched)}/{len(manifest["assets"])} candidate bounds patched; '
          f'{manifest["scene_count"]} scenes / {manifest["object_count"]} scan targets unchanged')


STAGES = {'fix-table': stage_fix_table, 'instance-meta': stage_instance_meta, 'meshpoints': stage_meshpoints,
          'symmetry': stage_symmetry, 'panel': stage_panel, 'canonical': stage_canonical,
          'real-panel': stage_real_panel}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=list(STAGES))
    ap.add_argument('--release', type=Path, default=W / 'release')
    args = ap.parse_args()
    torch.set_num_threads(2)
    STAGES[args.stage](args.release)


if __name__ == '__main__':
    main()
