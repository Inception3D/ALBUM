import copy
import hashlib
import json
from pathlib import Path

from omegaconf import OmegaConf


ASE_ASSET_BANK_CURRENT = Path('/home/huachen/projects/Instant3D-codebook/ASE_asset_bank_current')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def release_paths(release=ASE_ASSET_BANK_CURRENT):
    root = Path(release).resolve(strict=True)
    ready = json.loads((root / 'READY.json').read_text())
    if ready.get('schema') != 'ase_front_fix_release_ready_v1' or ready.get('status') != 'complete':
        raise ValueError(f'Corrected ASE asset bank is incomplete: {root}')
    for relative, expected in ready['metadata_sha256'].items():
        if _sha(root / relative) != expected:
            raise ValueError(f'Corrected ASE release metadata changed: {relative}')
    for name, record in ready['audits'].items():
        path = Path(record['path'])
        if _sha(path) != record['sha256'] or json.loads(path.read_text())['status'] != 'passed':
            raise ValueError(f'Corrected ASE audit failed: {name}')
    paths = json.loads((root / 'integration_paths.json').read_text())['paths']
    for value in paths.values():
        if not Path(value).exists():
            raise FileNotFoundError(value)
    return root, paths


def _fixed_panel(source, output, release):
    source = Path(source).resolve(strict=True)
    fix_hash = _sha(release / 'fix_table.pt')
    if source == release / 'panel_val':
        return source
    marker = source / 'front_fix_report.json'
    if marker.exists():
        prior = json.loads(marker.read_text())
        if prior.get('fix_table_sha256') == fix_hash:
            return source
        if prior.get('fix_table_sha256'):
            raise ValueError(f'Validation panel uses another corrected ASE frame: {source}')
        raise ValueError(f'Validation panel already has a correction without a frame digest: {source}')
    published = json.loads((release / 'panel_val/front_fix_report.json').read_text())
    if source == Path(published['source']).resolve():
        return release / 'panel_val'
    import numpy as np
    import torch

    identity = hashlib.sha256(str(source).encode()).hexdigest()[:12]
    target = output / 'inputs/ase_front_panels' / identity
    target.mkdir(parents=True, exist_ok=True)
    report_path = target / 'front_fix_report.json'
    if report_path.exists():
        prior = json.loads(report_path.read_text())
        if prior.get('source') != str(source) or prior.get('fix_table_sha256') != fix_hash:
            raise ValueError(f'Existing corrected panel differs: {target}')
        return target
    fix = torch.load(release / 'fix_table.pt', map_location='cpu', weights_only=False)
    changed, patched = set(fix['changed_codes']), []
    inverse = np.linalg.inv(fix['cfix'])
    for path in sorted(source.iterdir()):
        if path.name == 'front_fix_report.json':
            continue
        destination = target / path.name
        sample = None
        if path.name.startswith('sample_') and path.suffix == '.pt':
            original = torch.load(path, map_location='cpu', weights_only=False)
            if int(original['bank_ids']) == 0 and any(c in changed for c in original['gt_id'].tolist()):
                sample = original
                layout = sample['layout'].double().numpy()
                for slot, code in enumerate(sample['gt_id'].tolist()):
                    if code not in changed:
                        continue
                    vec = layout[slot]
                    rotation = np.stack((vec[4:7], vec[7:10], np.cross(vec[4:7], vec[7:10])), axis=1)
                    matrix = np.eye(4)
                    matrix[:3, :3], matrix[:3, 3] = vec[3] * rotation, vec[:3]
                    matrix = matrix @ inverse[code]
                    scale = np.linalg.norm(matrix[:3, :3], axis=0)
                    u, _, vh = np.linalg.svd(matrix[:3, :3] / scale)
                    rotation = u @ vh
                    if np.linalg.det(rotation) < 0:
                        u[:, -1] *= -1
                        rotation = u @ vh
                    layout[slot] = np.concatenate((matrix[:3, 3], [scale.mean()], rotation[:, 0], rotation[:, 1]))
                    patched.append(dict(sample=path.name, slot=slot, code=int(code)))
                sample['layout'] = torch.from_numpy(layout).to(sample['layout'].dtype)
        temporary = destination.with_name(destination.name + '.front_tmp')
        if sample is None:
            if temporary.is_symlink():
                temporary.unlink()
            temporary.symlink_to(path)
        else:
            torch.save(sample, temporary)
        temporary.replace(destination)
    report_path.write_text(json.dumps(dict(source=str(source), fix_table_sha256=fix_hash,
        patched=patched, samples_preserved=True), indent=2) + '\n')
    return target


def _link_cache(source, output, release):
    target = output / 'reference_patches'
    source = Path(source).resolve()
    links = {path.name: path.resolve() for path in source.glob('bank_*')
             if path.suffix in ('.npy', '.json')}
    for suffix in ('.npy', '.json'):
        links['bank_0' + suffix] = release / 'reference_patches' / ('bank_0' + suffix)
    corrected = json.loads(links['bank_0.json'].read_text())
    for name, path in links.items():
        if not name.endswith('.json'):
            continue
        manifest = json.loads(path.read_text())
        for key in ('schema', 'encoder_sha256', 'amp_dtype', 'allow_tf32', 'normalization',
                    'torch_version', 'transformers_version'):
            if manifest[key] != corrected[key]:
                raise ValueError(f'Corrected ASE reference encoder differs from {name}: {key}')
    target.mkdir(parents=True, exist_ok=True)
    for name, origin in links.items():
        destination = target / name
        if destination.exists() and destination.resolve() == origin.resolve():
            continue
        if destination.exists() or destination.is_symlink():
            backup = output / 'inputs/ase_front_previous_cache' / name
            backup.parent.mkdir(parents=True, exist_ok=True)
            if backup.exists() or backup.is_symlink():
                raise ValueError(f'Unexpected cache replacement after an earlier migration: {destination}')
            destination.replace(backup)
        temporary = destination.with_name(destination.name + '.front_tmp')
        temporary.symlink_to(origin)
        temporary.replace(destination)
    return target


def include_corrected_ase(cfg, output, *, release=ASE_ASSET_BANK_CURRENT):
    train = OmegaConf.select(cfg, 'data.train')
    if train is None or train.get('_target_') != 'data.mixed_libraries.MixedLibraryLoader':
        return None
    output = Path(output).absolute()
    if any((output / path).exists() for path in ('state.json', 'queue_state.json')) or list((output / 'training/ckpts').glob('*.pt')):
        raise ValueError('Cannot change ASE inputs of a queued or launched experiment')
    root, paths = release_paths(release)
    updated = copy.deepcopy(cfg)
    library = updated.data.train.dataset.libraries[0]
    from .datasets.factory import ASE_TARGET, scene_dataset_target
    if any(scene_dataset_target(ds) != ASE_TARGET for ds in library.dataset.dataset_configs):
        raise ValueError('Corrected ASE inputs require ASE as bank 0')
    instance_meta = paths['ase_instance_meta_cache_dir']
    updated.data.train.common_config.instance_meta_cache_dir = instance_meta
    library.common_config.instance_meta_cache_dir = instance_meta
    for dataset in library.dataset.dataset_configs:
        if 'instance_meta_cache_dir' in dataset:
            dataset.instance_meta_cache_dir = instance_meta
    model = updated.model.config
    model.cls_reference_bank_path['0'] = paths['model.config.cls_reference_bank_path.0']
    for key in ('codebook_points_path', 'pose_symmetry_table_path'):
        if key in updated.loss.layout:
            updated.loss.layout[key]['0'] = paths[f'loss.layout.{key}.0']
    projections = model.get('layout_shape_projection_path')
    if model.get('layout_projection_enabled', True) and projections is not None:
        old = str(projections['0'])
        if 'orthographic_orbit' in old:
            raise ValueError('Build a matching corrected orthographic-orbit cache before using this projection recipe')
        if 'orbit' in old:
            projections['0'] = paths['model.config.layout_shape_projection_path.0']
        elif 'native_cycles' in old:
            projections['0'] = str(root / 'layout_ortho/ase_layout_native_cycles_s64_f32_256.meta.pt')
        else:
            projections['0'] = str(root / 'layout_ortho/ase_projdepth_raster_f32_256.meta.pt')
    panel = updated.data.val.get('panel')
    if panel:
        updated.data.val.panel = str(_fixed_panel(panel, output, root))
    real = updated.get('real_validation')
    if real is not None:
        real.panel = paths['real_validation.panel']
        real.reference_bank = paths['real_validation.reference_bank']
    cache = model.get('reference_patch_cache')
    if cache:
        model.reference_patch_cache = str(_link_cache(cache, output, root))
    report = dict(policy='ase_front_corrected_20261028', release=str(root),
        release_ready_sha256=_sha(root / 'READY.json'), historical_inputs_unchanged=True,
        other_bank_paths_unchanged=True, scene_membership_unchanged=True,
        validation_samples_unchanged=True, model_and_numerical_losses_unchanged=True,
        instance_meta_cache_dir=instance_meta, reference_bank=str(model.cls_reference_bank_path['0']),
        validation_panel=updated.data.val.get('panel'), reference_patch_cache=model.get('reference_patch_cache'))
    cfg.data, cfg.model, cfg.loss = updated.data, updated.model, updated.loss
    if real is not None:
        cfg.real_validation = real
    (output / 'verification').mkdir(parents=True, exist_ok=True)
    (output / 'verification/ase_front_defaults.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def save_new_training_config(cfg, path, *, resolve=False):
    path = Path(path)
    include_corrected_ase(cfg, path.parent.parent)
    OmegaConf.save(cfg, path, resolve=resolve)


def require_white_ase_reference(reference, expected):
    import torch
    from album.model.reference_encoder import ReferenceImageBank

    bank, original = ReferenceImageBank(reference), ReferenceImageBank(expected)
    if not bank.meta.get('white_mesh', False):
        raise ValueError('ASE alternate reference must be a verified white-mesh bank')
    for field in ('count', 'code_ids', 'names', 'asset_uids', 'views', 'azimuths_deg',
                  'encoder', 'weights_sha256', 'normalization', 'input_size', 'encoder_dim'):
        if bank.meta[field] != original.meta[field]:
            raise ValueError(f'White ASE reference changes corrected identity/preprocessing: {field}')
    def camera_path(item):
        path = Path(item.meta['camera_manifest'])
        return path if path.is_absolute() else item.path.parent / path
    if _sha(camera_path(bank)) != _sha(camera_path(original)):
        raise ValueError('White ASE cameras do not match the corrected canonical frame')
    if not torch.equal(bank.load_directions(), original.load_directions()):
        raise ValueError('White ASE directions differ from the corrected reference')
    return bank


def require_corrected_ase(cfg, *, release=ASE_ASSET_BANK_CURRENT):
    root, paths = release_paths(release)
    reference = OmegaConf.select(cfg, 'model.config.cls_reference_bank_path.0')
    original_reference = paths['model.config.cls_reference_bank_path.0']
    white_bank = None
    if reference and Path(reference).resolve() != Path(original_reference).resolve():
        white_bank = require_white_ase_reference(reference, original_reference)
    expected = {
        'data.train.common_config.instance_meta_cache_dir': paths['ase_instance_meta_cache_dir'],
        'data.train.dataset.libraries.0.common_config.instance_meta_cache_dir': paths['ase_instance_meta_cache_dir'],
        'model.config.cls_reference_bank_path.0': reference if white_bank is not None else original_reference,
        'loss.layout.codebook_points_path.0': paths['loss.layout.codebook_points_path.0'],
    }
    if OmegaConf.select(cfg, 'loss.layout.pose_symmetry_table_path') is not None:
        expected['loss.layout.pose_symmetry_table_path.0'] = paths['loss.layout.pose_symmetry_table_path.0']
    for key, value in expected.items():
        actual = OmegaConf.select(cfg, key)
        if actual is None or Path(actual).resolve() != Path(value).resolve():
            raise ValueError(f'Fresh training needs corrected ASE data; regenerate its configs ({key})')
    for dataset in cfg.data.train.dataset.libraries[0].dataset.dataset_configs:
        if 'instance_meta_cache_dir' in dataset and Path(dataset.instance_meta_cache_dir).resolve() != Path(paths['ase_instance_meta_cache_dir']).resolve():
            raise ValueError('An ASE dataset override still selects the old canonical frame')
    panel = Path(cfg.data.val.panel).resolve()
    if panel != root / 'panel_val':
        marker = panel / 'front_fix_report.json'
        if not marker.exists() or json.loads(marker.read_text()).get('fix_table_sha256') != _sha(root / 'fix_table.pt'):
            raise ValueError('Fresh validation needs its matching corrected ASE panel')
    cache = cfg.model.config.get('reference_patch_cache')
    if cache:
        if white_bank is not None:
            from album.model.frozen_reference_cache import bank_fingerprint
            actual_cache = json.loads(Path(cache, 'bank_0.json').read_text())
            original_cache = json.loads((root / 'reference_patches/bank_0.json').read_text())
            if actual_cache['bank'] != bank_fingerprint(white_bank):
                raise ValueError('Fresh white training needs its matching reference cache')
            for key in ('encoder_sha256', 'normalization', 'amp_dtype', 'allow_tf32'):
                if actual_cache[key] != original_cache[key]:
                    raise ValueError(f'White reference cache changes frozen encoder policy: {key}')
        elif Path(cache, 'bank_0.json').resolve() != (root / 'reference_patches/bank_0.json').resolve():
            raise ValueError('Fresh training needs the matching corrected ASE reference cache')
    real = cfg.get('real_validation')
    if real is not None and real.get('enabled', False):
        for key in ('panel', 'reference_bank'):
            expected_path = (reference if white_bank is not None and key == 'reference_bank'
                             else paths[f'real_validation.{key}'])
            if key == 'panel' and Path(real[key]).is_file() and _sha(real[key]) == _sha(expected_path):
                continue
            if Path(real[key]).resolve() != Path(expected_path).resolve():
                raise ValueError('Fresh real validation needs the matching ASE panel and reference bank')
        if white_bank is not None and (real.get('reference_appearance') != 'white_mesh'
                or real.get('reference_bank_sha256') != _sha(reference)):
            raise ValueError('White real validation must explicitly bind the verified white bank')
    return dict(release=str(root), status='passed')
