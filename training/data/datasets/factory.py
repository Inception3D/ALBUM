from collections.abc import Mapping, Sequence
from pathlib import Path

from hydra.utils import instantiate


INTERNSCENES_TARGET = "data.datasets.internscenes.InternScenesDataset"
ASE_TARGET = "data.datasets.ase.ASEDataset"


def scene_dataset_target(config):
    target = config.get("_target_")
    root = config.get("ASE_DIR") or config.get("INTERNSCENES_DIR")
    if target == INTERNSCENES_TARGET and root and Path(str(root)).name == "ase":
        return ASE_TARGET
    return target


def instantiate_scene_dataset(config, *, common_conf):
    target = scene_dataset_target(config)
    overrides = {"_target_": target} if target != config.get("_target_") else {}
    return instantiate(config, common_conf=common_conf, **overrides)


def upgrade_ase_dataset_targets(config):
    if isinstance(config, Mapping):
        target = scene_dataset_target(config)
        if target != config.get("_target_"):
            config["_target_"] = target
        for value in config.values():
            upgrade_ase_dataset_targets(value)
    elif isinstance(config, Sequence) and not isinstance(config, (str, bytes)):
        for value in config:
            upgrade_ase_dataset_targets(value)


def set_scene_archive_index(config, index_dir):
    touched = 0
    if isinstance(config, Mapping):
        if scene_dataset_target(config) in (ASE_TARGET, INTERNSCENES_TARGET):
            if index_dir is None:
                config.pop("scene_archive_index", None)
            else:
                config["scene_archive_index"] = str(index_dir)
            touched += 1
        for value in config.values():
            touched += set_scene_archive_index(value, index_dir)
    elif isinstance(config, Sequence) and not isinstance(config, (str, bytes)):
        for value in config:
            touched += set_scene_archive_index(value, index_dir)
    return touched
