from collections.abc import MutableMapping
from contextlib import nullcontext

from omegaconf import DictConfig, open_dict


CHECKPOINT_KEYS = frozenset({
    'backbone_gradient_checkpointing', 'layout_gradient_checkpointing',
    'point_crop_gradient_checkpointing', 'reference_encoder_checkpointing',
    'reference_pair_checkpointing', 'gradient_checkpointing',
    'decode_checkpointing', 'use_act_checkpoint',
})
CHUNK_KEYS = frozenset({
    'reference_encoder_chunk_size', 'reference_pair_chunk_size',
    'image_chunk_size', 'instance_chunk_size',
})


def disable_forward_memory_saving(model_config):
    if not isinstance(model_config, (MutableMapping, DictConfig)):
        return
    with open_dict(model_config) if isinstance(model_config, DictConfig) else nullcontext():
        for key, value in list(model_config.items()):
            if key in CHECKPOINT_KEYS:
                model_config[key] = False
            elif key in CHUNK_KEYS:
                model_config[key] = 0
            elif isinstance(value, (MutableMapping, DictConfig)):
                disable_forward_memory_saving(value)
