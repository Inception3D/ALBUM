from functools import wraps
from typing import List
import torch.nn as nn
from wcmatch import fnmatch

GLOB_FLAGS = (
    fnmatch.CASE
    | fnmatch.DOTMATCH
    | fnmatch.EXTMATCH
    | fnmatch.SPLIT
)


def freeze_modules(model: nn.Module, patterns: List[str], recursive: bool = True) -> nn.Module:
    matched: set[str] = set()

    for name, mod in model.named_modules():
        if any(fnmatch.fnmatch(name, p, flags=GLOB_FLAGS) for p in patterns):
            matched.add(name)
            _freeze(mod, recursive)

    _check_every_pattern_used(matched, patterns)
    return model


def _freeze(mod: nn.Module, recursive: bool) -> None:

    if recursive:
        mod.eval()
    else:
        mod.training = False

    original_train = mod.train

    @wraps(original_train)
    def locked_train(mode: bool = True):
        if recursive:
            return original_train(False)
        out = original_train(mode)
        out.training = False
        return out

    mod.train = locked_train

    param_iter = (
        mod.parameters() if recursive else mod.parameters(recurse=False)
    )
    for p in param_iter:
        p.requires_grad = False


def _check_every_pattern_used(matched_names: set[str], patterns: List[str]):
    unused = [
        p
        for p in patterns
        if not any(fnmatch.fnmatch(n, p, flags=GLOB_FLAGS) for n in matched_names)
    ]
    if unused:
        raise ValueError(f"These patterns matched nothing: {unused}")
