from __future__ import annotations

import contextlib
import os


@contextlib.contextmanager
def _silence_stderr_fd():
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        saved = os.dup(2)
    except OSError:
        yield
        return
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        try:
            os.dup2(saved, 2)
        finally:
            os.close(devnull)
            os.close(saved)


def _is_rank0() -> bool:
    try:
        import torch.distributed as _dist

        if _dist.is_available() and _dist.is_initialized():
            return _dist.get_rank() == 0
    except Exception:
        pass
    r = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
    try:
        return int(r) == 0
    except (TypeError, ValueError):
        return True


