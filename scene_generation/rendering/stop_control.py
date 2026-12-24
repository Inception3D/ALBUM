import json
from pathlib import Path


def stop_signature(path: Path) -> list[int]:
    info = path.stat()
    return [info.st_ino, info.st_mtime_ns, info.st_size]


def stop_requested(root: Path) -> bool:
    stop = root / '_runtime/STOP'
    try:
        signature = stop_signature(stop)
    except FileNotFoundError:
        return False
    try:
        resumed = json.loads((root / '_runtime/RESUMED_STOP.json').read_text())
    except (OSError, ValueError):
        return True
    return resumed.get('signature') != signature


def finish_stop_transition(root: Path) -> None:
    marker = root / '_runtime/RESUMED_STOP.json'
    if marker.exists():
        if not stop_requested(root):
            (root / '_runtime/STOP').unlink(missing_ok=True)
        marker.unlink(missing_ok=True)
