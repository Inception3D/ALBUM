from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Iterable


SCHEMA_VERSION = "ase-internscenes-blender-direct-perspective-v1"


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def safe_component(value: str, maximum: int = 72) -> str:
    value = str(value)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-") or "scene"
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:12]
    return f"{slug[:maximum]}__{digest}"


def job_id(scene_key: str) -> str:
    return hashlib.sha1(str(scene_key).encode("utf-8")).hexdigest()[:20]


def queue_bucket(identifier: str) -> str:
    return identifier[:2]

