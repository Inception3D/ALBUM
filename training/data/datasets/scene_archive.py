from __future__ import annotations

import hashlib
import json
import logging
import os
import os.path as osp
from collections import OrderedDict

import cv2
import numpy as np

SCHEMA = "scene_archive_index_v1"
BLOCK = 512
_REGULAR_TYPES = (b"0", b"\0", b"7")
_ARCHIVES = {}


def path_key(path: str) -> np.uint64:
    digest = hashlib.blake2b(path.encode("utf-8", "surrogateescape"), digest_size=8).digest()
    return np.uint64(int.from_bytes(digest, "little"))


def header_size(field: bytes) -> int:
    if field[0] == 0x80:
        return int.from_bytes(field[1:], "big")
    return int(field.split(b"\0", 1)[0].strip() or b"0", 8)


def pread_exact(fd: int, size: int, offset: int) -> bytes:
    data = os.pread(fd, size, offset)
    if len(data) == size or not data:
        return data
    parts = [data]
    got = len(data)
    while got < size:
        chunk = os.pread(fd, size - got, offset + got)
        if not chunk:
            break
        parts.append(chunk)
        got += len(chunk)
    return b"".join(parts)


def check_header(header: bytes, size: int) -> bool:
    if len(header) != BLOCK or header[257:262] != b"ustar" or header[156:157] not in _REGULAR_TYPES:
        return False
    stored = int(header[148:156].replace(b"\0", b" ").strip() or b"0", 8)
    return stored == sum(header[:148]) + 8 * 32 + sum(header[156:]) and header_size(header[124:136]) == size


class SceneArchive:

    def __init__(self, index_dir: str):
        self.index_dir = osp.abspath(str(index_dir))
        with open(osp.join(self.index_dir, "manifest.json")) as f:
            manifest = json.load(f)
        if manifest.get("schema") != SCHEMA:
            raise ValueError(f"Unsupported scene archive index: {self.index_dir}")
        self.shards = [osp.normpath(osp.join(self.index_dir, s["path"])) for s in manifest["shards"]]
        for path, shard in zip(self.shards, manifest["shards"]):
            current = os.stat(path)
            if (current.st_size != shard["size"]
                    or current.st_mtime_ns != shard["mtime_ns"]):
                raise ValueError(f"Scene archive shard changed after indexing: {path}")

        def load(name):
            return np.load(osp.join(self.index_dir, name), mmap_mode="r")

        self._keys = load("file_keys.npy")
        self._shard_ids = load("file_shards.npy")
        self._offsets = load("file_offsets.npy")
        self._sizes = load("file_sizes.npy")
        self._dir_keys = load("dir_keys.npy")
        self._fds = {}
        self._real_dirs = OrderedDict()
        self.misses = 0

    def __reduce__(self):
        return open_scene_archive, (self.index_dir,)

    def _resolve(self, path: str) -> str:
        directory, name = osp.split(osp.abspath(path))
        real = self._real_dirs.get(directory)
        if real is None:
            real = osp.realpath(directory)
            self._real_dirs[directory] = real
            if len(self._real_dirs) > 65536:
                self._real_dirs.popitem(last=False)
        else:
            self._real_dirs.move_to_end(directory)
        return osp.join(real, name)

    @staticmethod
    def _find(keys, key) -> int:
        i = int(np.searchsorted(keys, key))
        return i if i < len(keys) and keys[i] == key else -1

    def _entry(self, path: str):
        i = self._find(self._keys, path_key(self._resolve(path)))
        if i < 0:
            return None
        return int(self._shard_ids[i]), int(self._offsets[i]), int(self._sizes[i])

    def _fd(self, shard: int) -> int:
        fd = self._fds.get(shard)
        if fd is None:
            fd = os.open(self.shards[shard], os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
            except (AttributeError, OSError):
                pass
            self._fds[shard] = fd
        return fd

    def contains(self, path: str) -> bool:
        return self._entry(path) is not None

    def isdir(self, path: str) -> bool:
        return self._find(self._dir_keys, path_key(osp.realpath(osp.abspath(path)))) >= 0

    def read_bytes(self, path: str):
        entry = self._entry(path)
        if entry is None:
            return None
        shard, offset, size = entry
        data = pread_exact(self._fd(shard), BLOCK + size, offset - BLOCK)
        if len(data) != BLOCK + size or not check_header(data[:BLOCK], size):
            raise RuntimeError(
                f"Scene archive index does not match {self.shards[shard]} at offset {offset} ({path})"
            )
        return data[BLOCK:]

    def member_size(self, path: str):
        entry = self._entry(path)
        return None if entry is None else entry[2]

    def note_miss(self, path: str) -> None:
        self.misses += 1
        if self.misses == 1:
            logging.warning("Scene archive %s has no entry for %s; reading the filesystem "
                            "(later misses are only counted)", self.index_dir, path)


def open_scene_archive(index_dir: str) -> SceneArchive:
    key = osp.abspath(str(index_dir))
    archive = _ARCHIVES.get(key)
    if archive is None:
        archive = _ARCHIVES[key] = SceneArchive(key)
    return archive


def imread(archive, path: str, flags: int):
    if archive is not None:
        data = archive.read_bytes(path)
        if data is not None:
            return cv2.imdecode(np.frombuffer(data, np.uint8), flags)
        archive.note_miss(path)
    return cv2.imread(path, flags)


def path_exists(archive, path: str) -> bool:
    return (archive is not None and archive.contains(path)) or osp.exists(path)


def path_isdir(archive, path: str) -> bool:
    return osp.isdir(path) or (archive is not None and archive.isdir(path))
