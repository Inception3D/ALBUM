import struct
import zlib
from pathlib import Path

import numpy as np


def read_depth(path):
    data = Path(path).read_bytes()
    if data[:8] != b"\x76\x2f\x31\x01\x02\x00\x00\x00":
        raise ValueError("Expected scanline OpenEXR v2")
    pos, attrs = 8, {}
    while data[pos]:
        end = data.index(0, pos)
        name = data[pos:end].decode("ascii")
        pos = end + 1
        end = data.index(0, pos)
        kind = data[pos:end]
        pos = end + 1
        size = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        attrs[name] = (kind, data[pos:pos + size])
        pos += size
    pos += 1
    channels = attrs["channels"][1]
    end = channels.index(0)
    pixel_type = struct.unpack_from("<i", channels, end + 1)[0]
    if channels[end + 17:] != b"\x00" or pixel_type not in (1, 2):
        raise ValueError("Expected one HALF or FLOAT depth channel")
    if attrs["compression"][1] != b"\x03":
        raise ValueError("Expected ZIP (16 scanline) compression")
    x0, y0, x1, y1 = struct.unpack("<4i", attrs["dataWindow"][1])
    width, height = x1 - x0 + 1, y1 - y0 + 1
    dtype = np.dtype("<f2" if pixel_type == 1 else "<f4")
    image = np.empty((height, width), dtype=np.float32)
    for block in range((height + 15) // 16):
        offset = struct.unpack_from("<Q", data, pos + 8 * block)[0]
        y, size = struct.unpack_from("<iI", data, offset)
        payload = data[offset + 8:offset + 8 + size]
        rows = min(16, height - (y - y0))
        expected = rows * width * dtype.itemsize
        if len(payload) < expected:
            predicted = np.frombuffer(zlib.decompress(payload), dtype=np.uint8)
            if predicted.size != expected:
                raise ValueError("Invalid depth ZIP block length")
            deltas = predicted.astype(np.int64) - 128
            deltas[0] = predicted[0]
            shuffled = np.cumsum(deltas).astype(np.uint8)
            raw = np.empty(expected, dtype=np.uint8)
            mid = (expected + 1) // 2
            raw[::2], raw[1::2] = shuffled[:mid], shuffled[mid:]
            payload = raw.tobytes()
        elif len(payload) != expected:
            raise ValueError("Invalid uncompressed depth block")
        image[y - y0:y - y0 + rows] = np.frombuffer(payload, dtype=dtype).reshape(rows, width)
    return image, attrs, pixel_type


def write_half(path, depth, attrs):
    attrs = dict(attrs)
    channel = attrs["channels"][1]
    end = channel.index(0)
    attrs["channels"] = (b"chlist", channel[:end + 1] + struct.pack("<i", 1) + channel[end + 5:])
    header = bytearray(b"\x76\x2f\x31\x01\x02\x00\x00\x00")
    for name, (kind, payload) in attrs.items():
        header.extend(name.encode() + b"\x00" + kind + b"\x00" + struct.pack("<I", len(payload)) + payload)
    header.append(0)
    if np.any(np.isnan(depth)) or np.any(depth < 0):
        raise ValueError("Depth contains NaN or negative distance")
    depth = np.where(depth > 65504, np.inf, depth).astype("<f2")
    _, y0, _, _ = struct.unpack("<4i", attrs["dataWindow"][1])
    blocks = []
    for y in range(0, depth.shape[0], 16):
        raw = depth[y:y + 16].tobytes()
        values = np.frombuffer(raw, dtype=np.uint8)
        shuffled = np.concatenate((values[::2], values[1::2]))
        predicted = shuffled.copy()
        predicted[1:] = (shuffled[1:].astype(np.int16) - shuffled[:-1] + 128).astype(np.uint8)
        compressed = zlib.compress(predicted.tobytes(), 4)
        payload = compressed if len(compressed) < len(raw) else raw
        blocks.append(struct.pack("<iI", y0 + y, len(payload)) + payload)
    offset = len(header) + 8 * len(blocks)
    table = bytearray()
    for block in blocks:
        table.extend(struct.pack("<Q", offset))
        offset += len(block)
    Path(path).write_bytes(header + table + b"".join(blocks))


def ensure_half(path):
    depth, attrs, pixel_type = read_depth(path)
    if pixel_type != 1:
        temporary = Path(path).with_suffix(".half.tmp")
        write_half(temporary, depth, attrs)
        temporary.replace(path)
    return depth
