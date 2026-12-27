"""Reads and writes .glb files: as much of glTF 2.0 as a character needs, with nothing but numpy."""

import json
import struct
from pathlib import Path
import numpy as np

KINDS = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class Glb:
    """a file that has been read: `json`, and `array(i)` for its numbers"""

    def __init__(self, file):
        """file: a path, or the bytes of the file"""
        self.path = None if isinstance(file, (bytes, bytearray, memoryview)) else Path(file)
        data = self.data = self.path.read_bytes() if self.path else bytes(file)
        if data[:4] != b"glTF":
            raise ValueError(f"{self.path or 'this'} is no .glb file")
        self.json, self.bin, at = None, b"", 12
        while at < len(data):
            size, kind = struct.unpack_from("<II", data, at)
            part = data[at + 8 : at + 8 + size]
            if kind == 0x4E4F534A:
                self.json = json.loads(part)
            elif kind == 0x004E4942:
                self.bin = part
            at += 8 + size
        if any("uri" in b for b in self.json.get("buffers", ())):
            raise ValueError("the numbers of this file lie in a second file; export it as one .glb")

    def array(self, i):
        a = self.json["accessors"][i]
        if "sparse" in a or "bufferView" not in a:
            raise ValueError("sparse numbers are not supported")
        v, kind, wide = self.json["bufferViews"][a["bufferView"]], np.dtype(KINDS[a["componentType"]]), WIDE[a["type"]]
        start, step = v.get("byteOffset", 0) + a.get("byteOffset", 0), v.get("byteStride", kind.itemsize * wide)
        raw = np.frombuffer(self.bin, np.uint8, count=step * (a["count"] - 1) + kind.itemsize * wide, offset=start)
        rows = np.lib.stride_tricks.as_strided(raw, (a["count"], kind.itemsize * wide), (step, 1))
        out = np.ascontiguousarray(rows).view(kind).reshape(a["count"], wide)
        if a.get("normalized"):
            out = np.maximum(out / np.float32(np.iinfo(kind).max), -1)
        return out[:, 0] if wide == 1 else out


class Writer:
    """collects arrays, then writes them together with their description"""

    def __init__(self):
        self.bin, self.views, self.accessors = bytearray(), [], []

    def add(self, a, normalized=False, target=None):
        a = np.ascontiguousarray(a)
        code = next(k for k, v in KINDS.items() if v == a.dtype)
        shape = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4", 16: "MAT4"}[a.shape[1] if a.ndim > 1 else 1]
        self.bin += b"\0" * (-len(self.bin) % 4)
        view = dict(buffer=0, byteOffset=len(self.bin), byteLength=a.nbytes)
        if target:
            view["target"] = target
        acc = dict(bufferView=len(self.views), componentType=code, count=len(a), type=shape)
        if normalized:
            acc["normalized"] = True
        if a.dtype == np.float32 and shape == "VEC3":
            acc.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        self.bin += a.tobytes()
        self.views.append(view)
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def save(self, path, **rest):
        self.bin += b"\0" * (-len(self.bin) % 4)
        head = dict(asset=dict(version="2.0"), buffers=[dict(byteLength=len(self.bin))], bufferViews=self.views, accessors=self.accessors)
        head.update(rest)
        text = json.dumps(head, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 4)
        with open(path, "wb") as f:
            f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(self.bin)))
            f.write(struct.pack("<II", len(text), 0x4E4F534A) + text)
            f.write(struct.pack("<II", len(self.bin), 0x004E4942) + self.bin)
