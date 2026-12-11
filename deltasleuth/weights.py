"""Lazy, name-indexed access to the tensors of a safetensors checkpoint.

A checkpoint is either a single ``.safetensors`` file or a directory holding
one or more shards. Only headers are read up front; tensor data is loaded one
tensor at a time, so models much larger than RAM can be audited.
"""
import json
import mmap
import os
import struct


class TensorStore:
    def __init__(self, path, exclude=()):
        self.path = path
        exclude = {os.path.realpath(x) for x in exclude}
        self.index = {}       # name -> (file, dtype, shape, begin, end)  absolute byte offsets
        self.metadata = {}    # file -> __metadata__
        files = []
        if os.path.isdir(path):
            for root, dirs, fs in os.walk(path):
                dirs[:] = [d for d in dirs if not d.startswith(".")]
                files += [os.path.join(root, f) for f in sorted(fs) if f.endswith(".safetensors")]
        elif path.endswith(".safetensors"):
            files = [path]
        files = [f for f in files if os.path.realpath(f) not in exclude]
        if not files:
            raise FileNotFoundError(f"no .safetensors files under {path}")
        self.files = files
        for f in files:
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(n))
            self.metadata[f] = hdr.pop("__metadata__", None) or {}
            for name, v in hdr.items():
                b, e = v["data_offsets"]
                if name in self.index:
                    continue  # first occurrence wins (e.g. nested helper files)
                self.index[name] = (f, v["dtype"], tuple(v["shape"]), 8 + n + b, 8 + n + e)
        self._maps = {}
        self._handles = {}

    def names(self):
        return list(self.index)

    def info(self, name):
        f, dtype, shape, b, e = self.index[name]
        return {"file": f, "dtype": dtype, "shape": shape, "nbytes": e - b}

    def _map(self, f):
        if f not in self._maps:
            fh = open(f, "rb")
            self._maps[f] = (fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ))
        return self._maps[f][1]

    def raw(self, name):
        """Zero-copy view of the tensor's bytes."""
        f, _, _, b, e = self.index[name]
        return memoryview(self._map(f))[b:e]

    def load(self, name, device="cpu"):
        """Tensor in its on-disk dtype."""
        from safetensors import safe_open
        f = self.index[name][0]
        if f not in self._handles:
            self._handles[f] = safe_open(f, framework="pt")
        return self._handles[f].get_tensor(name).to(device)

    def close(self):
        for fh, m in self._maps.values():
            m.close()
            fh.close()
        self._maps.clear()
        self._handles.clear()


def bytes_equal(a, b, chunk=1 << 26):
    if len(a) != len(b):
        return False
    for i in range(0, len(a), chunk):
        if a[i:i + chunk] != b[i:i + chunk]:
            return False
    return True
