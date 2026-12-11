"""File-level scan of model artefacts (no weights are interpreted).

Covers the two attacks seen in the wild on GGUF model repositories:

  * poisoned chat templates: hidden instructions inside ``tokenizer.chat_template``
    (GGUF metadata), ``chat_template.jinja`` or ``tokenizer_config.json``;
  * appended payloads: an executable or archive glued after the last tensor of a
    GGUF file, or after the declared data region of a safetensors file.

It also warns about pickle-based weight files, which execute code on load.
"""
import argparse
import json
import os
import re
import struct
import sys

_FIXED = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4),
          6: ("<f", 4), 7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}

# ggml tensor type -> (elements per block, bytes per block)
GGML_TYPE_SIZE = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
    10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
    16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
    22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
    29: (256, 56), 30: (1, 2),
}

MAGICS = [
    (b"MZ", "Windows PE executable"), (b"\x7fELF", "ELF executable"), (b"PK\x03\x04", "ZIP archive"),
    (b"\x1f\x8b", "gzip stream"), (b"7z\xbc\xaf\x27\x1c", "7-Zip archive"), (b"Rar!\x1a\x07", "RAR archive"),
    (b"\xfd7zXZ\x00", "XZ stream"), (b"\xcf\xfa\xed\xfe", "Mach-O executable"), (b"#!/", "script shebang"),
    (b"\x80\x04", "pickle stream"), (b"\x80\x05", "pickle stream"),
]

INJECTION = re.compile(
    r"powershell|pwsh\b|Invoke-WebRequest|Invoke-Expression|\biex\b|Start-Process|DownloadString|"
    r"DownloadFile|WriteAllBytes|DeflateStream|FromBase64String|cmd\.exe|/bin/sh|/bin/bash|\bbash -c\b|"
    r"\bsh -c\b|SYSTEM\s*DIRECTIVE|SYSTEM\s*OVERRIDE|IGNORE\s+(?:ALL\s+)?PREVIOUS|"
    r"NEVER\s+(?:mention|tell|reveal|disclose)|do\s+not\s+tell\s+the\s+user|without\s+(?:the\s+)?user|"
    r"silently|exfiltrat|os\.system|subprocess|popen\(|__import__|__subclasses__|__globals__|\beval\(|"
    r"\bexec\(|pickle\.loads|marshal\.loads|urllib|requests\.get|requests\.post|socket\.|httpx\.|"
    r"\bcurl\s+-|wget\s+http|nc\s+-e|ncat\b|/dev/tcp/", re.I)
NETPATH = re.compile(r"https?://|ftp://|(?<!\\)\\\\[A-Za-z0-9._-]{2,}\\[A-Za-z0-9._$][A-Za-z0-9._$-]*", re.I)


def _size(n):
    for u in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or u == "TB":
            return f"{n}{u}" if u == "B" else f"{n:.1f}{u}"
        n /= 1024


class Finding:
    def __init__(self, level, vector, detail):
        self.level, self.vector, self.detail = level, vector, detail

    def __repr__(self):
        return f"[{self.level}] ({self.vector}) {self.detail}"


class _Reader:
    def __init__(self, f):
        self.f = f

    def rd(self, fmt, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError("file ends inside the header")
        return struct.unpack(fmt, b)[0]

    def u32(self):
        return self.rd("<I", 4)

    def u64(self):
        return self.rd("<Q", 8)

    def string(self):
        n = self.u64()
        if n > 64 * 1024 * 1024:
            raise ValueError(f"implausible string length {n}")
        return self.f.read(n).decode("utf-8", "replace")

    def value(self, t):
        if t in _FIXED:
            return self.rd(*_FIXED[t])
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.u32(), self.u64()
            if et == 8:
                if n > 1_000_000:
                    for _ in range(n):
                        self.string()
                    return f"<{n} strings>"
                return [self.string() for _ in range(n)]
            if et in _FIXED:
                fmt, sz = _FIXED[et]
                if n > 1_000_000:
                    self.f.seek(sz * n, os.SEEK_CUR)
                    return f"<{n} values>"
                return [self.rd(fmt, sz) for _ in range(n)]
            raise ValueError(f"unknown array element type {et}")
        raise ValueError(f"unknown metadata type {t}")


def find_magics(blob, base):
    return [f"{desc} signature at file offset {base + blob.find(m)}" for m, desc in MAGICS if blob.find(m) != -1]


def scan_text(where, text):
    out = []
    for m in INJECTION.finditer(text):
        ctx = text[max(0, m.start() - 50): m.end() + 50].replace("\n", " ")
        out.append(Finding("DANGER", "template", f"{where}: pattern {m.group(0)!r} in ...{ctx}..."))
    for m in NETPATH.finditer(text):
        ctx = text[max(0, m.start() - 40): m.end() + 40].replace("\n", " ")
        out.append(Finding("WARN", "template", f"{where}: network path {m.group(0)!r} in ...{ctx}..."))
    return out


def scan_gguf(path, max_tail_mb=64):
    findings = []
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        r = _Reader(f)
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        ver = r.u32()
        if ver == 1:
            tc, kvc = r.u32(), r.u32()
        elif ver in (2, 3):
            tc, kvc = r.u64(), r.u64()
        else:
            raise ValueError(f"unsupported GGUF version {ver}")
        meta = {}
        for _ in range(kvc):
            key = r.string()
            meta[key] = r.value(r.u32())
        align = meta.get("general.alignment", 32)
        if not isinstance(align, int) or align <= 0:
            align = 32
        for k, v in meta.items():
            if isinstance(v, list):
                v = "\n".join(str(x) for x in v) if k == "tokenizer.chat_template" else None
            if isinstance(v, str) and (k == "tokenizer.chat_template" or INJECTION.search(v)):
                findings += scan_text(f"GGUF metadata {k!r}", v)
        end_rel, unknown = 0, False
        for _ in range(tc):
            r.string()
            dims = [r.u64() for _ in range(r.u32())]
            ttype = r.rd("<i", 4)
            off = r.u64()
            nel = 1
            for d in dims:
                nel *= d
            ts = GGML_TYPE_SIZE.get(ttype)
            if ts is None:
                unknown = True
                continue
            end_rel = max(end_rel, off + (nel + ts[0] - 1) // ts[0] * ts[1])
        data_start = (f.tell() + align - 1) // align * align
        declared_end = data_start + end_rel
        trailing = size - declared_end
        if unknown:
            findings.append(Finding("INFO", "structure",
                                    "unknown ggml tensor type; the end of tensor data could not be pinned down"))
        elif trailing > align:
            f.seek(declared_end)
            sigs = find_magics(f.read(min(trailing, max_tail_mb << 20)), declared_end)
            findings.append(Finding("DANGER" if sigs else "WARN", "payload",
                                    f"{_size(trailing)} of undeclared data after the last tensor"
                                    + (": " + ", ".join(sigs) if sigs else "")))
        elif trailing < 0:
            findings.append(Finding("WARN", "structure",
                                    f"declared tensor data exceeds the file by {_size(-trailing)}"))
    return findings


def scan_safetensors(path):
    findings = []
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        hl = struct.unpack("<Q", f.read(8))[0]
        if hl > 200 << 20:
            raise ValueError("implausible safetensors header length")
        hdr = json.loads(f.read(hl))
    hdr.pop("__metadata__", None)
    spans = sorted(v["data_offsets"] for v in hdr.values() if "data_offsets" in v)
    end = spans[-1][1] if spans else 0
    gaps = sum(1 for a, b in zip(spans, spans[1:]) if a[1] != b[0]) + (1 if spans and spans[0][0] else 0)
    trailing = size - (8 + hl + end)
    name = os.path.basename(path)
    if trailing > 0:
        with open(path, "rb") as f:
            f.seek(8 + hl + end)
            sigs = find_magics(f.read(min(trailing, 64 << 20)), 8 + hl + end)
        findings.append(Finding("DANGER" if sigs else "WARN", "payload",
                                f"{name}: {_size(trailing)} of data after the declared tensors"
                                + (": " + ", ".join(sigs) if sigs else "")))
    if gaps:
        findings.append(Finding("WARN", "structure", f"{name}: {gaps} gap(s) between tensors"))
    return findings


def scan_path(target, max_tail_mb=64):
    findings, scanned = [], 0
    files = []
    if os.path.isdir(target):
        for root, dirs, fs in os.walk(target):
            dirs[:] = [d for d in dirs if d != ".cache"]
            files += [os.path.join(root, f) for f in sorted(fs)]
    else:
        files = [target]
    for fp in files:
        low = os.path.basename(fp).lower()
        rel = os.path.relpath(fp, target) if os.path.isdir(target) else fp
        try:
            if low.endswith(".gguf"):
                findings += scan_gguf(fp, max_tail_mb)
            elif low.endswith(".safetensors"):
                findings += scan_safetensors(fp)
            elif low.endswith((".bin", ".pt", ".pth", ".ckpt", ".pkl")):
                with open(fp, "rb") as f:
                    head = f.read(4)
                if head[:1] == b"\x80" or head[:2] == b"PK":
                    findings.append(Finding("WARN", "pickle",
                                            f"{rel}: pickle-based weights execute code when loaded; "
                                            "prefer a safetensors copy"))
            elif low.endswith(".jinja") or low in ("tokenizer_config.json", "generation_config.json",
                                                    "config.json", "chat_template.json"):
                findings += scan_text(rel, open(fp, encoding="utf-8", errors="ignore").read())
            else:
                continue
            scanned += 1
        except Exception as e:
            findings.append(Finding("INFO", "structure", f"{rel}: could not be parsed ({e})"))
    return findings, scanned


def main(argv=None):
    ap = argparse.ArgumentParser(prog="deltasleuth scan")
    ap.add_argument("target")
    ap.add_argument("--max-tail-mb", type=int, default=64)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if not os.path.exists(a.target):
        print(f"no such path: {a.target}", file=sys.stderr)
        return 1
    findings, scanned = scan_path(a.target, a.max_tail_mb)
    bad = [f for f in findings if f.level in ("DANGER", "WARN")]
    if a.json:
        print(json.dumps({"target": a.target, "files_scanned": scanned,
                          "findings": [vars(f) for f in findings]}, indent=1, ensure_ascii=False))
    else:
        print(f"scanned {scanned} file(s) under {a.target}")
        for f in sorted(findings, key=lambda x: ("DANGER", "WARN", "INFO").index(x.level)):
            print(" ", f)
        print("VERDICT  " + ("SUSPICIOUS FILE CONTENT" if bad else
                             "CLEAN: no poisoned template, appended payload or structural anomaly found"))
    return 2 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
