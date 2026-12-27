"""Read complete entries from a zip archive that is still being downloaded.

The archive is opened read-only. Local file headers are walked in order; an entry is
yielded only if its full compressed payload is already on disk and its CRC-32 verifies
after decompression. Supports Zip64 sizes (extra field 0x0001), STORED and DEFLATE.
Entries whose sizes live in a trailing data descriptor (flag bit 3) are not supported
and stop the walk (the caller then waits for the finished archive).
"""

from __future__ import annotations

import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

LOCAL_SIG = 0x04034B50


@dataclass(frozen=True)
class Entry:
    name: str
    method: int
    crc32: int
    csize: int
    usize: int
    data_offset: int


def iter_complete_entries(path: str | os.PathLike) -> Iterator[Entry]:
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        off = 0
        while True:
            f.seek(off)
            h = f.read(30)
            if len(h) < 30:
                return
            sig, _ver, flag, meth, _t, _d, crc, cs, us, nl, el = struct.unpack("<IHHHHHIIIHH", h)
            if sig != LOCAL_SIG:
                return
            if flag & 0x08:
                raise NotImplementedError("data-descriptor entries not supported")
            name = f.read(nl).decode("utf-8")
            extra = f.read(el)
            j = 0
            while j + 4 <= len(extra):
                hid, hs = struct.unpack("<HH", extra[j : j + 4])
                if hid == 0x0001:
                    vals = extra[j + 4 : j + 4 + hs]
                    k = 0
                    if us == 0xFFFFFFFF:
                        (us,) = struct.unpack("<Q", vals[k : k + 8])
                        k += 8
                    if cs == 0xFFFFFFFF:
                        (cs,) = struct.unpack("<Q", vals[k : k + 8])
                        k += 8
                j += 4 + hs
            data_off = off + 30 + nl + el
            if data_off + cs > size:
                return
            yield Entry(name, meth, crc, cs, us, data_off)
            off = data_off + cs


def read_entry(path: str | os.PathLike, e: Entry) -> bytes:
    with open(path, "rb") as f:
        f.seek(e.data_offset)
        raw = f.read(e.csize)
    if e.method == 0:
        data = raw
    elif e.method == 8:
        data = zlib.decompress(raw, -15)
    else:
        raise NotImplementedError(f"compression method {e.method}")
    if len(data) != e.usize or (zlib.crc32(data) & 0xFFFFFFFF) != e.crc32:
        raise ValueError(f"CRC/size mismatch for {e.name}")
    return data


def extract_complete(path: str | os.PathLike, out_dir: str | os.PathLike, limit: int | None = None) -> list[str]:
    """Extract up to `limit` verified complete file entries; skip ones already present."""
    out = Path(out_dir)
    done = []
    for e in iter_complete_entries(path):
        if e.name.endswith("/"):
            continue
        if ".." in Path(e.name).parts or Path(e.name).is_absolute():
            raise ValueError(f"unsafe path in archive: {e.name}")
        dst = out / e.name
        if not (dst.exists() and dst.stat().st_size == e.usize):
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            tmp.write_bytes(read_entry(path, e))
            os.replace(tmp, dst)
        done.append(e.name)
        if limit is not None and len(done) >= limit:
            break
    return done
