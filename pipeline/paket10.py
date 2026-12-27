"""Paket 10. Separater Build, ausschließlich entfernte Luftbilder.
Aufruf aus Projektwurzel mit python -B pipeline/paket10.py
"""
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import shapely
from PIL import Image

import build
import config
import kn5_read
import roads

OUT = Path("build/paket10/variante")
TOP = 4096 * 4096 // 2


def digest(b):
    return hashlib.sha256(b).hexdigest()


def reduce_dds(b):
    if (len(b) != 11184952 or b[:4] != b"DDS " or b[84:88] != b"DXT1"
            or struct.unpack_from("<5I", b, 12) != (4096, 4096, TOP, 0, 13)):
        raise ValueError("Keine vollständige 4096-BC1-Kette")
    head = bytearray(b[:128])
    struct.pack_into("<III", head, 12, 2048, 2048, TOP // 4)
    struct.pack_into("<I", head, 28, 12)
    out = bytes(head) + b[128 + TOP:]
    with Image.open(io.BytesIO(out)) as im:
        im.load()
        assert im.size == (2048, 2048)
    return out


def textures(b):
    if b[:6] != b"sc6969":
        raise ValueError("KN5 erwartet")
    r = kn5_read.R(b)
    r.o = 6
    if r.u("I")[0] > 5:
        r.u("I")
    items = []
    for _ in range(r.u("I")[0]):
        r.u("I")
        name = r.s()
        n = r.u("I")[0]
        items.append((name, r.o, n))
        r.o += n
    return items, r.o


def stage(src, tree, protect):
    b = src.read_bytes()
    items, tail = textures(b)
    patches = []
    for name, pos, size in items:
        match = re.fullmatch(r"dop_(\d+)_(\d+)\.dds", name)
        if not match or size != 11184952:
            continue
        x, y = map(int, match.groups())
        if (x, y) in protect:
            continue
        box = shapely.box(x*1000, y*1000, x*1000+1000, y*1000+1000)
        dist = box.distance(tree.geometries[tree.nearest(box)])
        if dist > 300:
            patches.append((pos, size, name, dist))
    if not patches:
        return
    out = bytearray(b)
    for pos, size, name, dist in reversed(patches):
        dds = reduce_dds(b[pos:pos+size])
        out[pos-4:pos+size] = struct.pack("<I", len(dds)) + dds
    dest = OUT / src.name
    dest.write_bytes(out)
    new = dest.read_bytes()
    check, end = textures(new)
    assert new == out and b[tail:] == new[end:]
    assert len(b)-len(new) == TOP*len(patches)
    by_pos = {v[0] for v in patches}
    for (name, p, n), (other, q, m) in zip(items, check, strict=True):
        assert name == other
        if p in by_pos:
            assert new[q+128:q+m] == b[p+128+TOP:p+n]
        else:
            assert new[q:q+m] == b[p:p+n]
    kn5_read.read(dest)
    return dict(block=src.name, before=digest(b), after=digest(new),
                bytes_saved=len(b)-len(new), tiles={i: round(d, 2) for _, _, i, d in patches})


def main():
    if not __debug__:
        raise RuntimeError("Prüfungen benötigen Python ohne -O")
    track = config.AC_ROOT / "content" / "tracks" / config.TRACK_NAME
    models = (track / "models_komplett.ini").read_text(encoding="utf-8-sig")
    files = sorted(set(re.findall(r"(?im)^FILE=(block_\d+_\d+\.kn5)\s*$", models)))
    protect = build.CORE_TILES | build.DOP_2048_EXTRA | set(map(
        tuple, json.loads(Path("data/osm/detail_tiles.json").read_text())))
    tree = shapely.STRtree([r["line"] for r in roads.load_roads() if not r["tunnel"]])
    OUT.mkdir(parents=True, exist_ok=True)
    records = [v for file in files if (v := stage(track / file, tree, protect))]
    assert records
    (OUT / "manifest.json").write_text(json.dumps(records, indent=2))
    print(len(files), "Blöcke geprüft,", len(records), "geändert,",
          sum(len(r["tiles"]) for r in records), "Kacheln,",
          sum(r["bytes_saved"] for r in records)//1048576, "MiB gespart")


if __name__ == "__main__":
    main()
