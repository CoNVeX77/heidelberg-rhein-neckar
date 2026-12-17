"""Unabhängiger KN5-Leser zur Kontrolle (Format v5/v6) + OBJ-Export."""
import struct
import sys
from pathlib import Path

import numpy as np


class R:
    def __init__(self, b):
        self.b, self.o = b, 0

    def take(self, n):
        v = self.b[self.o:self.o + n]
        self.o += n
        return v

    def u(self, f):
        s = struct.calcsize(f)
        return struct.unpack("<" + f, self.take(s))

    def s(self):
        n = self.u("I")[0]
        return self.take(n).decode("utf-8")


def read(path):
    r = R(Path(path).read_bytes())
    assert r.take(6) == b"sc6969"
    ver = r.u("I")[0]
    if ver > 5:
        r.u("I")
    tex = []
    for _ in range(r.u("i")[0]):
        r.u("i")
        name = r.s()
        n = r.u("I")[0]
        tex.append((name, r.take(n)))
    mats = []
    for _ in range(r.u("i")[0]):
        name, shader = r.s(), r.s()
        r.u("B?")
        if ver > 4:
            r.u("i")
        props = {}
        for _ in range(r.u("I")[0]):
            pn = r.s()
            props[pn] = r.u("f2f3f4f")
        texs = {}
        for _ in range(r.u("I")[0]):
            sn = r.s()
            r.u("I")
            texs[sn] = r.s()
        mats.append(dict(name=name, shader=shader, props=props, tex=texs))
    meshes, dummies = [], []

    def node(depth=0):
        cls = r.u("I")[0]
        name = r.s()
        nch = r.u("I")[0]
        r.u("?")
        if cls == 1:
            m = np.array(r.u("16f")).reshape(4, 4)
            dummies.append((name, m))
        elif cls == 2:
            cast, visible, transparent = r.u("???")
            nv = r.u("I")[0]
            vertex_offset = r.o
            vb = np.frombuffer(r.take(nv * 44), np.float32).reshape(nv, 11)
            ni = r.u("I")[0]
            ib = np.frombuffer(r.take(ni * 2), np.uint16).reshape(-1, 3)
            mid, layer, lin, lout = r.u("IIff")
            cx, cy, cz, rad, rend = r.u("3ff?")
            meshes.append(dict(name=name, v=vb, i=ib, mat=mid, lod_in=lin, lod_out=lout, vertex_offset=vertex_offset,
                               center=(cx, cy, cz), radius=rad, visible=visible, renderable=rend,
                               transparent=transparent, cast_shadows=cast))
        else:
            raise ValueError(f"Knotentyp {cls}")
        for _ in range(nch):
            node(depth + 1)

    node()
    assert r.o == len(r.b), f"Rest {len(r.b) - r.o} Bytes"
    return tex, mats, meshes, dummies


if __name__ == "__main__":
    for p in sys.argv[1:]:
        tex, mats, meshes, dummies = read(p)
        nv = sum(len(m["v"]) for m in meshes)
        nt = sum(len(m["i"]) for m in meshes)
        bad = sum(int((m["i"].max() >= len(m["v"]))) for m in meshes)
        print(f"{Path(p).name}: OK  tex={len(tex)} mats={len(mats)} meshes={len(meshes)} "
              f"dummies={len(dummies)} verts={nv:,} tris={nt:,} badIdx={bad}")
