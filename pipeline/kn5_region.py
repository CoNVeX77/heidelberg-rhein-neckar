"""Blockdateien zu Regionsdateien zusammenlegen.

Anlass: Layout komplett lädt 347 volle Blöcke, jeder bringt dieselben ~48 Materialien und Texturen mit (16.719 Materialien, davon ~2.000 verschieden). Layout heidelberg (56 Blöcke) läuft
offline mit ~120 fps, komplett mit ~70 – obwohl die Netze schon zusammengefasst sind (kn5_merge).

Eine Regionsdatei enthält alle Blöcke einer 8-km-Kachel, die in GENAU denselben Layouts vorkommen. Texturen und
Materialien werden über die Blöcke hinweg einmal abgelegt (gleicher Name + gleicher Inhalt). Gleicher Name mit anderem
Inhalt bekommt einen Zusatz (~2, ~3 …). Die Netze bleiben wie im Block (nur Materialnummer umgeschrieben), damit das
Ausblenden je Block erhalten bleibt.

    python kn5_region.py ZIEL.kn5 QUELLE1.kn5 QUELLE2.kn5 …
"""
import hashlib
import struct
import sys
from pathlib import Path

import numpy as np

import kn5_merge
from kn5_merge import _R, _s

REGION_KM = 8


def _head(b):
    """-> (ver, extra, [(name, bytes)], [material dict], Offset nach dem Kopf)"""
    r = _R(b)
    assert r.take(6) == b"sc6969"
    ver = r.u("I")[0]
    extra = r.u("I")[0] if ver > 5 else None
    tex = []
    for _ in range(r.u("i")[0]):
        act = r.u("i")[0]
        name = r.s()
        tex.append((name, act, r.take(r.u("I")[0])))
    mats = []
    for _ in range(r.u("i")[0]):
        m = dict(name=r.s(), shader=r.s())
        m["blend"], m["atest"] = r.u("B?")
        m["depth"] = r.u("i")[0] if ver > 4 else None
        m["props"] = [(r.s(), r.take(4 * 10)) for _ in range(r.u("I")[0])]
        m["samp"] = [(r.s(), r.u("I")[0], r.s()) for _ in range(r.u("I")[0])]
        mats.append(m)
    return ver, extra, tex, mats, r.o


def _mat_bytes(m, ver):
    out = [_s(m["name"]), _s(m["shader"]), struct.pack("<B?", m["blend"], m["atest"])]
    if ver > 4:
        out.append(struct.pack("<i", m["depth"]))
    out.append(struct.pack("<I", len(m["props"])))
    for n, v in m["props"]:
        out += [_s(n), v]
    out.append(struct.pack("<I", len(m["samp"])))
    for n, slot, t in m["samp"]:
        out += [_s(n), struct.pack("<I", slot), _s(t)]
    return b"".join(out)


def combine(dst, srcs):
    """Legt die flachen KN5 srcs zu dst zusammen -> (Materialien vorher, nachher, Texturen vorher, nachher, Netze)."""
    tex_by_name = {}            # Name -> [(md5, neuer Name)]
    tex_out = []                # (Name, aktiv, Bytes)
    mat_key = {}                # Material-Bytes -> Index
    mat_out = []
    mat_names = set()
    nodes = []
    ver0 = extra0 = root0 = None
    mat_in = tex_in = 0
    for src in srcs:
        b = Path(src).read_bytes()
        ver, extra, tex, mats, _ = _head(b)
        p = kn5_merge.parse(b)
        if p is None:
            raise ValueError(f"{src}: nicht flach")
        _, root, meshes = p
        if ver0 is None:
            ver0, extra0, root0 = ver, extra, root
        elif (ver, extra) != (ver0, extra0):
            raise ValueError(f"{src}: KN5-Version {ver}/{extra} statt {ver0}/{extra0}")
        mat_in += len(mats)
        tex_in += len(tex)
        ren = {}
        for name, act, data in tex:
            h = hashlib.md5(data).hexdigest()
            lst = tex_by_name.setdefault(name, [])
            hit = next((nn for hh, nn in lst if hh == h), None)
            if hit is None:
                stem, dot, ext = name.rpartition(".")
                hit = name if not lst else (f"{stem}~{len(lst) + 1}.{ext}" if dot else f"{name}~{len(lst) + 1}")
                lst.append((h, hit))
                tex_out.append((hit, act, data))
            ren[name] = hit
        remap = []
        for m in mats:
            m = dict(m, samp=[(n, slot, ren.get(t, t)) for n, slot, t in m["samp"]])
            key = _mat_bytes(dict(m, name=""), ver)
            idx = None
            for cand in [m["name"]] + [f"{m['name']}~{k}" for k in range(2, 99)]:
                kk = (cand, key)
                if kk in mat_key:
                    idx = mat_key[kk]
                    break
                if cand not in mat_names:
                    mat_names.add(cand)
                    mat_key[kk] = idx = len(mat_out)
                    mat_out.append(dict(m, name=cand))
                    break
            remap.append(idx)
        for m in meshes:
            nodes.append(kn5_merge._mesh_bytes(m["name"], m["v"], m["i"], dict(m, mat=remap[m["mat"]]),
                                               m["lin"], m["lout"]))
    tmp = Path(dst).with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(b"sc6969" + struct.pack("<I", ver0) + (struct.pack("<I", extra0) if ver0 > 5 else b""))
        f.write(struct.pack("<i", len(tex_out)))
        for name, act, data in tex_out:
            f.write(struct.pack("<i", act) + _s(name) + struct.pack("<I", len(data)) + data)
        f.write(struct.pack("<i", len(mat_out)))
        for m in mat_out:
            f.write(_mat_bytes(m, ver0))
        f.write(struct.pack("<I", 1) + _s(Path(dst).stem) + struct.pack("<I?", len(nodes), root0["active"])
                + root0["mat"])
        for nb in nodes:
            f.write(nb)
    tmp.replace(dst)
    return mat_in, len(mat_out), tex_in, len(tex_out), len(nodes)


def plan(layout_files):
    """layout_files: {Layout: [Dateinamen]} -> {Regionsname: [Blockdateien]} für alle block_*.kn5."""
    sig = {}
    for lid, names in layout_files.items():
        for n in names:
            if n.startswith("block_"):
                sig.setdefault(n, set()).add(lid)
    regions = {}
    for n, ls in sig.items():
        e, nn = map(int, n[6:-4].split("_"))
        code = hashlib.md5(",".join(sorted(ls)).encode()).hexdigest()[:4]
        rn = f"region_{code}_{e // REGION_KM * REGION_KM}_{nn // REGION_KM * REGION_KM}.kn5"
        regions.setdefault(rn, []).append(n)
    return {k: sorted(v) for k, v in sorted(regions.items())}



# --- Variante mit Knotenbaum: Blöcke mit Detailknoten (kn5_detailknoten) bleiben als Unterknoten erhalten
def _tree(b, off):
    r = _R(b)
    r.o = off

    def rec():
        cls = r.u("I")[0]
        name = r.s()
        nch, active = r.u("I?")
        if cls == 1:
            mat = r.take(64)
            return dict(cls=1, name=name, active=active, mat=mat, ch=[rec() for _ in range(nch)])
        if cls != 2 or nch != 0:
            raise ValueError(f"Knotenklasse {cls} nicht unterstützt")
        cast, vis, transp = r.u("???")
        nv = r.u("I")[0]
        vb = r.take(nv * 44)
        ni = r.u("I")[0]
        ib = r.take(ni * 2)
        mid = r.u("I")[0]
        tail = r.take(4 + 4 + 4 + 12 + 4 + 1)
        return dict(cls=2, name=name, active=active, flags=(cast, vis, transp), nv=nv, vb=vb, ni=ni, ib=ib, mat=mid,
                    tail=tail)
    root = rec()
    if r.o != len(b):
        raise ValueError("Restbytes nach dem Knotenbaum")
    return root


def _ser(n, remap, out):
    if n["cls"] == 1:
        out.append(struct.pack("<I", 1) + _s(n["name"]) + struct.pack("<I?", len(n["ch"]), n["active"]) + n["mat"])
        for c in n["ch"]:
            _ser(c, remap, out)
    else:
        out.append(struct.pack("<I", 2) + _s(n["name"]) + struct.pack("<I?", 0, n["active"])
                   + struct.pack("<???", *n["flags"]) + struct.pack("<I", n["nv"]) + n["vb"]
                   + struct.pack("<I", n["ni"]) + n["ib"] + struct.pack("<I", remap[n["mat"]]) + n["tail"])


def combine_tree(dst, srcs):
    """Wie combine(), aber jede Quelle bleibt als Unterknoten (Name der Quellwurzel) mit ihrem Baum erhalten."""
    tex_by_name, tex_out, mat_key, mat_out, mat_names = {}, [], {}, [], set()
    roots, ver0, extra0, mat_in, tex_in = [], None, None, 0, 0
    for src in srcs:
        b = Path(src).read_bytes()
        ver, extra, tex, mats, off = _head(b)
        if ver0 is None:
            ver0, extra0 = ver, extra
        elif (ver, extra) != (ver0, extra0):
            raise ValueError(f"{src}: KN5-Version {ver}/{extra} statt {ver0}/{extra0}")
        mat_in += len(mats)
        tex_in += len(tex)
        ren = {}
        for name, act, data in tex:
            h = hashlib.md5(data).hexdigest()
            lst = tex_by_name.setdefault(name, [])
            hit = next((nn for hh, nn in lst if hh == h), None)
            if hit is None:
                stem, dot, ext = name.rpartition(".")
                hit = name if not lst else (f"{stem}~{len(lst) + 1}.{ext}" if dot else f"{name}~{len(lst) + 1}")
                lst.append((h, hit))
                tex_out.append((hit, act, data))
            ren[name] = hit
        remap = []
        for m in mats:
            m = dict(m, samp=[(n, slot, ren.get(t, t)) for n, slot, t in m["samp"]])
            key = _mat_bytes(dict(m, name=""), ver)
            idx = None
            for cand in [m["name"]] + [f"{m['name']}~{k}" for k in range(2, 99)]:
                if (cand, key) in mat_key:
                    idx = mat_key[(cand, key)]
                    break
                if cand not in mat_names:
                    mat_names.add(cand)
                    mat_key[(cand, key)] = idx = len(mat_out)
                    mat_out.append(dict(m, name=cand))
                    break
            remap.append(idx)
        roots.append((_tree(b, off), remap))
    tmp = Path(dst).with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(b"sc6969" + struct.pack("<I", ver0) + (struct.pack("<I", extra0) if ver0 > 5 else b""))
        f.write(struct.pack("<i", len(tex_out)))
        for name, act, data in tex_out:
            f.write(struct.pack("<i", act) + _s(name) + struct.pack("<I", len(data)) + data)
        f.write(struct.pack("<i", len(mat_out)))
        for m in mat_out:
            f.write(_mat_bytes(m, ver0))
        ident = struct.pack("<16f", 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
        f.write(struct.pack("<I", 1) + _s(Path(dst).stem) + struct.pack("<I?", len(roots), True) + ident)
        for root, remap in roots:
            out = []
            _ser(root, remap, out)
            f.write(b"".join(out))
    tmp.replace(dst)
    return mat_in, len(mat_out), tex_in, len(tex_out)

if __name__ == "__main__":
    print(combine(sys.argv[1], sys.argv[2:]))
