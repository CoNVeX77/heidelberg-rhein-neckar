"""Netze fertiger KN5-Dateien zusammenfassen.

Anlass: Die Bildzeit wächst mit der
GESAMTZAHL der Netze der Szene, auch wenn sie weit außer Sicht liegen (~0,3 µs je Netz und Bild; Layout heidelberg
22.816 Netze 150 fps, komplett 44.105 Netze ~75 fps, beide offline). Die Objektdateien waren in 1-km-Zellen zerlegt
(z. B. signs.kn5: 6.305 Netze à ~72 Dreiecke), die Blöcke je Material in vier Zellen.

Vorgehen ohne Neubau: Kopf (Texturen + Materialien) bytegleich übernehmen, die flachen Netzknoten unter der Wurzel
nach (Material, Schatten, sichtbar, transparent, Ebene, renderbar, LOD-Grenzen, Physik-Präfix, Zelle) gruppieren und
zu Netzen bis VERT_LIMIT Ecken zusammenlegen. Physiknetze behalten ihren Präfix (1ROAD, 1GRASS, …), weil AC die
Oberfläche am Namen erkennt. Dateien mit verschachtelten Knoten oder Dummies bleiben unverändert.

    python kn5_merge.py QUELLE.kn5 ZIEL.kn5 [--zelle 3000]     # eine Datei (ohne --zelle: ganze Datei eine Zelle)
    python kn5_merge.py --stats DATEI.kn5                       # Netze/Gruppen zählen
"""
import re
import struct
import sys
from pathlib import Path

import numpy as np

VERT_LIMIT = 65000
TRI_LIMIT = 60000


class _R:
    def __init__(self, b):
        self.b, self.o = b, 0

    def take(self, n):
        v = self.b[self.o:self.o + n]
        self.o += n
        return v

    def u(self, f):
        return struct.unpack_from("<" + f, self.take(struct.calcsize("<" + f)))

    def s(self):
        n = self.u("I")[0]
        return self.take(n).decode("utf-8")


def _s(s):
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def parse(b):
    """-> (kopf_bytes, root dict, [mesh dict]) oder None, wenn die Knotenstruktur nicht flach ist."""
    r = _R(b)
    assert r.take(6) == b"sc6969"
    ver = r.u("I")[0]
    if ver > 5:
        r.u("I")
    for _ in range(r.u("i")[0]):
        r.u("i")
        r.s()
        r.take(r.u("I")[0])
    for _ in range(r.u("i")[0]):
        r.s(); r.s()
        r.u("B?")
        if ver > 4:
            r.u("i")
        for _ in range(r.u("I")[0]):
            r.s(); r.u("f2f3f4f")
        for _ in range(r.u("I")[0]):
            r.s(); r.u("I"); r.s()
    head = b[:r.o]
    cls = r.u("I")[0]
    if cls != 1:
        return None
    rname = r.s()
    nch, ractive = r.u("I?")
    rmat = r.take(64)
    meshes = []
    for _ in range(nch):
        cls = r.u("I")[0]
        name = r.s()
        sub, active = r.u("I?")
        if cls != 2 or sub != 0:
            return None
        cast, vis, transp = r.u("???")
        nv = r.u("I")[0]
        vb = np.frombuffer(r.take(nv * 44), np.float32).reshape(nv, 11)
        ni = r.u("I")[0]
        ib = np.frombuffer(r.take(ni * 2), np.uint16).reshape(-1, 3)
        mid, layer, lin, lout = r.u("IIff")
        cx, cy, cz, rad, rend = r.u("3ff?")
        meshes.append(dict(name=name, active=active, cast=cast, vis=vis, transp=transp, v=vb, i=ib, mat=mid,
                           layer=layer, lin=lin, lout=lout, c=(cx, cy, cz), rad=rad, rend=rend))
    if r.o != len(b):
        return None
    return head, dict(name=rname, active=ractive, mat=rmat), meshes


def _prefix(name):
    """Physik-Präfix (Ziffer + Oberflächenschlüssel bis zum ersten '_'), sonst ''."""
    m = re.match(r"^(\d+[A-Za-z0-9]*?)(_|$)", name)
    return m.group(1) if m else ""


def _mesh_bytes(name, vb, ib, m0, lin, lout):
    p = vb[:, 0:3]
    lo, hi = p.min(0), p.max(0)
    center = (lo + hi) / 2
    radius = float(np.linalg.norm(hi - lo) / 2) + 0.01
    if lout > 0 and lin == 0:
        reach = float(np.max(np.hypot(p[:, 0] - center[0], p[:, 2] - center[2])))
        lout = max(lout, reach + 300.0)
    return b"".join([
        struct.pack("<I", 2), _s(name), struct.pack("<I????", 0, m0["active"], m0["cast"], m0["vis"], m0["transp"]),
        struct.pack("<I", len(vb)), np.ascontiguousarray(vb, np.float32).tobytes(),
        struct.pack("<I", ib.size), np.ascontiguousarray(ib, np.uint16).tobytes(),
        struct.pack("<IIff3ff?", m0["mat"], m0["layer"], lin, lout, *center.tolist(), radius, m0["rend"])])


def merge(meshes, cell=None):
    """Gruppiert und legt zusammen -> Liste von Knoten-Bytes."""
    groups = {}
    for m in meshes:
        x, z = m["c"][0], m["c"][2]
        ck = (int(np.floor(x / cell)), int(np.floor(z / cell))) if cell else (0, 0)
        lb = 0 if m["lout"] <= 0 else int(round(m["lout"] / 500.0))        # Sichtweite grob gleich halten
        key = (m["mat"], m["active"], m["cast"], m["vis"], m["transp"], m["layer"], m["rend"],
               round(m["lin"], 1), lb, _prefix(m["name"]), ck)
        groups.setdefault(key, []).append(m)
    out = []
    for key, ms in groups.items():
        if len(ms) == 1:
            m = ms[0]
            out.append(_mesh_bytes(m["name"], m["v"], m["i"], m, m["lin"], m["lout"]))
            continue
        # räumlich sortieren (Zeilen à 250 m), damit Teilstücke kompakt bleiben
        ms.sort(key=lambda m: (int(np.floor(m["c"][2] / 250.0)), m["c"][0]))
        lin = ms[0]["lin"]
        lout = 0.0 if any(m["lout"] <= 0 for m in ms) else max(m["lout"] for m in ms)
        base = ms[0]["name"]
        k = 0
        cur_v, cur_i, nv, nt = [], [], 0, 0

        def flush():
            nonlocal cur_v, cur_i, nv, nt, k
            if not cur_v:
                return
            out.append(_mesh_bytes(f"{base}_m{k}", np.vstack(cur_v), np.vstack(cur_i), ms[0], lin, lout))
            k += 1
            cur_v, cur_i, nv, nt = [], [], 0, 0
        for m in ms:
            if nv + len(m["v"]) > VERT_LIMIT or nt + len(m["i"]) > TRI_LIMIT:
                flush()
            cur_v.append(m["v"])
            cur_i.append(m["i"].astype(np.uint32) + nv)
            nv += len(m["v"])
            nt += len(m["i"])
        flush()
    return out


def merge_file(src, dst, cell=None):
    b = Path(src).read_bytes()
    p = parse(b)
    if p is None:
        Path(dst).write_bytes(b)
        return None
    head, root, meshes = p
    nodes = merge(meshes, cell)
    with open(dst, "wb") as f:
        f.write(head)
        f.write(struct.pack("<I", 1) + _s(root["name"]) + struct.pack("<I?", len(nodes), root["active"]) + root["mat"])
        for nb in nodes:
            f.write(nb)
    return len(meshes), len(nodes)



# --- Zwischenspeicher für make_track -------------------------------------------------------------
# Zusammengefasste Dateien liegen in build/kn5_merged/<name>. Neu zusammengefasst wird nur, wenn die Quelle neuer ist.
# Nach Änderungen an merge() den Ordner build/kn5_merged leeren, sonst bleiben alte Ergebnisse stehen.
MERGE_OBJECTS = {"signs.kn5": 5000.0, "guardrails.kn5": 5000.0, "lamps.kn5": 5000.0, "benches.kn5": 5000.0,
                 "parks.kn5": 5000.0, "motorway_details.kn5": 5000.0, "sites.kn5": 5000.0,
                 "neckar_water.kn5": 5000.0, "tunnels.kn5": 5000.0}


def cell_for(name):
    """Zelle für eine Datei: Blöcke/Fernsicht ganz (None), Objektdateien 5 km, sonst -1 = nicht zusammenfassen."""
    if name.startswith(("block_", "far_")):
        return None
    return MERGE_OBJECTS.get(name, -1)


def _job(a):
    src, out, cell = a
    tmp = out.with_suffix(".tmp")
    merge_file(src, tmp, cell)
    tmp.replace(out)
    return out.name


def cache_many(srcs, cache_dir, procs=6):
    """Fasst veraltete Quellen parallel in cache_dir zusammen -> {Quellpfad: Pfad zum Kopieren}."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    res, todo = {}, []
    for s in map(Path, srcs):
        cell = cell_for(s.name)
        if cell == -1:
            res[s] = s
            continue
        out = cache_dir / s.name
        res[s] = out
        if not out.exists() or out.stat().st_mtime < s.stat().st_mtime:
            todo.append((s, out, cell))
    if todo:
        print(f"kn5_merge: {len(todo)} Dateien zusammenfassen …", flush=True)
        if len(todo) == 1:
            _job(todo[0])
        else:
            from multiprocessing import Pool
            with Pool(procs) as pool:
                for _ in pool.imap_unordered(_job, todo):
                    pass
    return res

if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--stats":
        p = parse(Path(a[1]).read_bytes())
        print("nicht flach" if p is None else f"{len(p[2])} Netze")
    else:
        cell = float(a[a.index("--zelle") + 1]) if "--zelle" in a else None
        print(merge_file(a[0], a[1], cell))
