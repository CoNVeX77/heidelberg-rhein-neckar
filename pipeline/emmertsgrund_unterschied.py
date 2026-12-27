"""Unterschied zweier Blockbauten als Zusatzmodell.

Jeder Block wird ohne und mit den neuen Straßen gebaut (emmertsgrund_bau.py). Dreiecke, die nur „mit“ hat, kommen in
emmertsgrund_strassen.kn5, Dreiecke, die nur „ohne“ hat, werden im fertigen Block per Indexliste ausgeblendet. So bleiben
Eckpunkte und Dateiaufbau der Blöcke, wie sie sind, und Fahrbahn und Gelände liegen nirgends doppelt.

    python emmertsgrund_unterschied.py KARTENORDNER BAU ZIEL    -> ZIEL/emmertsgrund_strassen.kn5, ZIEL/weg.pkl
"""
import pickle
import re
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import kn5_read
from emmertsgrund_netz import BLOECKE, hoehe_gleich
from kn5 import HEADER, IDENTITY, KN5, _matrix, _s

TOL = 0.004                 # m, zwei Läufe desselben Baus sind gleich
ECKE = 0.06                 # m, gemessen: Rundung bis 0,05 m, wirklich andere Dreiecke ab 0,128 m
SICHT = 1900.0              # Gelände der Blöcke ist bis 1007 m ab Netzmitte zu sehen, die Flicken müssen länger halten
ZELLE = 500.0


def merkmal(t):
    """Dreiecke (n, 3, 3) -> Schwerpunkt und sortierte Seitenlängen"""
    t = np.asarray(t, float)
    e = np.sort(np.stack([np.linalg.norm(t[:, i] - t[:, (i + 1) % 3], axis=1) for i in range(3)], 1), 1)
    return np.c_[t.mean(1), e]


def ecken_gleich(a, b):
    """Dreiecke a, b (n, 3, 3): liegt jede Ecke von a auf einer Ecke von b (ECKE)?"""
    d = np.linalg.norm(np.asarray(a, float)[:, :, None] - np.asarray(b, float)[:, None], axis=3)
    return (d.min(2).max(1) < ECKE) & (d.min(1).max(1) < ECKE)


def art(name):
    m = re.match(r"(.+?)_(?:block_\d+_\d+|\d{3}_\d{4})", name)
    return m.group(1) if m else name


def netze(p):
    """-> {(Art, Material, sichtbar): [Eckpunktzeilen (n, 3, 11), Netzangaben]}, Fernnetze bleiben weg"""
    _, M, B, _ = kn5_read.read(p)
    r = {}
    for m in B:
        if len(m["i"]) and not m["name"].startswith("far"):
            k = art(m["name"]), M[m["mat"]]["name"], m["renderable"]
            t = m["v"][m["i"]]
            q = t[:, :, :3].astype(float)
            t = t[np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) > 1e-7]            # auf einen Punkt gezogene Wände
            if len(t):
                r.setdefault(k, [[], m])[0].append(t)
    return {k: (np.concatenate(v[0]), v[1]) for k, v in r.items()}


def ferngelaende(live, ohne, mit, name):
    """Grobes Gelände (ab 450 m zur Blockmitte zu sehen, liegt 2 m tiefer): mit neuen Straßen bekommt es dort Schneisen, sonst ragt es am
    Hang durch die Fahrbahn. -> (weg, neu, Netz). Was im fertigen Block schon fehlt, bleibt weg."""
    def netz(p):
        m = next(m for m in kn5_read.read(p)[2] if m["name"].startswith("far_"))
        return m["v"][m["i"]], m
    (l, _), (a, m), (b, _) = netz(live), netz(ohne), netz(mit)
    f, g, h = (merkmal(x[:, :, :3]) for x in (l, a, b))
    alt, dazu = cKDTree(h).query(g)[0] > .02, cKDTree(g).query(h)[0] > .02
    fehlt = cKDTree(f).query(g)[0] > .03
    if fehlt.any():
        dazu &= cKDTree(a[fehlt][:, :, [0, 2]].mean(1)).query(b[:, :, [0, 2]].mean(1))[0] > .1
    return a[alt & ~fehlt], b[dazu], m


def unterschied(a, b, tol=TOL):
    """-> (nur a, nur b) als {Schlüssel: (Zeilen, Netz)}. Gleiches Merkmal reicht nicht: ein gespiegeltes oder gedrehtes Dreieck mit gleichem
    Schwerpunkt und gleichen Seiten galt als altes und fehlte, das alte blieb stehen (Löcher im Belag, 24.12.). Deshalb zählen auch die Ecken
    und an den Knoten mit ANBINDUNG gleich deren Höhe (gekipptes Dreieck mit gleichem Schwerpunkt, 25.12.)."""
    na, nb = {}, {}
    for k in sorted(set(a) | set(b)):                                   # feste Reihenfolge, sonst hängt die Datei am Hash-Startwert
        ta, tb = (x[k][0][:, :, :3] if k in x else np.zeros((0, 3, 3)) for x in (a, b))
        for f, g, x, z in ((ta, tb, a, na), (tb, ta, b, nb)):
            if len(f):
                w = np.ones(len(f), bool)
                if len(g):
                    d, j = cKDTree(merkmal(g)).query(merkmal(f), k=min(4, len(g)), distance_upper_bound=tol)
                    for d1, j1 in zip(d.reshape(len(f), -1).T, j.reshape(len(f), -1).T):
                        q = np.flatnonzero(d1 <= tol)
                        w[q[ecken_gleich(f[q], g[j1[q]]) & hoehe_gleich(f[q], g[j1[q]])]] = False
                if w.any():
                    z[k] = x[k][0][w], x[k][1]
    return na, nb


def kopf(p):
    """Rohbytes: {Textur: Bytes}, {Material: (Bytes, [Texturen])}"""
    r = kn5_read.R(Path(p).read_bytes())
    r.take(6)
    if r.u("I")[0] > 5:
        r.u("I")
    T, M = {}, {}
    for _ in range(r.u("i")[0]):
        o = r.o
        r.u("i")
        n = r.s()
        r.take(r.u("I")[0])
        T[n] = r.b[o:r.o]
    for _ in range(r.u("i")[0]):
        o = r.o
        n = r.s()
        r.s()
        r.take(6)
        for _ in range(r.u("I")[0]):
            r.s()
            r.take(40)
        t = []
        for _ in range(r.u("I")[0]):
            r.s()
            r.u("I")
            t.append(r.s())
        M[n] = r.b[o:r.o], t
    return T, M


def halb(dds):
    """Oberste Mipstufe einer DXT5-Textur weglassen"""
    h, w = struct.unpack_from("<2I", dds, 12)
    n = struct.unpack_from("<I", dds, 28)[0]
    b = 16 if dds[84:88] == b"DXT5" else 8
    k = bytearray(dds[:128])
    struct.pack_into("<3I", k, 12, h // 2, w // 2, h * w // 16 * b // 4)
    struct.pack_into("<I", k, 28, n - 1)
    return bytes(k) + dds[128 + (h // 4) * (w // 4) * b:]


def schreiben(neu, koepfe, ziel, wurzel="emmertsgrund_strassen", kleiner=None, fest=False):
    """neu: Liste (Art, Material, sichtbar, Zeilen, Netz). koepfe: Modelle, aus denen Material und Texturen stammen.
    kleiner: {Textur: neuer Name} halb so groß ablegen, fest: Sichtweite aus der Netzangabe übernehmen"""
    T, M, mats, tex, knoten = {}, {}, {}, {}, []
    for p in reversed(koepfe):
        t, m = kopf(p)
        T.update(t)
        M.update(m)
    zahl = {}
    for a, mat, sicht, z, netz in neu:
        if mat not in mats:
            mats[mat] = len(mats)
            for t in M[mat][1]:
                tex[t] = T[t]
        c = z[:, :, :3].mean(1)
        zelle = np.floor(c[:, 0] / ZELLE).astype(int) * 1000 + np.floor(c[:, 2] / ZELLE).astype(int)
        for w in np.unique(zelle):
            q = z[zelle == w].reshape(-1, 11)
            v, i = np.unique(q, axis=0, return_inverse=True)
            i = i.reshape(-1, 3)
            i = i[(i[:, 0] != i[:, 1]) & (i[:, 1] != i[:, 2]) & (i[:, 0] != i[:, 2])]
            if len(v) > 65000 or len(i) > 60000:
                raise ValueError(f"Netz zu groß: {a} {len(v)} {len(i)}")
            n = zahl[a] = zahl.get(a, -1) + 1
            lod = 0.0 if not sicht else netz["lod_out"] if fest else SICHT if a.startswith("1") else min(max(netz["lod_out"], 500.0), SICHT)
            knoten.append(KN5._mesh_bytes(f"{a}_emmertsgrund_{n}", v[:, :3], v[:, 3:6], v[:, 6:8], v[:, 8:11], i, mats[mat],
                                          netz["cast_shadows"], netz["visible"], netz["transparent"], 0,
                                          netz["lod_in"] if a.startswith("far_") else 0.0, netz["lod_out"] if a.startswith("far_") else lod, sicht))
    roh = {m: M[m][0] for m in mats}
    for alt, name in (kleiner or {}).items():
        if alt in tex:
            q = tex.pop(alt)
            q = halb(q[4 + 4 + len(alt.encode()) + 4:])
            tex[name] = struct.pack("<i", 1) + _s(name) + struct.pack("<I", len(q)) + q
            roh = {m: b.replace(_s(alt), _s(name)) for m, b in roh.items()}
    with open(ziel, "wb") as f:
        f.write(HEADER + struct.pack("<Ii", 5, len(tex)) + b"".join(tex.values()))
        f.write(struct.pack("<i", len(mats)) + b"".join(roh[m] for m in mats))
        f.write(struct.pack("<I", 1) + _s(wurzel) + struct.pack("<I?", len(knoten), True) + _matrix(IDENTITY) + b"".join(knoten))
    kn5_read.read(ziel)
    return len(knoten)


def main(karte, bau, ziel):
    ziel.mkdir(parents=True, exist_ok=True)
    neu, weg = [], {}
    for e, n in BLOECKE:
        d = f"block_{e}_{n}.kn5"
        alt, dazu = unterschied(netze(bau / "ohne" / d), netze(bau / "mit" / d))
        weg[d] = {k: v[0][:, :, :3].astype(np.float32) for k, v in alt.items()}
        neu += [(*k, *v) for k, v in dazu.items()]
        fa, fn, m = ferngelaende(karte / d, bau / "ohne" / d, bau / "mit" / d, d)
        mat = f"far_{e}_{n}"
        weg[d]["far", mat, True] = fa[:, :, :3].astype(np.float32)
        neu.append((f"far_{e}_{n}", mat, True, fn, m))
        print(d, "Ferngelände weg", len(fa), "neu", len(fn))
        print(d, "weg", {k[0] + ":" + k[1]: len(v) for k, v in weg[d].items()})
        print(d, "neu", {k[0] + ":" + k[1]: len(v[0]) for k, v in dazu.items()})
    k = [karte / f"block_{e}_{n}.kn5" for e, n in BLOECKE] + [bau / "mit" / f"block_{e}_{n}.kn5" for e, n in BLOECKE]
    print(schreiben(neu, k, ziel / "emmertsgrund_strassen.kn5"), "Netze")
    pickle.dump(weg, open(ziel / "weg.pkl", "wb"), 4)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
