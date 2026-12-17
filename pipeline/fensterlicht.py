"""Zufällig beleuchtete Fenster als eigene Leuchtflächen.

Die CSP-Vorlage Material_RoomWindows (fenster.py) kann nur „alles Glas gleich hell“ oder Deckenlampen, die man nur von
unten sieht. Deshalb hier: aus den fertigen Blöcken (build/kn5/block_*.kn5) die Fassadennetze lesen, je Wand die
Fensterzellen aus den Texturkoordinaten bestimmen (eine Kachel = eine Fensterachse × ein Geschoss, facades.py) und vor
einen zufälligen Teil der Fenster eine Fläche 4 cm vor die Wand setzen. Die Fläche trägt dieselbe Fassadentextur mit
denselben Koordinaten – tagsüber sieht sie aus wie das Fenster dahinter; nachts schaltet ext_config ksEmissive ein.

    python fensterlicht.py                 -> build/fensterlicht.kn5 (alle Blöcke, ~1 min)
    python fensterlicht.py 477_5472        -> nur dieser Block, nur Zählung
"""
import sys
import time
import zlib
from collections import Counter

import numpy as np

import kn5_merge
from config import BUILD

SEED = 6122026
ABSTAND = 0.10                      # m vor der Wand
LOD_OUT = 700.0
ZELLE = 2000.0                      # m: ein Netz je Zelle und Lichtfarbe (wenige Netze: Bildzeit wächst mit deren Zahl)
ATLAS = 4                           # Kacheln nebeneinander in der Atlastextur (res, office, shopgf, frei)
# Typ -> Anteil beleuchteter Fenster, Glasflächen (x0, x1, y0, y1) in Kachelanteilen (wie fenster.TYPEN)
_RV, _FR = 10 / 512, 5 / 512
TYPEN = {
    "res": dict(anteil=0.22, glas=[(0.31 + _RV + _FR, 0.69 - _RV - _FR, 0.22 + _RV + _FR, 0.70 - _FR)]),
    "office": dict(anteil=0.12, glas=[(i / 3 + 0.012, (i + 1) / 3 - 0.012, 0.22, 0.78) for i in range(3)]),
    "shopgf": dict(anteil=0.40, glas=[(0.06, 0.68, 0.29, 0.90)]),
}
# Lichtfarben (Name, Gewicht): warmweiß, gelblich, kühl (Fernseher/Leuchtstoff)
FARBEN = {"res": [("a", 0.55), ("b", 0.33), ("c", 0.12)], "office": [("a", 0.3), ("c", 0.7)],
          "shopgf": [("a", 0.6), ("c", 0.4)]}
LICHT = {"a": "255, 190, 120, 0.010", "b": "255, 160, 80, 0.008", "c": "220, 232, 255, 0.008"}   # im Spiel eingestellt 6.12.


def materialnamen(b):
    r = kn5_merge._R(b)
    r.take(6)
    ver = r.u("I")[0]
    if ver > 5:
        r.u("I")
    for _ in range(r.u("i")[0]):
        r.u("i"); r.s(); r.take(r.u("I")[0])
    out = []
    for _ in range(r.u("i")[0]):
        out.append(r.s()); r.s(); r.u("B?")
        if ver > 4:
            r.u("i")
        for _ in range(r.u("I")[0]):
            r.s(); r.u("f2f3f4f")
        for _ in range(r.u("I")[0]):
            r.s(); r.u("I"); r.s()
    return out


def zellen(P, N, UV, glas, anteil, rng):
    """P, N (n,3,3), UV (n,3,2) der Dreiecke eines Fassadentyps -> Ecken (m,4,3), UV (m,4,2), Normale (m,3) der Leuchtflächen."""
    n = len(P)
    if n == 0:
        return np.zeros((0, 4, 3)), np.zeros((0, 4, 2)), np.zeros((0, 3))
    P = P.astype(np.float64); UV = UV.astype(np.float64)
    M = np.stack([UV[:, 1] - UV[:, 0], UV[:, 2] - UV[:, 0]], 1)          # (n,2,2)
    det = M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] * M[:, 1, 0]
    ok = np.abs(det) > 1e-6
    P, N, UV, M, det = P[ok], N[ok], UV[ok], M[ok], det[ok]
    Mi = np.empty_like(M)
    Mi[:, 0, 0], Mi[:, 0, 1] = M[:, 1, 1] / det, -M[:, 0, 1] / det
    Mi[:, 1, 0], Mi[:, 1, 1] = -M[:, 1, 0] / det, M[:, 0, 0] / det
    dP = np.stack([P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]], 1)             # (n,2,3)
    J = Mi @ dP                                                          # (n,2,3): dPos/du, dPos/dv
    O = P[:, 0] - (UV[:, 0, :, None] * J).sum(1)                         # Lage des UV-Ursprungs
    # Wand = gleiche Abbildung (Ursprung + Richtung auf 5 cm gleich)
    key = np.round(np.concatenate([O, J[:, 0], J[:, 1]], 1) / 0.05).astype(np.int64)
    _, gid = np.unique(key, axis=0, return_inverse=True)
    gid = gid.ravel()
    # Kandidatenzellen je Dreieck
    lo = np.floor(UV.min(1)).astype(np.int64)
    hi = np.ceil(UV.max(1)).astype(np.int64)
    nu, nv = hi[:, 0] - lo[:, 0], hi[:, 1] - lo[:, 1]
    cnt = nu * nv
    keep = (cnt > 0) & (cnt < 20000)
    tri = np.repeat(np.nonzero(keep)[0], cnt[keep])
    off = np.arange(len(tri)) - np.repeat(np.cumsum(cnt[keep]) - cnt[keep], cnt[keep])
    ci = lo[tri, 0] + off % nu[tri]
    cj = lo[tri, 1] + off // nu[tri]
    A, B, C = UV[tri, 0], UV[tri, 1], UV[tri, 2]

    def innen(x, y):
        d1 = (x - B[:, 0]) * (A[:, 1] - B[:, 1]) - (A[:, 0] - B[:, 0]) * (y - B[:, 1])
        d2 = (x - C[:, 0]) * (B[:, 1] - C[:, 1]) - (B[:, 0] - C[:, 0]) * (y - C[:, 1])
        d3 = (x - A[:, 0]) * (C[:, 1] - A[:, 1]) - (C[:, 0] - A[:, 0]) * (y - A[:, 1])
        e = 1e-4
        return ~(((d1 < -e) | (d2 < -e) | (d3 < -e)) & ((d1 > e) | (d2 > e) | (d3 > e)))

    ck = np.stack([gid[tri], ci, cj], 1)
    cu, inv = np.unique(ck, axis=0, return_inverse=True)
    inv = inv.ravel()
    first = np.full(len(cu), -1, np.int64)
    first[inv[::-1]] = tri[::-1]                                         # ein Dreieck der Wand je Zelle
    Pq, Uq, Nq = [], [], []
    for x0, x1, y0, y1 in glas:
        m = 0.02                                                         # Rand: Fläche muss ganz auf der Wand liegen
        pts = [(x0 - m, y0 - m), (x1 + m, y0 - m), (x1 + m, y1 + m), (x0 - m, y1 + m), ((x0 + x1) / 2, (y0 + y1) / 2)]
        bits = np.zeros(len(cu), np.int64)
        for k, (px, py) in enumerate(pts):
            ins = innen(ci + px, cj + py)
            np.bitwise_or.at(bits, inv[ins], 1 << k)
        full = np.nonzero(bits == 31)[0]
        lit = full[rng.random(len(full)) < anteil]
        t = first[lit]
        u = cu[lit, 1][:, None] + np.array([x0, x1, x1, x0])[None]
        v = cu[lit, 2][:, None] + np.array([y1, y1, y0, y0])[None]       # unten links, unten rechts, oben rechts, oben links
        pos = O[t][:, None, :] + u[:, :, None] * J[t, 0][:, None, :] + v[:, :, None] * J[t, 1][:, None, :]
        nrm = N[t, 0]
        Pq.append(pos + nrm[:, None, :] * ABSTAND)
        Uq.append(np.broadcast_to(np.array([[x0, y1], [x1, y1], [x1, y0], [x0, y0]]), (len(lit), 4, 2)).copy())  # Anteil in der Kachel
        Nq.append(nrm)
    return np.vstack(Pq), np.vstack(Uq), np.vstack(Nq)


def block(pfad):
    """-> {typ: (Ecken, UV, Normalen)} eines Blocks."""
    b = open(pfad, "rb").read()
    mats = materialnamen(b)
    res = kn5_merge.parse(b)
    if res is None:
        return {}
    rng = np.random.default_rng(zlib.crc32(pfad.name.encode()) ^ SEED)
    out = {}
    for typ, p in TYPEN.items():
        Ps, Ns, Us = [], [], []
        for m in res[2]:
            if mats[m["mat"]].startswith(f"fac_{typ}_") and m["rend"]:
                v = m["v"][m["i"]]
                Ps.append(v[:, :, 0:3]); Ns.append(v[:, :, 3:6]); Us.append(v[:, :, 6:8])
        if Ps:
            out[typ] = zellen(np.vstack(Ps), np.vstack(Ns), np.vstack(Us), p["glas"], p["anteil"], rng)
    return out


def _job(p):
    return {typ: tuple(a.astype(np.float32) for a in v) for typ, v in block(p).items()}


def build(procs=4):
    """Alle Blöcke -> build/fensterlicht.kn5: ein Netz je Lichtfarbe und km-Zelle."""
    import re
    from multiprocessing import Pool
    import facades
    from kn5 import KN5
    ps = sorted(p for p in (BUILD / "kn5").glob("block_*.kn5") if re.fullmatch(r"block_\d+_\d+\.kn5", p.name))
    from config import tiles_2km                                # nur Blöcke der Karte (Altdateien in build/kn5 auslassen)
    karte = {f"block_{e}_{n}.kn5" for e, n in tiles_2km()}
    ps = [p for p in ps if p.name in karte]
    t0 = time.time()
    with Pool(procs) as pool:
        res = pool.map(_job, ps, chunksize=4)
    k = KN5("fensterlicht")
    cnt = Counter()
    rng = np.random.default_rng(SEED)
    # Eine Atlastextur mit dem Glas aller Typen -> Materialien nur je Lichtfarbe (statt je Typ × Farbe)
    from PIL import Image
    from dds import dds_bc1
    kachel = [np.asarray(Image.fromarray(facades._tex(typ, 0)).resize((512, 512))) for typ in TYPEN]
    atlas = np.zeros((512, 512 * ATLAS, 3), np.uint8)
    for i, im in enumerate(kachel):
        atlas[:, i * 512:(i + 1) * 512] = im[:, :, :3]
    k.add_texture("fl_atlas.dds", dds_bc1(Image.fromarray(atlas)))
    # ein Netz je Lichtfarbe und BLOCK (fl_a_E_N).
    # make_track schreibt daraus je Layout eine Datei nur mit den Netzen seiner Blöcke (teil()).
    Ps, Us, Ns, Fs, Bs = [], [], [], [], []
    for slot, typ in enumerate(TYPEN):
        teile = [(r[typ], i) for i, r in enumerate(res) if typ in r and len(r[typ][0])]
        if not teile:
            continue
        Bs.append(np.concatenate([np.full(len(x[0]), i) for x, i in teile]))
        teile = [x for x, _ in teile]
        P = np.vstack([x[0] for x in teile]); U = np.vstack([x[1] for x in teile]); N = np.vstack([x[2] for x in teile])
        U = U.copy()
        U[:, :, 0] = (U[:, :, 0] + slot) / ATLAS
        namen = [f for f, _ in FARBEN[typ]]
        gew = np.array([g for _, g in FARBEN[typ]])
        Fs.append(np.array(namen)[rng.choice(len(namen), len(P), p=gew / gew.sum())])
        Ps.append(P); Us.append(U); Ns.append(N)
        cnt[f"Flächen {typ}"] += len(P)
    P, U, N, F = np.vstack(Ps), np.vstack(Us), np.vstack(Ns), np.concatenate(Fs)
    Bk = np.concatenate(Bs)
    for f in LICHT:
        mat = f"fl_{f}"
        k.add_material(mat, "ksPerPixel", {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.05,
                                           "ksSpecularEXP": 20.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                       {"txDiffuse": "fl_atlas.dds"})
        sel = F == f
        for bi in np.unique(Bk[sel]).tolist():
            s = sel & (Bk == bi)
            n = int(s.sum())
            idx = (np.arange(n)[:, None] * 4 + np.array([0, 1, 2, 0, 2, 3])[None]).reshape(-1, 3)
            k.add_mesh(f"{mat}_{ps[bi].stem[len('block_'):]}", P[s].reshape(-1, 3), idx, mat, normals=np.repeat(N[s], 4, 0),
                       uv=U[s].reshape(-1, 2), cast_shadows=False, lod_out=LOD_OUT)
        cnt[f"Flächen Licht {f}"] += int(sel.sum())
    out = BUILD / "fensterlicht.kn5"
    k.write(out)
    print(dict(cnt))
    print(f"-> {out} ({out.stat().st_size / 1e6:.1f} MB, {len(k.nodes)} Netze, {time.time() - t0:.0f} s)")


def teil(blocks, ziel, quelle=None):
    """Nur die Fensternetze der Blöcke `blocks` ({(E, N)}) nach `ziel` schreiben.
    Layouts laden nur einen Teil der Blöcke; mit dem ganzen fensterlicht.kn5 hingen dort Fenster ohne Haus über der
    Fernsicht. Ausblenden per Streckenskript wirkte im Spiel
    nicht (build/perf/sichtpruefung; ein Grund: große Netze werden beim Schreiben in _0/_1 geteilt und so nicht gefunden).
    Je Layout eine eigene Datei ist unabhängig vom Skript und lädt in kleinen Layouts weniger.
    -> (Netze geschrieben, Netze gesamt); schreibt nichts, wenn alle Netze dazugehören."""
    import struct
    from kn5_merge import _mesh_bytes, _s
    quelle = quelle or BUILD / "fensterlicht.kn5"
    head, root, ms = kn5_merge.parse(open(quelle, "rb").read())
    want = {f"{e}_{n}" for e, n in blocks}
    keep = [m for m in ms if "_".join(m["name"].split("_")[2:4]) in want]   # große Netze heißen fl_a_E_N_0, _1 …
    if len(keep) == len(ms):
        return len(keep), len(ms)
    tmp = ziel.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(head)
        f.write(struct.pack("<I", 1) + _s(root["name"]) + struct.pack("<I?", len(keep), root["active"]) + root["mat"])
        for m in keep:
            f.write(_mesh_bytes(m["name"], m["v"], m["i"], m, m["lin"], m["lout"]))
    tmp.replace(ziel)
    return len(keep), len(ms)


def ext_config():
    cfg = ""
    for f, wert in LICHT.items():
        cfg += f"""
[MATERIAL_ADJUSTMENT_...]
; zufällig beleuchtete Fenster (fensterlicht.py), Lichtfarbe {f}; Abschnitt MUSS auf _... oder eine Zahl enden
ACTIVE = 1
DESCRIPTION = Fensterlicht {f}
MATERIALS = fl_{f}
KEY_0 = ksEmissive
VALUE_0 = {wert}
VALUE_0_OFF = 0, 0, 0
CONDITION = NIGHT_SMOOTH
"""
    return cfg


if __name__ == "__main__":
    if len(sys.argv) > 1:
        t0 = time.time()
        r = block(BUILD / "kn5" / f"block_{sys.argv[1]}.kn5")
        for typ, (P, U, N) in r.items():
            print(typ, len(P), "Leuchtflächen")
        print(f"{time.time() - t0:.1f} s")
    else:
        build()
