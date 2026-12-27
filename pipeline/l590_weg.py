"""Neue Dreiecke der Stufe L 590 und die Liste der alten, die weichen.

    python l590_weg.py KARTENORDNER FELD.pkl ZIEL
        -> pipeline/l590/weg.pkl.xz (alte Dreiecke), neu.pkl.xz (neue je Netz), zusatz.json (Prüfsummen), ZIEL/laternen_versetzt.json

Kein Blockbau: Die Dreiecke der KARTE werden selbst verschoben (l590_boden.Boden) und nur dort geteilt, wo die gerade Kante von der neuen Fläche
abwiche. Ob eine Kante geteilt wird, hängt nur von ihren Enden ab; Nachbarn teilen gleich, auch über Blockgrenzen.
"""
import hashlib
import json
import lzma
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree

import hd_emmertsgrund as HE
import l590_basis as B
from l590_boden import Boden

ORDNER = Path(__file__).resolve().parent / "l590"
NULL = .0015                        # m: kleinere Änderung gilt als keine
BODEN = ("1ROAD", "1GRASS", "1DIRT", "gutter", "markings")
FEST = ("1GRASS_far", "far", "1WALL", "walls", "roof", "bridge", "water", "1ROAD_br")
LIEGT = ("bodenbelag", "fahrbahndetails", "hd_strassen")                       # dem Boden Ecke für Ecke folgen und wo nötig geteilt
FOLGT = ("p13_saeume", "guardrails", "zaeune")                                 # Ecke für Ecke, nicht geteilt
STEHT = ("details", "benches", "signs", "lamps", "parkautos")                  # ganze Gegenstände


D = None


def utm(t):
    q = t.reshape(-1, t.shape[-1])
    return np.c_[q[:, 0].astype(float) + B.OX, B.OZ - q[:, 2].astype(float)]


def aend(p):
    """D an vielen Punkten, gleiche nur einmal; unter NULL genau null"""
    q, i = np.unique(np.round(p, 4), axis=0, return_inverse=True)
    r = np.zeros(len(q))
    n = np.flatnonzero(D.nah(q))
    for a in range(0, len(n), 40000):
        r[n[a:a + 40000]] = D(q[n[a:a + 40000]])
    r[np.abs(r) < NULL] = 0.
    return r[i.ravel()]


def auf(p):
    r = np.zeros(len(p), bool)
    pt = shapely.points(p)
    for z in D.zonen:
        r |= shapely.dwithin(z.poly, pt, .02)
    return r


TT = np.arange(1, 8) / 8


def teilen(t, tol, tol2, kurz=.7):
    """t (n, 3, 11) im Umfeld der Zonen -> (geteilte Dreiecke, D je Ecke, Nummer des Ausgangsdreiecks)"""
    t = t.astype(np.float64)
    d = aend(utm(t)).reshape(-1, 3)
    nr = np.arange(len(t))
    offen = np.arange(len(t))
    for runde in range(7):
        p = np.round(utm(t[offen]).reshape(-1, 3, 2), 4)
        a, b = p[:, [0, 1, 2]].reshape(-1, 2), p[:, [1, 2, 0]].reshape(-1, 2)
        da, db = d[offen][:, [0, 1, 2]].ravel(), d[offen][:, [1, 2, 0]].ravel()
        um = (a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 1] > b[:, 1]))
        a, b = np.where(um[:, None], b, a), np.where(um[:, None], a, b)
        da, db = np.where(um, db, da), np.where(um, da, db)
        e, i = np.unique(np.c_[a, b], axis=0, return_inverse=True)
        i = i.ravel()
        ea, eb = np.zeros(len(e)), np.zeros(len(e))
        ea[i], eb[i] = da, db
        L = np.hypot(*(e[:, 2:] - e[:, :2]).T)
        k = np.flatnonzero((L > .3) & (D.nah(e[:, :2], 16) | D.nah(e[:, 2:], 16) | D.nah((e[:, :2] + e[:, 2:]) / 2, 16)))
        m = np.zeros(len(e), bool)
        if len(k):
            q = e[k, None, :2] * (1 - TT[None, :, None]) + e[k, None, 2:] * TT[None, :, None]
            f = np.abs(aend(q.reshape(-1, 2)).reshape(-1, 7) - (ea[k, None] * (1 - TT) + eb[k, None] * TT)).max(1)
            bel = auf(e[k, :2]) & auf(e[k, 2:])
            m[k] = (f > np.where(bel, tol, tol2)) & ((L[k] > kurz) | bel & (f > .007))      # kürzere Kanten nur an alten Stufen im Belag
        m = m[i].reshape(-1, 3)
        j = np.flatnonzero(m.any(1))
        if not len(j):
            break
        neu, neud, neunr = [], [], []
        x, xd, xn, mm = t[offen[j]], d[offen[j]], nr[offen[j]], m[j]
        mi = np.stack([(x[:, q] + x[:, (q + 1) % 3]) / 2 for q in range(3)], 1)
        midd = aend(utm(mi)).reshape(-1, 3)

        def dazu(w, ecken):
            """ecken: je Dreieck drei Verweise 0..2 Ecke, 3..5 Mitte der Kante"""
            v, vd = np.concatenate([x[w], mi[w]], 1), np.concatenate([xd[w], midd[w]], 1)
            for q in ecken:
                neu.append(v[:, q])
                neud.append(vd[:, q])
                neunr.append(xn[w])
        z = mm.sum(1)
        w = np.flatnonzero(z == 3)
        dazu(w, [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]])
        for q in range(3):
            a_, b_, c_ = q, (q + 1) % 3, (q + 2) % 3
            w = np.flatnonzero((z == 1) & mm[:, q])
            dazu(w, [[a_, 3 + q, c_], [3 + q, b_, c_]])
            w = np.flatnonzero((z == 2) & ~mm[:, q])                 # Kante q bleibt, geteilt sind b-c und c-a
            dazu(w, [[3 + b_, c_, 3 + c_], [a_, b_, 3 + b_], [a_, 3 + b_, 3 + c_]])
        bleibt = np.ones(len(t), bool)
        bleibt[offen[j]] = False
        n0 = int(bleibt.sum())
        t = np.concatenate([t[bleibt], *neu])
        d = np.concatenate([d[bleibt], *neud])
        nr = np.concatenate([nr[bleibt], *neunr])
        offen = np.arange(n0, len(t))
        if not len(offen):
            break
    return t, d, nr


def neigen(t, d):
    """Normalen mit der Änderung kippen"""
    p = utm(t)
    q, i = np.unique(np.round(p, 4), axis=0, return_inverse=True)
    h = .25
    gx = (aend(q + [h, 0]) - aend(q - [h, 0])) / (2 * h)
    gn = (aend(q + [0, h]) - aend(q - [0, h])) / (2 * h)
    gx, gn = (np.clip(g, -.6, .6)[i.ravel()].reshape(-1, 3) for g in (gx, gn))
    n = t[:, :, 3:6]
    n[:, :, 0] -= gx * n[:, :, 1]
    n[:, :, 2] += gn * n[:, :, 1]
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9)


def gruppen(t, r):
    p = np.stack([t[:, :, 0], t[:, :, 2]], -1).astype(float)
    h = shapely.buffer(shapely.linestrings(np.concatenate([p, p[:, :1]], 1)), r / 2, quad_segs=2)
    g = shapely.get_parts(shapely.union_all(h))
    i, j = shapely.STRtree(g).query(shapely.points(p[:, 0]), predicate="intersects")
    lab = np.zeros(len(t), int)
    lab[i] = j
    return lab


def zuviel(teile, weg):
    """Dreiecke, die hd_l590 wegen seiner Toleranz (3 cm) mit ausblenden würde, obwohl sie nicht in der Liste stehen -> je Netz bool"""
    aus = [np.zeros(len(x[3]), bool) for x in teile]
    for k, f in weg.items():
        b = cKDTree(HE.merkmal(np.concatenate(f)))
        for i, (_, mat, s, t, _) in enumerate(teile):
            if (mat, s) == k:
                aus[i] = b.query(HE.merkmal(t[:, :, :3]), distance_upper_bound=HE.TOL * 1.05)[0] <= HE.TOL * 1.05
    return aus


def datei(a):
    name, pfad = a
    t0 = time.time()
    kl = "block" if name.startswith("block") else next((x for x in LIEGT + FOLGT + STEHT if name.startswith(x)), "baum")
    weit = 45. if kl == "block" else 14.
    N = B.netze(pfad, lambda t: D.nah(np.c_[t[:, :, 0].mean(1).astype(float) + B.OX, B.OZ - t[:, :, 2].mean(1).astype(float)], weit))
    weg, neu, info = {}, [], dict(datei=name)
    if kl == "block":
        N = [x for x in N if not x[0].startswith(FEST) and x[0].startswith(BODEN)]
    if not N:
        return name, weg, neu, info
    plan = []                                                                   # je Netz: (geändert je Dreieck, Funktion)
    if kl in STEHT:
        alle = np.concatenate([x[3][:, :, :3] for x in N])
        lab = gruppen(alle, .45)
        tief = np.full(lab.max() + 1, np.inf)
        np.minimum.at(tief, lab, alle[:, :, 1].min(1))
        fuss = alle[:, :, 1].min(1) < tief[lab] + .3
        c = alle[:, :, [0, 2]].astype(float).mean(1)
        z = np.maximum(np.bincount(lab[fuss], minlength=len(tief)), 1)
        ort = np.stack([np.bincount(lab[fuss], c[fuss, q], minlength=len(tief)) / z for q in (0, 1)], 1)
        dg = aend(np.c_[ort[:, 0] + B.OX, B.OZ - ort[:, 1]])
        dt = dg[lab]
        info.update(gegenstaende=int((np.abs(dg) > .004).sum()), groesste=round(float(np.abs(dg).max()), 3))
    o = 0
    for x in N:
        t = x[3]
        if kl in ("block",) + LIEGT:
            p = utm(t)
            lang = np.linalg.norm(np.diff(t[:, [0, 1, 2, 0], :3][:, :, [0, 2]], axis=1), axis=2).max(1)
            r = aend(p).reshape(-1, 3)
            k = (r != 0).any(1) | (lang > .45) & D.nah(np.c_[t[:, :, 0].mean(1).astype(float) + B.OX, B.OZ - t[:, :, 2].mean(1).astype(float)], 11 + np.minimum(lang, 45).max())
            i = np.flatnonzero(k)
            lage = x[0].startswith(("markings", "gutter")) or kl != "block"
            s, ds, nr = teilen(t[i], *((.003, .004) if lage else (.003, .02)))
            ge = np.zeros(len(i), bool)
            np.logical_or.at(ge, nr, (ds != 0).any(1))
            w = ge[nr]
            s, ds = s[w], ds[w]
            if len(s):
                neigen(s, ds)
                s[:, :, 1] += ds
                qa, qn = t[i][nr[w]][:, :, [0, 2]].astype(float), s[:, :, [0, 2]].astype(np.float32).astype(float)      # Umlauf wie beim Ausgangsdreieck: Splitter an alten Stufen
                fa, fn = (((q[:, 1] - q[:, 0]) * (q[:, 2] - q[:, 0])[:, ::-1] * [1, -1]).sum(1) for q in (qa, qn))
                um = fa * fn < 0
                s[um] = s[um][:, [0, 2, 1]]
            m = np.zeros(len(t), bool)
            m[i[ge]] = True
        elif kl in FOLGT:
            r = aend(utm(t)).reshape(-1, 3)
            m = (np.abs(r) > .002).any(1)
            s = t[m].astype(float)
            s[:, :, 1] += r[m]
        elif kl in STEHT:
            r = dt[o:o + len(t)]
            m = np.abs(r) > .004
            s = t[m].astype(float)
            s[:, :, 1] += r[m][:, None]
        else:                                                                   # Bäume: Achse = Mitte der Diagonale
            p = t[:, :, :3].astype(float)
            l = np.stack([np.linalg.norm(p[:, j] - p[:, (j + 1) % 3], axis=1) for j in range(3)], 1).argmax(1)
            j = np.arange(len(p))
            c = (p[j, l] + p[j, (l + 1) % 3]) / 2
            r = aend(np.c_[c[:, 0] + B.OX, B.OZ - c[:, 2]])
            m = np.abs(r) > .02
            s = t[m].astype(float)
            s[:, :, 1] += r[m][:, None]
        o += len(t)
        plan.append((m, s))
        if m.any():
            weg.setdefault((x[1], x[2]), []).append(t[m][:, :, :3].astype(np.float32))
    for _ in range(4):                                                          # was die Toleranz der Stufe mitnimmt, unverändert zurückgeben
        z = zuviel(N, weg) if weg else []
        n = 0
        for i, (x, q) in enumerate(zip(N, z)):
            m, s = plan[i]
            q = q & ~m
            if q.any():
                n += int(q.sum())
                weg[x[1], x[2]].append(x[3][q][:, :, :3].astype(np.float32))
                plan[i] = m | q, np.concatenate([s, x[3][q].astype(float)])
        info["mitgenommen"] = info.get("mitgenommen", 0) + n
        if not n:
            break
    for x, (m, s) in zip(N, plan):
        if len(s):
            f = s.astype(np.float32)
            q = f[:, :, :3].astype(float)
            f = f[np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) > 1e-9]
            neu.append((x[0] if kl == "block" else kl, x[1], x[2], f, x[4] | dict(datei=name)))
    weg = {k: np.concatenate(v) for k, v in weg.items()}
    info.update(weg=sum(len(v) for v in weg.values()), neu=sum(len(q[3]) for q in neu), s=round(time.time() - t0, 1))
    if kl == "lamps":                                                           # Lichtpunkte: Glas alt und neu
        g = np.concatenate([x[3][m][:, :, :3] for x, (m, s) in zip(N, plan) if x[1] == "lamp_town_glow"] or [np.zeros((0, 3, 3))]).astype(float)
        if len(g):
            lb = gruppen(g, .3)
            gd = aend_gruppen(N, dt, g)
            info["licht"] = [(*np.round(g[lb == q].reshape(-1, 3).mean(0) - [0, .05, 0], 2).tolist(), round(float(gd[lb == q].mean()), 3)) for q in np.unique(lb)]
    return name, weg, neu, info


def aend_gruppen(N, dt, g):
    alle = np.concatenate([x[3][:, :, :3] for x in N]).astype(float).mean(1)
    return dt[cKDTree(alle).query(g.mean(1))[1]]


def _start(f):
    global D
    D = Boden(f)


def main(karte, feld, ziel):
    global D
    karte, ziel = Path(karte), Path(ziel)
    ziel.mkdir(parents=True, exist_ok=True)
    ORDNER.mkdir(exist_ok=True)
    D = Boden(feld)
    namen = [f"block_{e}_{n}.kn5" for e, n in B.BLOECKE + B.NACHBARN] + [f"{m}_{e}_{n}.kn5" for m in ("bodenbelag", "fahrbahndetails", "details", "parkautos", "zaeune") for e, n in B.BLOECKE + B.NACHBARN]
    namen += ["hd_strassen_%d.kn5" % i for i in (1, 3, 5, 7)] + [f"{n}.kn5" for n in ("trees_ext", "p13_saeume_0", "guardrails", "benches", "signs", "lamps")]
    auf_ = [(n, karte / n) for n in namen if (karte / n).is_file()]
    with Pool(int(os.environ.get("L590_PROZESSE", 4)), _start, (feld,)) as p:
        E = p.map(datei, auf_, chunksize=1)
    weg, strasse, rest, licht = {}, [], [], []
    for n, w, neu, info in E:
        if w:
            print(info.pop("datei"), {k: v for k, v in info.items() if k != "licht"}, flush=True)
            weg[n] = w
            (strasse if n.startswith("block") else rest).extend(neu)
            licht += info.get("licht", [])
    (ORDNER / "weg.pkl.xz").write_bytes(lzma.compress(pickle.dumps(weg, 4)))
    (ziel / "laternen_versetzt.json").write_text(json.dumps(licht))
    print("gehobene Ecken (Markierung, Rinne, Details)", heben(strasse, rest))
    ST_ = {}
    for a, m, s, t, _ in strasse:
        ST_[a] = ST_.get(a, 0) + len(t)
    alt = sum(len(v) for n, g in weg.items() if n.startswith("block") for v in g.values())
    print("Straßen neu", sum(ST_.values()), ST_, "alt", alt, "netto", sum(ST_.values()) - alt)
    print("Ausstattung neu", sum(len(x[3]) for x in rest))
    neu = {n: [] for n in weg}
    for _, _, _, t, i in strasse + rest:
        v, e = np.unique(t.reshape(-1, 11).astype("<f4"), axis=0, return_inverse=True)
        neu[i["datei"]].append((i["nr"], i["name"], v, e.reshape(-1, 3).astype(np.int32)))
    (ORDNER / "neu.pkl.xz").write_bytes(lzma.compress(pickle.dumps(neu, 4)))
    (ORDNER / "zusatz.json").write_text(json.dumps({n: hashlib.sha256((ORDNER / n).read_bytes()).hexdigest() for n in ("weg.pkl.xz", "neu.pkl.xz")}, indent=1))
    print("neu.pkl.xz %.1f MB" % ((ORDNER / "neu.pkl.xz").stat().st_size / 1e6), "Netze", sum(len(x) for x in neu.values()))


def heben(strasse, rest):
    """Markierungen, Rinnen und Fahrbahndetails, die an alten Stufen unter den neuen Belag geraten, darüber heben"""
    f1 = B.Flaeche(np.concatenate([t[:, :, :3] for a, m, s, t, _ in strasse if a.startswith("1ROAD") and not a.startswith("1ROAD_sw")]).astype(float))
    alt = D.zonen
    n = 0
    for li, wahl in ((strasse, ("markings", "gutter")), (rest, ("fahrbahndetails",))):
        for a, m, s, t, _ in li:
            if not a.startswith(wahl) or not len(t):
                continue
            q, i = np.unique(np.round(t[:, :, :3].reshape(-1, 3), 3), axis=0, return_inverse=True)
            i = i.reshape(-1, 3)
            ges = np.zeros(len(q))
            for _ in range(3):
                h = np.zeros(len(q))
                for w in ((1 / 3, 1 / 3, 1 / 3), (.5, .5, 0), (0, .5, .5), (.5, 0, .5), (.98, .01, .01), (.01, .98, .01), (.01, .01, .98)):
                    p = (t[:, :, :3].astype(float) * np.array(w)[None, :, None]).sum(1)
                    b = f1.hoehe(p[:, [0, 2]], p[:, 1]) - p[:, 1]
                    pa = p[:, [0, 2]]
                    e = np.where((b > -.002) & (b < .25), b + .005, 0)
                    if not (e > 0).any():
                        continue
                    k = np.flatnonzero(e > 0)                                   # nur wo es vorher über dem Belag lag
                    dz = aend(np.c_[pa[k, 0] + B.OX, B.OZ - pa[k, 1]])
                    ho = np.full(len(k), np.nan)
                    for z in alt:
                        x = z.F.hoehe(pa[k], p[k, 1] - dz)
                        ho = np.where(np.isfinite(x), x, ho)
                    e[k[~(p[k, 1] - dz - ho > -.05)]] = 0
                    for j in range(3):
                        np.maximum.at(h, i[:, j], e)
                h = np.minimum(h, .25 - ges)
                if not (h > .0005).any():
                    break
                ges += h
                t[:, :, 1] += h[i].astype(np.float32)
            n += int((ges > 0).sum())
    return n


if __name__ == "__main__":
    main(*sys.argv[1:4])
