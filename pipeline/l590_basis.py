"""Gemeinsames der Stufe L 590: Dreiecke der KARTE um die Strecke, Höhen, Fahrlinien, Wölbung."""
import os
import pickle
import re
import zipfile
from pathlib import Path

import numpy as np
import shapely

import kn5_read

OX, OZ = 476000.0, 5469000.0
BLOECKE = [(497, 5466), (497, 5468), (497, 5470), (497, 5472), (497, 5476), (497, 5478), (499, 5466), (501, 5464)]
NACHBARN = [(495, 5466), (495, 5468), (497, 5464), (499, 5464), (497, 5474), (499, 5468), (501, 5466), (503, 5464), (499, 5476), (499, 5478), (501, 5462)]
R = Path(__file__).resolve().parents[1] / "build" / "l590"      # Arbeitsordner: karte_voll, bau, ki
KARTE = R / "karte_voll"
AIP = R / "ki/fast_lane.aip"


def ac(p):
    p = np.asarray(p, float)
    return np.c_[p[:, 0] - OX, OZ - p[:, 1]]


def art(name):
    m = re.match(r"(.+?)_(?:block_\d+_\d+|\d{3}_\d{4})", name)
    return m.group(1) if m else name


class Flaeche:
    """Höhe einer Dreiecksmenge im Grundriss. T (n, 3, 3) AC, sw: Gehweg (nachrangig)"""

    def __init__(s, T, sw=None):
        T = np.asarray(T, float)
        a, b, c = T[:, 0], T[:, 1], T[:, 2]
        d = (b[:, 0] - a[:, 0]) * (c[:, 2] - a[:, 2]) - (b[:, 2] - a[:, 2]) * (c[:, 0] - a[:, 0])
        k = np.abs(d) > 1e-9
        s.T, s.d, s.nr = T[k], d[k], np.flatnonzero(k)
        s.sw = np.zeros(k.sum(), bool) if sw is None else np.asarray(sw, bool)[k]
        s.baum = shapely.STRtree(shapely.polygons(s.T[:, :, [0, 2]]))

    def treffer(s, p, weit=0.):
        """p (n, 2) AC x, z -> (Punkt, Dreieck, Höhe)"""
        g = np.isfinite(p).all(1)
        q = shapely.points(np.where(g[:, None], p, 1e7))
        i, j = s.baum.query(q, predicate="dwithin", distance=weit) if weit else s.baum.query(q, predicate="intersects")
        T, d = s.T[j], s.d[j]
        a, b, c = T[:, 0], T[:, 1], T[:, 2]
        x, z = p[i, 0], p[i, 1]
        u = ((x - a[:, 0]) * (c[:, 2] - a[:, 2]) - (z - a[:, 2]) * (c[:, 0] - a[:, 0])) / d
        v = ((b[:, 0] - a[:, 0]) * (z - a[:, 2]) - (b[:, 2] - a[:, 2]) * (x - a[:, 0])) / d
        return i, j, a[:, 1] + u * (b[:, 1] - a[:, 1]) + v * (c[:, 1] - a[:, 1])

    def hoehe(s, p, ref=None, weit=0.):
        """oberste Fahrbahn, sonst oberster Gehweg; ref: nur Treffer bis 1,5 m daneben"""
        i, j, h = s.treffer(p, weit)
        if ref is not None:
            k = np.abs(h - ref[i]) < 1.5
            i, j, h = i[k], j[k], h[k]
        r, q = np.full(len(p), np.nan), np.full(len(p), np.nan)
        w = s.sw[j]
        np.fmax.at(r, i[~w], h[~w])
        np.fmax.at(q, i[w], h[w])
        return np.where(np.isnan(r), q, r)


def netze(datei, kasten=None, muster=None):
    """-> [(Art, Material, sichtbar, Zeilen (n, 3, 11), Netzangaben)]; kasten: Funktion Schwerpunkte (n, 2) -> bool"""
    _, M, B, _ = kn5_read.read(datei)
    aus = []
    for nr, m in enumerate(B):
        if not len(m["i"]) or (muster and not re.match(muster, m["name"])):
            continue
        t = m["v"][m["i"]]
        if kasten is not None:
            k = kasten(t[:, :, :3])
            if not k.any():
                continue
            t = t[k]
        q = t[:, :, :3].astype(float)
        t = t[np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) > 1e-9]
        if len(t):
            aus.append((art(m["name"]), M[m["mat"]]["name"], m["renderable"], t, {k: m[k] for k in ("name", "cast_shadows", "visible", "transparent", "lod_in", "lod_out")} | dict(nr=nr)))
    return aus


def belag(dateien):
    T, w = [], []
    for f in dateien:
        for a, _, _, t, _ in netze(f, muster="1ROAD"):
            T.append(t[:, :, :3].astype(float))
            w.append(np.full(len(t), a.startswith(("1ROAD_sw", "1ROAD_isl"))))      # Gehweg und Verkehrsinsel zählen nicht als Fahrbahn
    return Flaeche(np.concatenate(T), np.concatenate(w))


def K(y, n=16):
    """Wölbung über 4 m in cm, Schritt 0,25 m"""
    r = np.full(len(y), np.nan)
    if len(y) > 2 * n:
        r[n:-n] = (y[:-2 * n] - 2 * y[n:-n] + y[2 * n:]) * 100
    return r


def absatz(y):
    if len(y) < 12:
        return np.full(len(y), np.nan)
    d = np.r_[np.diff(y), np.nan] * 100
    m = np.stack([np.roll(d, i) for i in (-4, -3, -2, 2, 3, 4)])
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore")
        return np.abs(d - np.nanmedian(np.where(np.isfinite(m), m, np.nan), 0))


def dicht(xy, st=.25):
    xy = np.asarray(xy, float)[:, :2]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    k = np.r_[True, np.diff(s) > 1e-6]
    q = np.arange(0, s[-1], st)
    return np.c_[np.interp(q, s[k], xy[k, 0]), np.interp(q, s[k], xy[k, 1])]


def versatz(q, o, n=4):
    a, b = np.maximum(np.arange(len(q)) - n, 0), np.minimum(np.arange(len(q)) + n, len(q) - 1)
    t = q[b] - q[a]
    t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
    return q + np.c_[-t[:, 1], t[:, 0]] * o


def ki_spuren(kasten=(497000, 5463800, 503200, 5480200)):
    """Verkehrsnetz v37: [(Name, Punkte E/N, Höhe AC)] im Kasten"""
    z, aus = zipfile.ZipFile(AIP), []
    for nm in z.namelist():
        if nm.endswith(".ai"):
            p = np.frombuffer(z.read(nm), "<f4", offset=8).reshape(-1, 5)[:, :3].astype(float)
            q = np.c_[p[:, 0] + OX, OZ - p[:, 2]]
            k = (q[:, 0] > kasten[0]) & (q[:, 0] < kasten[2]) & (q[:, 1] > kasten[1]) & (q[:, 1] < kasten[3])
            if k.any():
                aus.append((nm, q, p[:, 1], k))
    return aus
