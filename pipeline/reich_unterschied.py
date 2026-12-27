"""Unterschied des Blocks 495_5466 ohne und mit Ortsstraßen als Zusatzmodell. Verfahren: campus_unterschied.py,
der Höhenvergleich gilt aber im ganzen Block streng (gekippte Dreiecke mit gleichem Schwerpunkt blieben sonst stehen, 25.12.).

    python reich_unterschied.py KARTENORDNER BAU ZIEL [ART]    -> ZIEL/reichartshausen_strassen.kn5, ZIEL/weg.pkl
"""
import sys
from pathlib import Path

import numpy as np

import campus_unterschied as C
import emmertsgrund_unterschied as U
import reich_netz as netz
from kn5 import KN5

HOEHE = .004
BODEN = ("1ROAD", "1GRASS", "1DIRT")


class _KN5(KN5):
    """Eigene Netznamen"""

    @staticmethod
    def _mesh_bytes(name, *a, **k):
        return KN5._mesh_bytes(name.replace("_emmertsgrund_", "_reichartshausen_"), *a, **k)


def hoehe_gleich(a, b):
    """Dreiecke paarweise: keine Ecke mehr als HOEHE neben der Höhe der nächsten Ecke des anderen, im ganzen Block"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.zeros(len(a), bool)
    for i in range(0, len(a), 20000):
        x, y = a[i:i + 20000], b[i:i + 20000]
        d = np.hypot(x[:, :, None, 0] - y[:, None, :, 0], x[:, :, None, 2] - y[:, None, :, 2])
        h = np.abs(x[:, :, None, 1] - y[:, None, :, 1])
        # senkrechte Dreiecke haben Ecken übereinander: Lage und Höhe gemeinsam zuordnen
        g = d + h
        ok[i:i + 20000] = (np.take_along_axis(h, g.argmin(2)[:, :, None], 2).max((1, 2)) <= HOEHE) & (np.take_along_axis(h, g.argmin(1)[:, None], 1).max((1, 2)) <= HOEHE)
    return ok


U.hoehe_gleich = hoehe_gleich
C._KN5, C.BLOECKE, C.BOX = _KN5, netz.BLOECKE, netz.BOX


def einrasten(datei, neu, fort, weit=.015):
    """Ecken der neuen Dreiecke genau auf die stehen gebliebenen Ecken daneben legen (sonst Haarrisse, wo beide Netze um Millimeter abweichen)"""
    from scipy.spatial import cKDTree
    rest = []
    for k, (t, _) in U.netze(datei).items():
        if not k[0].startswith(BODEN):
            continue
        t = t[:, :, :3]
        f = [v for q, v in fort.items() if q[1:] == k[1:]]
        rest.append(t[cKDTree(C.merkmal(np.concatenate(f))).query(C.merkmal(t))[0] > U.TOL] if f else t)
    rest = np.unique(np.concatenate(rest).reshape(-1, 3), axis=0)
    b, n = cKDTree(rest), 0
    for i, (art, mat, sicht, t, m) in enumerate(neu):
        if art.startswith(BODEN):
            p = t[:, :, :3].reshape(-1, 3)
            d, j = b.query(p, distance_upper_bound=weit)
            k = d < weit
            n += int((d[k] > 0).sum())
            q = p.copy()
            q[k] = rest[j[k]]
            t = t.copy()
            t[:, :, :3] = q.reshape(-1, 3, 3)
            g = t[:, :, [0, 2]].astype(float)
            f = np.abs((g[:, 1, 0] - g[:, 0, 0]) * (g[:, 2, 1] - g[:, 0, 1]) - (g[:, 1, 1] - g[:, 0, 1]) * (g[:, 2, 0] - g[:, 0, 0]))
            neu[i] = art, mat, sicht, t[f > 1e-7], m
    print("Ecken eingerastet", n)


def rinne(datei, neu, hub=.013):
    """Rinnstein-Streifen auf den Belag legen: build.gutter_faces setzt ihn quer zur Kante waagrecht, auf geneigter Fahrbahn verschwand er
    darunter oder schwebte. Jede Ecke bekommt die Belaghöhe an ihrem Ort (außerhalb des Belags die Ebene des nächsten Dreiecks) plus hub."""
    import shapely
    b = np.concatenate([t[:, :, :3] for k, (t, _) in U.netze(datei).items() if k[0].startswith("1ROAD") and not k[0].startswith(("1ROAD_sw", "1ROAD_isl", "1ROAD_curb"))]).astype(float)
    d = (b[:, 1, 0] - b[:, 0, 0]) * (b[:, 2, 2] - b[:, 0, 2]) - (b[:, 1, 2] - b[:, 0, 2]) * (b[:, 2, 0] - b[:, 0, 0])
    b = b[np.abs(d) > 1e-5]
    baum = shapely.STRtree(shapely.polygons(b[:, :, [0, 2]]))

    def hoehe(p, weit=1.2):
        i, j = baum.query_nearest(shapely.points(p), max_distance=weit, all_matches=True)
        u, v, w = b[j, 0], b[j, 1], b[j, 2]
        n = (v[:, 0] - u[:, 0]) * (w[:, 2] - u[:, 2]) - (v[:, 2] - u[:, 2]) * (w[:, 0] - u[:, 0])
        q = p[i]
        r = ((q[:, 0] - u[:, 0]) * (w[:, 2] - u[:, 2]) - (q[:, 1] - u[:, 2]) * (w[:, 0] - u[:, 0])) / n
        s = ((v[:, 0] - u[:, 0]) * (q[:, 1] - u[:, 2]) - (v[:, 2] - u[:, 2]) * (q[:, 0] - u[:, 0])) / n
        z = np.full(len(p), -np.inf)
        np.maximum.at(z, i, u[:, 1] + r * (v[:, 1] - u[:, 1]) + s * (w[:, 1] - u[:, 1]))
        return np.where(np.isfinite(z), z, np.nan)
    for i, (art, mat, sicht, t, m) in enumerate(neu):
        if mat != "gutter":
            continue
        t = t.copy()
        p = t[:, :, :3].reshape(-1, 3).astype(float)
        h = hoehe(p[:, [0, 2]])
        ok = np.isfinite(h) & (np.abs(h - p[:, 1]) < .6)
        y = np.where(ok, h + hub, p[:, 1]).reshape(-1, 3)
        # liegt die Fahrbahn zwischen den Ecken höher oder tiefer, Dreieck um das Fehlende verschieben (höchstens 1,2 cm)
        g = np.array([[.6, .2, .2], [.2, .6, .2], [.2, .2, .6], [1 / 3, 1 / 3, 1 / 3], [.5, .5, 0], [0, .5, .5], [.5, 0, .5]])
        x = np.einsum("kj,njc->nkc", g, p.reshape(-1, 3, 3))
        z = hoehe(x[:, :, [0, 2]].reshape(-1, 2), .01).reshape(len(t), -1)
        f = y @ g.T - z
        y += np.clip(.004 - np.nanmin(np.where(np.isfinite(f), f, 9), 1), 0, .012)[:, None]
        t[:, :, 1] = y
        n = (y @ g.T - z)[:, :3]
        n = n[np.isfinite(n)]
        print("Rinne", len(t), "Dreiecke, Ecken ohne Belag", int((~ok).sum()), "| Proben", len(n), "unter dem Belag %.2f %%, über 3 cm %.2f %%" % ((n < 0).mean() * 100, (n > .03).mean() * 100))
        neu[i] = art, mat, sicht, t, m


def striche_kappen(karte, neu, nachbar="block_495_5468.kn5"):
    """Neue Markierung an der Blockkante dort enden lassen, wo die des Nachbarblocks beginnt (sonst liegen beide übereinander)"""
    import shapely
    from scipy.spatial import cKDTree
    q = np.concatenate([t[:, :, :3] for k, (t, _) in U.netze(karte / nachbar).items() if k[1] == "paint"]).astype(float)
    q = q[(q[:, :, 2].max(1) > 1000 - 15)]
    flaeche = shapely.union_all([p.buffer(.02) for p in shapely.polygons(q[:, :, [0, 2]]) if p.area > 1e-5])
    ecken = np.unique(q.reshape(-1, 3), axis=0)
    baum, fort, kurz = cKDTree(ecken[:, [0, 2]]), 0, 0
    for i, (art, mat, sicht, t, m) in enumerate(neu):
        if mat != "paint":
            continue
        t, da = t.copy(), np.ones(len(t), bool)
        for j in np.flatnonzero(t[:, :, 2].min(1) < 1000 + 15):
            p = t[j, :, [0, 2]].T.astype(float)
            drin = shapely.contains_xy(flaeche, *p.T)
            if drin.all():
                da[j] = False
                fort += 1
            elif drin.any():
                k = np.argmax(np.hypot(*(p - np.roll(p, -1, 0)).T))
                u = p[(k + 1) % 3] - p[k]
                n = np.array([-u[1], u[0]]) / np.hypot(*u)
                e = baum.query(p[~drin].mean(0), k=2)[1]
                for v in np.flatnonzero(drin):
                    t[j, v, :3] = ecken[e[np.abs((ecken[e][:, [0, 2]] - p[v]) @ n).argmin()]]
                kurz += 1
        neu[i] = art, mat, sicht, t[da], m
    print("Markierung am Nachbarblock: weg", fort, "gekürzt", kurz)


def main(karte, bau, ziel, art="mit"):
    import pickle

    import shapely
    ziel.mkdir(parents=True, exist_ok=True)
    d = "block_495_5466.kn5"
    alt, dazu = C.unterschied(U.netze(bau / "ohne" / d), U.netze(bau / art / d))
    alt, dazu, fremd = C.nur_campus(alt, dazu, d)
    weg = {d: {k: v[0][:, :, :3].astype(np.float32) for k, v in alt.items()}}
    neu = [(*k, *v) for k, v in dazu.items()]
    fa, fn, m = U.ferngelaende(karte / d, bau / "ohne" / d, bau / art / d, d)
    mat = "far_495_5466"
    if len(fa):
        weg[d]["far", mat, True] = fa[:, :, :3].astype(np.float32)
    if len(fn):
        neu.append((mat, mat, True, fn, m))
    print("Ferngelände weg", len(fa), "neu", len(fn))
    print("weg", {k[0] + ":" + k[1]: len(v) for k, v in weg[d].items()})
    print("neu", {k[0] + ":" + k[1]: len(v[0]) for k, v in dazu.items()}, "zusammen", sum(len(q[3]) for q in neu))
    C.naht_schliessen(karte, neu, weg)
    einrasten(karte / d, neu, weg[d])
    rinne(bau / art / d, neu)
    striche_kappen(karte, neu)
    for t, n in (("weg", [v for v in weg[d].values()]), ("neu", [q[3][:, :, :3] for q in neu])):
        p = np.concatenate([x.reshape(-1, 3) for k, x in enumerate(n)])
        print("Ausdehnung", t, "E", p[:, 0].min() + 476000, p[:, 0].max() + 476000, "N", 5469000 - p[:, 2].max(), 5469000 - p[:, 2].min())
    print(C.schreiben(neu, [karte / d, bau / art / d], ziel / "reichartshausen_strassen.kn5", "reichartshausen_strassen"), "Netze")
    pickle.dump(weg, open(ziel / "weg.pkl", "wb"), 4)
    (ziel / "fremd.wkb").write_bytes(shapely.to_wkb(fremd))      # AC x, z: hier bleibt alles beim Alten


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), *sys.argv[4:5])
