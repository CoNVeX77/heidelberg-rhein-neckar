"""Feldwege stetig an die neuen Ortsstraßen anschließen, Gehwegzacken glätten.

Feld- und Waldwege liegen auf dem geglätteten Gelände (build.TRACK_SMOOTH), die Ortsstraße auf dem Höhenfeld (reich_feld.py): am Ende der
Alten Helmstadter Straße blieb dazwischen eine Stufe von 7 bis 10 cm, an zwei Einmündungen knickte der Weg am Gehweg steil ab. Hier bekommt
jeder Feldweg auf den ersten Metern hinter dem Fahrbahnrand ein kubisches Längsprofil, das mit Höhe und Neigung der Straße beginnt und mit
Höhe und Neigung des Feldwegs endet; Gehweg und Gelände daneben gehen mit. Nur Höhen, keine Dreiecke; die Fahrbahn bleibt, außer am ENDE.
Läuft in reich_bau.py nach reich_fuss.py auf dem fertigen Block.

    python reich_feldweg.py BLOCK.kn5
"""
from pathlib import Path

import numpy as np
import shapely

BODEN = ("1ROAD", "1GRASS", "1DIRT")
NEBEN = ("1ROAD_trk", "1ROAD_sw", "1ROAD_isl", "1ROAD_curb")
# Knoten E, N: Länge des Übergangs hinter dem Fahrbahnrand in m, Beginn vor dem Wegende in m (nur wo die Straße im Feldweg weitergeht)
STELLEN = {(496499.0, 5466214.1): (16., 5.), (496306.5, 5466507.8): (36., None), (496141.6, 5466712.9): (20., None), (496105.4, 5466710.6): (12., None),
           (495421.3, 5467304.4): (12., None), (495521.6, 5467341.4): (12., None),
           (496250.9, 5466600.9): (20., None), (495581.3, 5466869.2): (16., None), (495662.2, 5466904.4): (12., None),
           (496265.5, 5467238.6): (16., None), (495654.2, 5467571.2): (12., None), (495791.5, 5467868.0): (16., None)}
# Gehweg am Hang: Außenkante sprang zwischen Bordhöhe und Gelände (build.SIDEWALK_FLAT_MAX), sichtbar als Zacken (E, N, Radius)
ZACKEN = [(495753., 5467402., 24.), (495750., 5466860., 26.)]
HALB, AUS = 1.9, 4.2                          # m quer zum Feldweg: volle Wirkung, Auslauf im Gelände


class Boden:
    def __init__(s, t):
        d = (t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0])
        s.t, s.d = t[np.abs(d) > 1e-8], d[np.abs(d) > 1e-8]
        s.b = shapely.STRtree(shapely.polygons(s.t[:, :, :2]))

    def __call__(s, p):
        p = np.atleast_2d(p)
        i, j = s.b.query(shapely.points(p), predicate="intersects")
        a, b, c, q = s.t[j, 0], s.t[j, 1], s.t[j, 2], p[i]
        u = ((q[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (q[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / s.d[j]
        v = ((b[:, 0] - a[:, 0]) * (q[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (q[:, 0] - a[:, 0])) / s.d[j]
        z = np.full(len(p), -np.inf)
        np.maximum.at(z, i, a[:, 2] + u * (b[:, 2] - a[:, 2]) + v * (c[:, 2] - a[:, 2]))
        return np.where(np.isfinite(z), z, np.nan)


def _achse(knoten):
    """Feldweg ab dem Knoten nach außen"""
    import build
    baum, linien, _ = build._tracks()
    p = shapely.Point(knoten)
    for i in baum.query(p.buffer(1)):
        q = shapely.get_coordinates(linien[i])
        for r in (q, q[::-1]):
            if np.hypot(*(r[0] - knoten)) < .5:
                return shapely.LineString(r)
    raise ValueError("kein Feldweg am Knoten %s" % (knoten,))


def _lang(l, vor=20.):
    """Achse vor dem Knoten geradlinig verlängert"""
    p = shapely.get_coordinates(l)
    r = (p[1] - p[0]) / np.hypot(*(p[1] - p[0]))
    return shapely.LineString(np.vstack([p[0] - r * vor, p]))


def _quer(l, s, o, vor=20.):
    """Punkte s m hinter dem Knoten (negativ: davor), o m links der Achse"""
    l, s = _lang(l, vor), np.asarray(s, float) + vor
    g = lambda d: shapely.get_coordinates(shapely.line_interpolate_point(l, np.clip(s + d, 0, l.length)))
    e = g(.75) - g(-.75)
    e /= np.maximum(np.hypot(*e.T), 1e-9)[:, None]
    return g(0) + np.stack([-e[:, 1], e[:, 0]], 1) * np.asarray(o)[:, None]


def _lesen(datei):
    import kn5_read
    roh = bytearray(Path(datei).read_bytes())
    M = [m for m in kn5_read.read(datei)[2] if len(m["i"]) and m["name"].startswith(BODEN)]
    V = [np.array(m["v"], np.float32) for m in M]
    ab = np.cumsum([0, *(len(v) for v in V)])
    p = np.concatenate([v[:, :3] for v in V]).astype(float)
    return roh, M, V, ab, np.c_[p[:, 0] + 476000, 5469000 - p[:, 2], p[:, 1]], np.concatenate([m["i"] + a for m, a in zip(M, ab)])


def _schreiben(datei, roh, M, V, ab, dz):
    for m, v, a in zip(M, V, ab):
        v[:, 1] += dz[a:a + len(v)].astype(np.float32)
        roh[m["vertex_offset"]:m["vertex_offset"] + v.nbytes] = v.tobytes()
    Path(datei).write_bytes(roh)


def gehweg_glaetten(datei, stellen=None, hoechstens=.5, sig=4., weit=4.):
    """Außenkante des Gehwegs: Abstand zur Bordhöhe längs mitteln und auf hoechstens begrenzen, Gelände dahinter über weit m anblenden"""
    from scipy.spatial import cKDTree
    roh, M, V, ab, p, T = _lesen(datei)
    art = np.concatenate([np.full(len(m["i"]), 2 if m["name"].startswith("1ROAD_sw") else 1 if m["name"].startswith("1ROAD") else 0) for m in M])
    ist = [np.zeros(len(p), bool) for _ in range(3)]
    for a in range(3):
        ist[a][T[art == a].ravel()] = True
    dz = np.zeros(len(p))
    gl = lambda q: np.round(q * 200).astype(np.int64)
    for e, n, r in ZACKEN if stellen is None else stellen:
        d = np.hypot(p[:, 0] - e, p[:, 1] - n)
        nah = np.flatnonzero(d < r + 12)
        st, sw, ge = (nah[ist[a][nah]] for a in (1, 2, 0))
        baum = cKDTree(p[st, :2])
        sw = sw[baum.query(p[sw, :2])[0] > .02]                    # Ecken am Bord bleiben
        t = T[(art == 1) & (d[T] < r + 12).all(1)]
        fl = Boden(p[t])
        u = shapely.union_all(shapely.buffer(shapely.polygons(p[t][:, :, :2]), .003))
        k = shapely.get_coordinates(shapely.get_point(shapely.shortest_line(u, shapely.points(p[sw, :2])), 0))
        k += (k - p[sw, :2]) / np.maximum(np.hypot(*(k - p[sw, :2]).T), 1e-9)[:, None] * .02
        bord = fl(k)
        ok = np.isfinite(bord)
        sw, k, bord = sw[ok], k[ok], bord[ok]
        ab_ = p[sw, 2] - bord
        w = np.exp(-.5 * (np.hypot(k[:, None, 0] - k[None, :, 0], k[:, None, 1] - k[None, :, 1]) / sig) ** 2) * ((k[:, None] - p[sw, :2][:, None]) * (k[None] - p[sw, :2][None])).sum(2).clip(0)
        ziel = np.clip((w * ab_).sum(1) / np.maximum(w.sum(1), 1e-9), -hoechstens, hoechstens)
        aus = np.clip((r - d[sw]) / 6, 0, 1)                         # am Rand der Stelle auslaufen
        h = (ziel - ab_) * aus
        dz[sw] = h
        ge = ge[~ist[1][ge]]
        a, j = cKDTree(p[sw, :2]).query(p[ge, :2])
        x = np.clip(1 - a / weit, 0, 1)
        dz[ge] = np.where(a < .02, h[j], h[j] * x * x * (3 - 2 * x))
        print("Gehweg E%.0f N%.0f: %d Ecken, Abstand zum Bord vorher %.2f bis %.2f m, Änderung %.2f bis %.2f m" % (e, n, len(sw), ab_.min(), ab_.max(), h.min(), h.max()), flush=True)
    _schreiben(datei, roh, M, V, ab, dz)


def anschliessen(datei, stellen=None):
    roh, M, V, ab, p, T = _lesen(datei)
    fahr = np.concatenate([np.full(len(m["i"]), m["name"].startswith("1ROAD") and not m["name"].startswith(NEBEN)) for m in M])
    benutzt = np.zeros(len(p), bool)
    benutzt[T.ravel()] = True
    neu = p[:, 2].copy()
    for knoten, (weit, vor) in (STELLEN if stellen is None else stellen).items():
        nah = np.hypot(*(p[:, :2] - knoten).T) < weit + 25
        t = T[nah[T].all(1)]
        f = fahr[nah[T].all(1)]
        alle, strasse = Boden(p[t]), shapely.union_all(shapely.buffer(shapely.polygons(p[t[f]][:, :, :2]), .003))
        shapely.prepare(strasse)
        l = _achse(np.asarray(knoten))
        # Fahrbahnrand je Querabstand
        halb = HALB if vor is None else 3.
        q = np.arange(-1.3, 1.31, .1) if vor is None else np.arange(-2.4, 2.41, .1)
        s = np.arange(0, 12, .05)
        rand = np.zeros(len(q))
        for j, o in enumerate(q):
            d = shapely.contains_xy(strasse, *_quer(l, s, np.full(len(s), o)).T)
            rand[j] = s[np.flatnonzero(~d)[0]] if (~d).any() and d[0] else 0.
        if vor is not None:
            rand[:] = -vor
        # Höhe und Neigung an beiden Enden je Querabstand, quer leicht geglättet
        def ende(wo, d):
            a, b = alle(_quer(l, wo, q)), alle(_quer(l, wo + d, q))
            n = (b - a) / d
            k = np.ones(9) / 9
            g = lambda x: np.convolve(np.pad(np.where(np.isfinite(x), x, np.nanmedian(x)), 4, "edge"), k, "valid")
            return a, g(n)
        z0, n0 = ende(rand - .02, -1.5)
        z1, n1 = ende(rand + weit, 2.)
        fest = np.zeros(len(p), bool)
        if vor is None:
            e = np.unique(T[fahr].ravel())
            e = e[nah[e]]
            k = np.unique(np.round(p[e, :2] * 200).astype(np.int64), axis=0)
            from scipy.spatial import cKDTree
            c = np.flatnonzero(nah)
            fest[c] = cKDTree(k / 200).query(p[c, :2])[0] < .012
        k = np.flatnonzero(nah & benutzt & ~fest)
        pk = shapely.points(p[k, :2])
        # Lage längs und quer; vor dem Knoten zählt die geradlinige Verlängerung
        lang = _lang(l)
        sk = shapely.line_locate_point(lang, pk)
        g = lambda d: shapely.get_coordinates(shapely.line_interpolate_point(lang, np.clip(sk + d, 0, lang.length)))
        h = g(.5) - g(-.5)
        h /= np.hypot(*h.T)[:, None]
        u = p[k, :2] - g(0)
        ok_ = h[:, 0] * u[:, 1] - h[:, 1] * u[:, 0]
        sk = sk - 20
        i = lambda y: np.interp(ok_, q, y)
        x = (sk - i(rand)) / weit
        w = np.clip((AUS + halb - HALB - np.abs(ok_)) / (AUS - HALB), 0, 1)
        w = w * w * (3 - 2 * w)
        m = (x > -1e-3) & (x < 1) & (w > 0)
        x = np.clip(x, 0, 1)
        ziel = (2 * x ** 3 - 3 * x ** 2 + 1) * i(z0) + (x ** 3 - 2 * x ** 2 + x) * weit * i(n0) + (-2 * x ** 3 + 3 * x ** 2) * i(z1) + (x ** 3 - x ** 2) * weit * i(n1)
        # neben dem Weg nur die Änderung auf Höhe des Wegrands mitnehmen, damit Böschungen bleiben
        quer = np.clip(ok_, q[0] - .2, q[-1] + .2)
        alt = np.where(np.abs(ok_) > halb, alle(_quer(l, sk, quer)), p[k, 2])
        dz = np.where(np.isfinite(alt) & m, ziel - alt, 0) * w
        neu[k] += dz
        print("Feldweg E%.0f N%.0f: Fahrbahnrand %.1f bis %.1f m, Neigung %.1f -> %.1f %%, Ecken %d, Änderung %.2f bis %.2f m" % (
            *knoten, rand.min(), rand.max(), n0.mean() * 100, n1.mean() * 100, (np.abs(dz) > .001).sum(), dz.min(initial=0), dz.max(initial=0)), flush=True)
    _schreiben(datei, roh, M, V, ab, neu - p[:, 2])


if __name__ == "__main__":
    import sys
    anschliessen(sys.argv[1])
    gehweg_glaetten(sys.argv[1])
