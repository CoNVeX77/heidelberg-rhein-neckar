"""Fahrlinien für den Höhenausgleich der Ortsstraßen: Kreiselring, Abbiegelinien der 13 Einmündungen,
Nebenwege auf den ersten 45 m. reich_feld.py hält die Wölbung über 4 m auf diesen Linien klein.
"""
import os

import numpy as np
import shapely

RADIEN = (4., 6., 8.)
G = lambda n, v: float(os.environ.get("REICH_" + n, v))


def xy(r):
    return np.asarray(r["xy"], float)[:, :2]


def parallel(p, o, ds=.25):
    """Linie p im Querabstand o (links positiv), Punkte alle ds m, Richtung über ±0,75 m gemittelt"""
    l = shapely.LineString(p)
    s = np.arange(0, l.length, ds)
    g = lambda d: shapely.get_coordinates(shapely.line_interpolate_point(l, np.clip(s + d, 0, l.length)))
    e = g(.75) - g(-.75)
    e /= np.maximum(np.hypot(*e.T), 1e-9)[:, None]
    return g(0) + np.c_[-e[:, 1], e[:, 0]] * o


def gerundet(p, sig=2., ds=.25):
    q = parallel(p, 0, ds)
    n = int(4 * sig / ds)
    if len(q) < n + 2:
        return q
    k = np.exp(-.5 * (np.arange(-n, n + 1) * ds / sig) ** 2)
    v = np.concatenate([2 * q[0] - q[1:n + 1][::-1], q, 2 * q[-1] - q[-n - 1:-1][::-1]])
    return np.stack([np.convolve(v[:, c], k / k.sum(), "valid") for c in (0, 1)], 1)


def kreis(mitte, r, dazu=8.):
    """Ring als offene Linie, dazu m überlappend, damit jede Stelle zählt"""
    t = np.arange(0, 2 * np.pi + dazu / r + 1e-6, .25 / r)
    return np.asarray(mitte) + r * np.c_[np.cos(t), np.sin(t)]


def _bogen(qa, qc, r):
    """Vom Nebenweg (qa, ab Knoten nach außen) in die durchgehende Straße (qc, ab Knoten nach außen), Ecke mit Radius r gerundet"""
    vor = lambda q: np.vstack([q[0] + (q[0] - q[min(8, len(q) - 1)]) / np.hypot(*(q[0] - q[min(8, len(q) - 1)])) * 9, q])
    a, c = shapely.LineString(vor(qa)), shapely.LineString(vor(qc))
    x = shapely.get_coordinates(a.intersection(c))
    if not len(x):
        return None
    x = shapely.Point(x[np.hypot(*(x - (qa[0] + qc[0]) / 2).T).argmin()])
    sa, sc = a.project(x), c.project(x)
    from shapely.ops import substring
    h, z = shapely.get_coordinates(substring(a, sa, a.length))[::-1], shapely.get_coordinates(substring(c, sc, c.length))
    if len(h) < 2 or len(z) < 2:
        return None
    h, z = h[-90:], z[:90]
    if len(h) * .25 < 5 or len(z) * .25 < 5:
        return None
    l = shapely.LineString(np.vstack([h, z[1:]]))
    u, v = h[-1] - h[max(0, len(h) - 12)], z[min(11, len(z) - 1)] - z[0]
    d = r if u[0] * v[1] - u[1] * v[0] > 0 else -r                    # Linkskurve: Mittelpunkt links
    try:
        b = l.offset_curve(d, quad_segs=32).offset_curve(-d, quad_segs=32)
    except shapely.errors.GEOSException:
        return None
    if b.is_empty or b.geom_type != "LineString" or b.length < 12:
        return None
    p = shapely.get_coordinates(b)
    return p if np.hypot(*(p[0] - h[0])) < np.hypot(*(p[-1] - h[0])) else p[::-1]


def abbiegen(alle, eigen, radien=RADIEN):
    """[(Knoten, Name Nebenweg, Radius, Linie)] an allen Knoten, an denen Ortsstraßen in vorhandene münden, beide Richtungen (rechte Spur)"""
    import roads
    ids = {r["id"] for r in eigen}
    neu = {}
    for r in eigen:
        for n in r["nodes"]:
            neu.setdefault(n, []).append(r)
    alt = {}
    for r in alle:
        if r["id"] not in ids:
            for n in r["nodes"]:
                if n in neu:
                    alt.setdefault(n, []).append(r)
    o = []
    for n in alt:
        arme = []
        for r, m in [(r, 1) for r in neu[n]] + [(r, 0) for r in alt[n]]:
            i, p = r["nodes"].index(n), xy(r)
            for q in (p[i:], p[i::-1]):
                if len(q) > 1 and shapely.LineString(q).length > 6:
                    arme.append((m, r, q, roads.road_width(r)))
        for a in arme:
            for c in arme:
                if not a[0] or c[0]:
                    continue
                for s in (1, -1):
                    qa, qc = parallel(a[2], a[3] / 4 * s if a[3] >= 5 else 0.), parallel(c[2], -c[3] / 4 * s)
                    if len(qa) < 10 or len(qc) < 10:
                        continue
                    for rad in radien:
                        l = _bogen(qa, qc, rad)
                        if l is not None:
                            o.append((n, a[1]["name"], rad, l))
    return o


def nebenwege(alle, eigen, weit=48.):
    """[(Knoten, Name, Breite, rohe Achse ab Knoten)]"""
    import roads
    from shapely.ops import substring
    ids = {r["id"] for r in eigen}
    k = {n for r in alle if r["id"] not in ids for n in r["nodes"]}
    o = []
    for r in eigen:
        for i, n in enumerate(r["nodes"]):
            if n in k:
                for q in (xy(r)[i:], xy(r)[i::-1]):
                    if len(q) > 1:
                        l = shapely.LineString(q)
                        o.append((n, r["name"], roads.road_width(r), shapely.get_coordinates(substring(l, 0, min(weit, l.length)))))
    return o


def versatz(w):
    return (0., -.75, .75) if w < 5 else (-w / 4 - .75, -w / 4, -w / 4 + .75, 0., w / 4 - .75, w / 4, w / 4 + .75)


def durchgehend(strassen, eigen):
    """Gerundete Achsen der vorhandenen Kreis- und Landstraßen, soweit sie in den Zonen neu ausgeglichen werden: hier zählt K <= 5,1 cm"""
    import reich_netz
    ids = {r["id"] for r in eigen}
    z = shapely.union_all([shapely.Point(e, n).buffer(r + 6) for e, n, r, *_ in reich_netz.ZONEN]).intersection(shapely.box(495002, 5466002, 496998, 5467998))
    o = []
    for ref in sorted({r["ref"] for r in strassen if r["ref"] and r["id"] not in ids}):
        l = shapely.line_merge(shapely.union_all([shapely.LineString(xy(r)) for r in strassen if r["ref"] == ref and r["id"] not in ids]))
        for g in shapely.get_parts(l):
            o += [shapely.get_coordinates(q) for q in shapely.get_parts(shapely.LineString(gerundet(shapely.get_coordinates(g))).intersection(z)) if q.length > 10]
    return o


HORNBERG = dict(weg=101533028, laenge=95., rand=3.6, ecke=37., frei=9., neigung=G("HNEIG", .09), deckel=G("HDECKEL", 1.15))


def anschluss(eigen, strassen):
    """Hornbergstraße ab K 4188: Längsprofil mit kleinster Wölbung, das in der Ebene der K 4188 beginnt, am rechtwinkligen Knick flach
    ist und höchstens deckel m neben dem Gelände liegt -> (Fläche, Höhe(p), Bindung(p)) für reich_feld.rechnen"""
    import geo
    import roads
    from scipy.optimize import linprog
    from scipy import sparse
    H = HORNBERG
    r = next(q for q in eigen if q["id"] == H["weg"])
    p = xy(r)[::-1]
    l = shapely.LineString(p)
    ds = .5
    s = np.arange(0, H["laenge"] + ds / 2, ds)
    q = shapely.get_coordinates(shapely.line_interpolate_point(l, s))
    g = np.convolve(np.r_[[geo.sample(*q[:1].T)[0]] * 4, geo.sample(*q.T), [geo.sample(*q[-1:].T)[0]] * 4], np.ones(9) / 9, "valid")
    # Ebene der K 4188 am Knoten
    k = [a for a in strassen if a["id"] == 1325170899][0]
    kl = shapely.LineString(xy(k))
    m = kl.project(shapely.Point(p[0]))
    u = shapely.get_coordinates(shapely.line_interpolate_point(kl, m + np.array([-8., 8.])))
    c = np.vstack([u[0] + (u[1] - u[0]) * f + np.array([-(u[1] - u[0])[1], (u[1] - u[0])[0]]) / 16 * o for f in (.2, .5, .8) for o in (-1.8, 0, 1.8)])
    alt = roads.make_road_z([a for a in strassen if a["line"].distance(shapely.Point(p[0])) < 60 and a["id"] not in {e["id"] for e in eigen}], geo.sample)(*c.T)
    e = np.linalg.lstsq(np.c_[c - p[0], np.ones(9)], alt, rcond=None)[0]
    ebene = lambda x: (x - p[0]) @ e[:2] + e[2]
    n, w = len(s), int(round(4 / ds))
    zeilen = []
    for h, f in ((w, 1.), (w // 2, 4 / 1.15), (w // 4, 16 / 1.3)):      # auch über 2 und 1 m glatt, sonst schwingt das Profil mit 4 m Wellenlänge
        K = sparse.lil_matrix((n - 2 * h, n))
        for i in range(n - 2 * h):
            K[i, i], K[i, i + h], K[i, i + 2 * h] = f, -2 * f, f
        zeilen.append(K)
    K = sparse.vstack(zeilen)
    m = K.shape[0]
    S = sparse.lil_matrix((n - 1, n))
    for i in range(n - 1):
        S[i, i], S[i, i + 1] = -1 / ds, 1 / ds
    ecke = np.flatnonzero(np.abs(s[:-1] - H["ecke"]) < 5)
    I, Z, eins = sparse.identity(n), sparse.csr_matrix((n, 1)), np.ones((m, 1))
    # Unbekannte: Höhe, |Abstand|, größte Wölbung
    A = sparse.vstack([sparse.hstack([K, sparse.csr_matrix((m, n)), -eins]), sparse.hstack([-K, sparse.csr_matrix((m, n)), -eins]),
                       sparse.hstack([I, -I, Z]), sparse.hstack([-I, -I, Z]),
                       sparse.hstack([S[ecke], sparse.csr_matrix((len(ecke), n + 1))])]).tocsr()
    b = np.r_[np.zeros(2 * m), g, -g, np.full(len(ecke), H["neigung"])]
    lo, hi = g - H["deckel"], g + H["deckel"]
    f = s <= H["rand"]
    lo[f] = hi[f] = ebene(q[f])
    f = s >= H["laenge"] - 6
    lo[f], hi[f] = g[f] - .02, g[f] + .02
    o = linprog(np.r_[np.zeros(n), np.full(n, .0004), 1.], A, b, bounds=[*zip(lo, hi), *[(0, None)] * n, (0, None)], method="highs")
    if o.status:
        raise ValueError("Hornbergstraße: " + o.message)
    z = o.x[:n]
    print("Zusatz Hornbergstraße: Wölbung %.1f cm, Abstand zum Gelände %.2f bis %.2f m" % (o.x[-1] * 100, (z - g).min(), (z - g).max()), flush=True)
    F = z - ebene(q)

    def hoehe(x):
        a = shapely.line_locate_point(l, shapely.points(x))
        return ebene(x) + np.interp(a, s, F)

    def bindung(x):
        a = shapely.line_locate_point(l, shapely.points(x))
        aus = np.clip((H["laenge"] - a) / 15, 0, 1)
        return np.where(np.hypot(*(x - p[np.hypot(*(p - (496246.3, 5466807.5)).T).argmin()]).T) < H["frei"], G("HFREI", .002), G("HBIND", 1.) * aus + .02 * (1 - aus))
    from shapely.ops import substring
    return substring(l, 0, H["laenge"]).buffer(roads.road_width(r) / 2 + .8), hoehe, bindung


def alle(strassen, eigen, KREISEL):
    b = shapely.box(495000, 5466000, 497000, 5468000)
    strassen = [r for r in strassen if r["line"].intersects(b)]
    mehr = {"Hintere Straße": G("GHIN", .7), "Hornbergstraße": G("GHOB", 3.)}     # Hornbergstraße stärker, Hintere Straße schwächer: dort gehen Nebenweg und K 4191 vor
    o = [(shapely.LineString(kreis(KREISEL["mitte"], 11.4)), (-1.5, -.75, 0., .75, 1.5), G("GRING", 6.), G("ZRING", .034))]
    o += [(shapely.LineString(l), (-.75, 0., .75), G("GBOGEN", .8) * mehr.get(name, 1), G("ZBOGEN", .10)) for _, name, _, l in abbiegen(strassen, eigen)]
    for _, name, w, p in nebenwege(strassen, eigen):
        o += [(shapely.LineString(q), versatz(w), G("GNEB", 1.) * (G("GHNEB", 5.) if name == "Hintere Straße" else 1), G("ZNEB", .075)) for q in (p, gerundet(p)) if len(q) > 1 and name != "Hornbergstraße"]
    o += [(shapely.LineString(l), (-2.1, -1.4, -.7, 0., .7, 1.4, 2.1), G("GDURCH", 6.), G("ZDURCH", .036)) for l in durchgehend(strassen, eigen)]
    for r in eigen:                                              # Kehre Am Lobenfelder Weg: Mitte der leicht gerundeten Achse
        if r["id"] in (1155696706, 1155696707):
            o += [(shapely.LineString(gerundet(xy(r))), (-.75, 0., .75), G("GLOB", 2.), G("ZLOB", .12))]
        if r["id"] == 110746490:                                 # Hintere Straße: Fortsetzung hinter der Einmündung in die K 4191
            q = shapely.LineString(gerundet(xy(r))).intersection(shapely.Point(496062, 5467062).buffer(32))
            o += [(g, (-.75, 0., .75), G("GHIN2", 5.), G("ZHIN2", .09)) for g in shapely.get_parts(q) if g.length > 10]
    for _, name, w, p in nebenwege(strassen, eigen):
        if name == "Hornbergstraße":
            o += [(shapely.LineString(q), (-1.4, -.65, 0., .65, 1.4), G("GHORN", 2.), G("ZHORN", .09)) for q in (p, gerundet(p))]
    print("Zusatzlinien", len(o), flush=True)
    return o
