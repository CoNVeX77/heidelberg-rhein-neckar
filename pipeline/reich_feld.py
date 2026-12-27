"""Fahrbahnhöhe der Ortsstraßen Reichartshausen als eine glatte Fläche.

roads.make_road_z mischt an Knoten und spitzen Gabeln die Längsprofile; in dem Hangort entstanden daraus Kanten bis 1,7 m Wölbung auf 4 m.
Hier wird die Höhe aller Ortsstraßen samt den Einmündungen in einem Raster von 1 m gemeinsam ausgeglichen: kleine Krümmung in jeder
Richtung, nah an der Mischung der Profile. Die vorhandenen Straßen liegen fest, frei sind sie nur in ZONEN (Einmündungen, Minikreisel,
Ortsmitte, K 4189). Außerhalb des Rasters gilt auf vorhandenen Straßen genau die alte Höhe.
"""
import os

import numpy as np
import shapely

RAND = 0.6                 # m über den Belag hinaus
LAM = float(os.environ.get("REICH_LAM", ".02"))
LAM_ALT = float(os.environ.get("REICH_LAMALT", ".05"))     # vorhandene Straße in den freien Zonen: näher am Bestand
ZIEL, ZIEL_ALT = float(os.environ.get("REICH_ZIEL", ".06")), .035                # m: Wölbung über 4 m, ab der die Gewichte steigen
RUNDEN = int(os.environ.get("REICH_RUNDEN", "60"))
DAEMPF = float(os.environ.get("REICH_DAEMPF", ".75"))
DECKEL_ALT = float(os.environ.get("REICH_DECKELALT", ".65"))
DECKEL = float(os.environ.get("REICH_DECKEL", "1.2"))        # m: weiter weicht die Fahrbahn nicht von der Profilhöhe ab
OBEN = float(os.environ.get("REICH_OBEN", "400"))
HOCH = float(os.environ.get("REICH_HOCH", "3"))
FELD = {}


def _spurzeilen(linien, nr, x0, y0, st):
    """Wölbung über 4 m auf Fahrlinien (Mitte und ±0,75 m, oder (Linie, Versätze, Gewicht, Ziel)), Höhen zwischen den Zellen gemittelt
    -> Spalten, Werte, Zeilen, Anzahl, Ziel je Zeile (NaN: nach Fläche)"""
    S, W, Z, n, zl = [], [], [], 0, []
    for l in linien:
        l, quer, gew, soll = l if isinstance(l, tuple) else (l, (-.75, 0, .75), 1.6, np.nan)
        s = np.arange(4, l.length - 4, .5)
        for o in quer:
            sp, we, ok = [], [], np.ones(len(s), bool)
            for d, f in ((-4, 1.), (0, -2.), (4, 1.)):
                p = [shapely.get_coordinates(shapely.line_interpolate_point(l, np.clip(s + d + q, 0, l.length))) for q in (-.75, 0, .75)]
                t = p[2] - p[0]
                t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
                q = p[1] + np.stack([-t[:, 1], t[:, 0]], 1) * o
                u, v = (q[:, 0] - x0) / st, (q[:, 1] - y0) / st
                j, i = np.floor(u).astype(int), np.floor(v).astype(int)
                a, b = u - j, v - i
                for di, dj, w in ((0, 0, (1 - a) * (1 - b)), (0, 1, a * (1 - b)), (1, 0, (1 - a) * b), (1, 1, a * b)):
                    k = nr[i + di, j + dj]
                    ok &= k >= 0
                    sp.append(k)
                    we.append(w * f)
            sp, we = np.stack(sp, 1)[ok], np.stack(we, 1)[ok]
            S.append(sp.ravel())
            W.append(we.ravel() * gew)
            zl.append(np.full(len(sp), soll * gew))
            Z.append(np.repeat(np.arange(len(sp)) + n, 12))
            n += len(sp)
    return np.concatenate(S), np.concatenate(W), np.concatenate(Z), n, np.concatenate(zl)


def rechnen(alle, neu, zonen, box, eben=None, st=1.0, spuren=(), halten=(), weich=(), vorgabe=()):
    """zonen: [(E, N, Radius)]; eben: (Fläche, Funktion) mit vorgegebener Zielhöhe"""
    import geo
    import roads
    from scipy import sparse
    from scipy.sparse.linalg import splu
    orig = roads.make_road_z
    ids = {r["id"] for r in neu}
    b = shapely.box(*box).buffer(60)
    nah = [r for r in alle if r["line"].intersects(b)]
    alt = [r for r in nah if r["id"] not in ids]
    fa, fn = orig(alt, lambda x, y: np.full(len(x), np.nan)), orig(nah, geo.sample)
    Pn, Pa = (roads.ground_polygon(q).buffer(RAND) for q in ([r for r in nah if r["id"] in ids], alt))
    Z = shapely.union_all([shapely.Point(e, n).buffer(r) for e, n, r, *_ in zonen])
    Zw = shapely.union_all([shapely.Point(e, n).buffer(r + 8) for e, n, r, *_ in zonen] + [Pn.buffer(6)])
    x0, y0, x1, y1 = np.floor(shapely.union(Pn, Pa.intersection(Zw)).bounds) + [-2, -2, 3, 3]
    X, Y = np.meshgrid(np.arange(x0, x1, st), np.arange(y0, y1, st))
    for g in (Pn, Pa, Z, Zw):
        shapely.prepare(g)
    inn, ina = shapely.contains_xy(Pn, X, Y), shapely.contains_xy(Pa, X, Y)
    inz = shapely.contains_xy(Z, X, Y)
    D = inn | (ina & shapely.contains_xy(Zw, X, Y))
    t, za = np.full(X.shape, np.nan), np.full(X.shape, np.nan)
    t[D] = fn(X[D], Y[D])
    za[D] = fa(X[D], Y[D])
    ina = D & np.isfinite(za)                                    # hier trägt eine vorhandene Straße
    for e, n, r in halten:                                       # vorhandene Straße bleibt trotz Zone
        inz &= np.hypot(X - e, Y - n) > r
    fest = ina & ~inz
    t[ina] = za[ina]
    lam = np.where(ina, LAM_ALT, LAM)
    for e, n, r, *f in zonen:
        if f:
            lam[(np.hypot(X - e, Y - n) < r)] *= f[0]
    tol, ziel, deckel = np.full(X.shape, .25), np.full(X.shape, np.nan), np.full(X.shape, DECKEL)
    for e, n, r, f, to, zw, de, gel in weich:                         # Ortsstraße: Bindung ans Gelände, Spielraum, Zielwölbung, größte Abweichung
        k = np.clip(1.5 - np.hypot(X - e, Y - n) / r, 0, 1) * ~ina
        lam, tol = lam * (1 - (1 - f) * k), tol + (to - tol) * k
        ziel[k > .5], deckel[k > 0] = zw, de
        if gel:                                               # Kehre am Hang: ans Gelände selbst binden, nicht ans geglättete Längsprofil
            q = D & (k > 0)
            t[q] += k[q] * (geo.sample(X[q], Y[q]) - t[q])
    deckel[ina] = np.minimum(deckel[ina], DECKEL_ALT)
    for flaeche, fkt, bindung in vorgabe:                        # eigens entworfene Längsprofile
        k = D & ~ina & shapely.contains_xy(flaeche, X, Y)
        p = np.column_stack([X[k], Y[k]])
        t[k], lam[k] = fkt(p), bindung(p)
    if eben:
        k = D & shapely.contains_xy(eben[0], X, Y)
        t[k] = eben[1](np.column_stack([X[k], Y[k]]))
        lam[k] = .15
    nr = np.full(X.shape, -1)
    nr[D] = np.arange(D.sum())
    n = D.sum()
    T, F, L = t[D], fest[D], lam[D]
    zeilen = []
    for dy, dx, w in ((0, 1, 1.), (1, 0, 1.), (1, 1, .5), (1, -1, .5)):      # auch schräg, damit jede Fahrtrichtung zählt
        m = nr[max(dy, 0):nr.shape[0] - max(dy, 0), 1:-1]
        i, j = np.mgrid[dy:nr.shape[0] - dy, 1:nr.shape[1] - 1]
        a, c, e = nr[i - dy, j - dx], nr[i, j], nr[i + dy, j + dx]
        k = (a >= 0) & (c >= 0) & (e >= 0)
        zeilen.append((a[k], c[k], e[k], np.full(k.sum(), 16. / (st * st) * w)))
    a, c, e, w = (np.concatenate(q) for q in zip(*zeilen))
    r = np.arange(len(a))
    A = sparse.csr_matrix((np.r_[w, -2 * w, w], (np.r_[r, r, r], np.r_[a, c, e])), (len(a), n))
    extra = np.zeros(0)
    if len(spuren):
        sp, we, ze, m, extra = _spurzeilen(spuren, nr, x0, y0, st)
        A = sparse.vstack([A, sparse.csr_matrix((we, (ze, sp)), (m, n))]).tocsr()
        c = np.r_[c, sp[::12]]
        a = np.r_[a, sp[::12]]
    u = np.flatnonzero(~F)
    Au, c0 = A[:, u], A[:, np.flatnonzero(F)] @ T[F]
    z = T.copy()
    g = np.ones(len(a))
    tol, ziel, deckel = tol[D], ziel[D], deckel[D]
    zi = np.where(ina[D][c], ZIEL_ALT, np.where(np.isfinite(ziel[c]), ziel[c], ZIEL))
    e = np.flatnonzero(np.isfinite(extra)) + len(zi) - len(extra)
    zi[e] = extra[e - len(zi) + len(extra)]
    hoch, unten, oben = np.full(len(zi), 2.), np.full(len(zi), .15), np.full(len(zi), 60.)
    hoch[e], unten[e], oben[e] = HOCH, .02, OBEN                # Zusatzlinien: der größte Wert zählt, nicht das Mittel
    L0, w = L.copy(), np.ones(n)
    print("Feld: Zellen", n, "frei", len(u), "Bedingungen", len(a), flush=True)
    for _ in range(RUNDEN):
        M = (Au.T @ sparse.diags(g) @ Au + sparse.diags(L[u])).tocsc()
        z[u] = splu(M, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True)).solve(L[u] * T[u] - Au.T @ (g * c0))
        k = np.abs(A @ z)
        g = g ** DAEMPF * np.clip((k / zi) ** hoch, unten, oben) ** (1 - DAEMPF)
        d = np.abs(z - T)
        L = L0 * np.clip((d / tol) ** 2, 1, 40.)
        w = w ** DAEMPF * 10 ** ((1 - DAEMPF) * np.clip((d - deckel) / .05, 0, 7))  # Deckel: gedämpft ansteigende Sperre
        L = L * w
    K = np.abs(A @ z) * 100
    d = z - T
    print("Feld: %d Zellen, davon fest %d; K > 5,1 cm %.2f %%, > 10 cm %.2f %%, größte %.1f cm; Abstand zur Profilhöhe Mittel %.3f, 99 %% %.2f, größter %.2f m" % (
        n, F.sum(), (K > 5.1).mean() * 100, (K > 10).mean() * 100, K.max(), np.abs(d).mean(), np.quantile(np.abs(d), .99), np.abs(d).max()), flush=True)
    P = np.column_stack([X[D], Y[D]])
    for nm, v, q in (("K", K, P[c]), ("Abstand", np.abs(d), P)):
        o = []
        for i in np.argsort(-v)[:4000]:
            if all(np.hypot(*(q[i] - q[j])) > 15 for j in o):
                o.append(i)
        print("  größte", nm, [(round(float(v[i]), 2), *map(int, q[i])) for i in o[:10]])
    for nm, i in (("Ortsstraßen", ~ina[D]), ("Bestand frei", ina[D] & ~F)):
        print("  %s: K 95 %% %.1f, 99 %% %.1f cm; Abstand 95 %% %.2f, 99 %% %.2f m" % (nm, *np.quantile(K[i[c]], (.95, .99)), *np.quantile(np.abs(d[i]), (.95, .99))))
    for zone in zonen:
        q = np.hypot(X[D] - zone[0], Y[D] - zone[1]) < zone[2]
        q1 = q & ina[D]
        print("  Zone E%.0f N%.0f: vorhandene Straße %.2f bis %.2f m, K größte %.1f cm" % (zone[0], zone[1], d[q1].min() if q1.any() else 0, d[q1].max() if q1.any() else 0, K[q[c]].max() if q[c].any() else 0))
    H = np.full(X.shape, np.nan)
    H[D] = z
    S = np.zeros(X.shape, bool)
    S[D] = F
    FELD.update(x0=x0, y0=y0, st=st, H=_fuellen(H), D=D, S=S, ids=ids, P=shapely.union(Pn, Pa.intersection(Zw)))
    shapely.prepare(FELD["P"])
    return FELD


def _fuellen(H):
    """zwei Zellen über den Rand hinaus geradlinig fortsetzen"""
    H = H.copy()
    for _ in range(3):
        s, w = np.zeros(H.shape), np.zeros(H.shape)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    a, b = np.roll(H, (dy, dx), (0, 1)), np.roll(H, (2 * dy, 2 * dx), (0, 1))
                    v = np.where(np.isfinite(b), 2 * a - b, np.nan)
                    k = np.isfinite(v)
                    s[k] += v[k]
                    w[k] += 1
        k = ~np.isfinite(H) & (w > 0)
        H[k] = s[k] / w[k]
    return H


def hoehe(x, y):
    """-> Höhe, NaN außerhalb des Rasters und wo nur die feste alte Straße liegt"""
    f = FELD
    x, y = np.asarray(x, float), np.asarray(y, float)
    u, v = (x - f["x0"]) / f["st"], (y - f["y0"]) / f["st"]
    j, i = np.floor(u).astype(int), np.floor(v).astype(int)
    ok = (i >= 0) & (j >= 0) & (i < f["H"].shape[0] - 1) & (j < f["H"].shape[1] - 1)
    z = np.full(len(x), np.nan)
    i, j, a, b = i[ok], j[ok], u[ok] - j[ok], v[ok] - i[ok]
    H, S = f["H"], f["S"]
    h = (H[i, j] * (1 - a) + H[i, j + 1] * a) * (1 - b) + (H[i + 1, j] * (1 - a) + H[i + 1, j + 1] * a) * b
    drin = shapely.contains_xy(f["P"], x[ok], y[ok]) & ~(S[i, j] & S[i, j + 1] & S[i + 1, j] & S[i + 1, j + 1])
    z[ok] = np.where(drin, h, np.nan)
    return z


def make_road_z(orig):
    def bauen(cand, fallback):
        if not FELD or not any(r["id"] in FELD["ids"] for r in cand):
            return orig(cand, fallback)
        fn = orig(cand, fallback)
        fa = orig([r for r in cand if r["id"] not in FELD["ids"]], lambda x, y: np.full(len(x), np.nan))

        def f(x, y):
            x, y = np.asarray(x, float), np.asarray(y, float)
            if not len(x):
                return np.zeros(0)
            a, h = np.asarray(fa(x, y), float), hoehe(x, y)
            z = np.where(np.isfinite(a), a, fn(x, y))
            return np.where(np.isfinite(h), h, z)
        return f
    return bauen
