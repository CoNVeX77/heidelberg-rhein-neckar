"""Neue Fahrbahnhöhe an den Einmündungen und Wegstößen der L 590.

roads.make_road_z mittelt die nächsten Stationen aller Wege, eine Nebenstraße zieht die Landstraße mit (Kuppen bis 48 cm auf 4 m). Hier wird die
fertige Fahrbahn der KARTE in Zonen um die Stellen neu ausgeglichen: Unbekannte sind die Höhen in einem Raster von 0,5 m, Bedingungen die Wölbung
auf allen Fahrlinien (durchgehende Straße mit Radspuren, Nebenwege, Zweige, Abbiegelinien, Verkehrsspuren) und die Nähe zum Bestand. Außerhalb der
Zonen ist die Änderung genau null.

    python l590_feld.py zonen.json FELD.pkl [Schlüssel=Wert ...]
"""
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
import shapely
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.sparse.linalg import splu

import l590_basis as B
import l590_durch as DU

ST = .5
PAR = dict(lam=.004, kapp=.25, haupt=3.4, neben=7.5, abbiegen=9., g_haupt=1.8, g_neben=1., g_abb=.4, quer_h=.045, quer_n=.09, g_quer=1.2, steil=.6, unten=5., g_dz=0., dz_h=.1, lam_ab=1., deckel=60., flaeche=.18, flaeche_ziel=5., runden=16, ring=8., g_ring=3., knick=6., g_knick=3., g_durch=0., durch=16., lang=0.)
RAND = .75


def glatt(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def bilinear(p, x0, y0):
    u, v = (p[:, 0] - x0) / ST, (p[:, 1] - y0) / ST
    j, i = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b = u - j, v - i
    return i, j, ((0, 0, (1 - a) * (1 - b)), (0, 1, a * (1 - b)), (1, 0, (1 - a) * b), (1, 1, a * b))


def abbiegen(s, m, ort, r):
    """Nebenachse s ab Knoten -> Bogen Radius r -> andere Achse m ab Knoten"""
    u, v = s[min(24, len(s) - 1)] - s[0], m[min(24, len(m) - 1)] - m[0]
    if np.hypot(*u) < .5 or np.hypot(*v) < .5:
        return None
    u, v = u / np.hypot(*u), v / np.hypot(*v)
    w = np.arccos(np.clip(u @ v, -1, 1))
    t = r / max(np.tan(w / 2), .15)
    if t > 25 or w > 2.8:
        return None
    a, b = ort + u * t, ort + v * t
    mi = ort + (u + v) / np.hypot(*(u + v)) * r / np.sin(w / 2)
    f0, f1 = a - mi, b - mi
    w0 = np.arctan2(f0[1], f0[0])
    dw = (np.arctan2(f1[1], f1[0]) - w0 + np.pi) % (2 * np.pi) - np.pi
    q = np.linspace(0, 1, 24)
    return B.dicht(np.vstack([a + u * 9, mi + r * np.c_[np.cos(w0 + dw * q), np.sin(w0 + dw * q)], b + v * 9]))


def linien(W, an, zonen, spuren, par):
    """-> [(Art, Punkte im Schritt 0,25 m)]; Art haupt | neben | abbiegen | ring | knick | durch"""
    import vorfahrt as V
    Z = shapely.union_all([shapely.Point(z[0], z[1]).buffer(z[2] + 6) for z in zonen])
    shapely.prepare(Z)
    L = []
    for n, x in an.items():
        r0, i0 = x[0]
        ort = np.asarray(r0["xy"], float)[i0][:2]
        if not shapely.contains_xy(Z, *ort):
            continue
        arme = V._arme(an, n)
        if len(x) == 1 and not (i0 in (0, len(r0["nodes"]) - 1)):          # Stützpunkt mitten im Weg
            continue
        q = [B.dicht(V._kette(an, a, 60.)[1]) for a in arme]
        rg = [V.rang(a[0]) for a in arme]
        for i in range(len(arme)):
            if len(q[i]) > 40:
                for o in (-.75, 0, .75):
                    L.append(("haupt" if rg[i] <= 3 else "neben", B.versatz(q[i], o)[:241]))
                L.append(("querh" if rg[i] <= 3 else "quern", q[i][:241]))
            for j in range(i):
                if len(q[i]) < 5 or len(q[j]) < 5:
                    continue
                c = float(V._kurs(arme[i]) @ V._kurs(arme[j]))
                if c < -.8:                                                  # geradeaus
                    h = max(rg[i], rg[j]) <= 3
                    p = np.vstack([q[i][1:][::-1], q[j]])
                    for o in ((-2.25, -1.5, -.75, 0, .75, 1.5, 2.25) if h else (-1.5, -.75, 0, .75, 1.5)):
                        L.append(("haupt" if h else "neben", B.versatz(p, o)))
                else:
                    for r in (4, 6, 8):
                        b = abbiegen(q[i], q[j], ort, r)
                        if b is not None:
                            L.append(("abbiegen", b))
    for nm, p, y, k in spuren:
        d = B.dicht(p)
        k = shapely.contains_xy(Z, *d.T)
        g = np.flatnonzero(k)
        for s in np.split(g, np.flatnonzero(np.diff(g) > 1) + 1):
            if len(s) > 40:
                for o in (-.75, 0, .75):
                    L.append(("haupt", B.versatz(d[max(s[0] - 20, 0):s[-1] + 20], o)))
    for r, q in DU.ringe(W, Z):                                                  # Kreisel als geschlossene Linie, dazu die Verkehrsspuren im Umlauf
        for o in (-1.5, -.75, 0, .75, 1.5):
            L.append(("ring", B.versatz(q, o)))
        for _, v in DU.umlauf(spuren, r):
            for o in (-.75, 0, .75):
                L.append(("ring", B.versatz(v, o)))
    for n, x in an.items():                                                      # durch den Knoten hindurch, 30 m davor bis 30 m dahinter
        if not shapely.contains_xy(Z, *np.asarray(x[0][0]["xy"], float)[x[0][1]][:2]) or len({r["id"] for r, _ in x}) < 2:
            continue
        for a, b, r, w, l in DU.paare(an, n)[0]:
            kn = all({"L 590", "L 532"} & set(str(q[0]["ref"]).split(";")) for q in (a, b)) and not DU.geschlossen(a[0]) and not DU.geschlossen(b[0]) and 60 < w < 155
            if kn or par["g_durch"] > 0:
                for o in (-.75, 0, .75):
                    L.append(("knick" if kn else "durch", B.versatz(l, o)))
    if par["lang"] > 0:                                                          # Nebenwege in ganzer Länge, an beiden Enden 6 m gerade weiter
        for w in W:
            if w["bridge"] or w.get("tunnel") or {"L 590", "L 532"} & set(str(w["ref"]).split(";")) or DU.geschlossen(w) or not w["line"].intersects(Z):
                continue
            q = np.asarray(w["xy"], float)[:, :2]
            u, v = q[0] - q[1], q[-1] - q[-2]
            g = B.dicht(np.vstack([q[0] + u / max(np.hypot(*u), 1e-6) * 6, q, q[-1] + v / max(np.hypot(*v), 1e-6) * 6]))
            i = np.flatnonzero(shapely.contains_xy(Z, *g.T))
            if len(i) > 40:
                for o in (-.75, 0, .75):
                    L.append(("neben", B.versatz(g[max(i[0] - 16, 0):i[-1] + 17], o)))
    return L


def zone_rechnen(a):
    nr, zonen, T, sw, L, fest, par = a
    t0 = time.time()
    F = B.Flaeche(T, sw)
    S = F.T[~F.sw][:, :, [0, 2]]
    poly = shapely.union_all(shapely.polygons(np.stack([S[:, :, 0] + B.OX, B.OZ - S[:, :, 1]], -1)), grid_size=.001).buffer(.004).buffer(-.004)
    Z = shapely.union_all([shapely.Point(z[0], z[1]).buffer(z[2]) for z in zonen])
    P0 = poly.intersection(Z.buffer(9))
    x0, y0, x1, y1 = np.floor(P0.bounds) + [-2, -2, 3, 3]
    X, Y = np.meshgrid(np.arange(x0, x1, ST), np.arange(y0, y1, ST))
    P = np.c_[X.ravel(), Y.ravel()]
    shapely.prepare(poly)
    D = shapely.dwithin(P0, shapely.points(P), RAND) if False else shapely.contains_xy(P0.buffer(RAND), *P.T)
    p = P[D]
    aussen = ~shapely.contains_xy(poly, *p.T)
    q = p.copy()
    innen = poly.buffer(-.01)
    if aussen.any():
        q[aussen] = shapely.get_coordinates(shapely.get_point(shapely.shortest_line(shapely.points(p[aussen]), innen), 1))
    alt = F.hoehe(B.ac(q), weit=.003)
    print(nr, "Zellen", len(p), "ohne Höhe", int(np.isnan(alt).sum()), flush=True)
    gut = np.isfinite(alt)
    D[np.flatnonzero(D)[~gut]] = False
    p, alt, aussen = p[gut], alt[gut], aussen[gut]
    # über den Rand hinaus mit der Neigung am Rand weiterführen
    d = np.min([np.hypot(p[:, 0] - z[0], p[:, 1] - z[1]) - z[2] for z in zonen], axis=0)        # < 0: in der Zone
    F_ = d >= -.5
    if fest is not None and not fest.is_empty:
        F_ |= shapely.contains_xy(fest, *p.T)
    n = len(p)
    nm = np.full(X.shape, -1)
    nm[D.reshape(X.shape)] = np.arange(n)
    zeilen, ziel, gew, art = [], [], [], []
    m0 = 0
    sp, we, ze, re_ = [], [], [], []

    def dazu(s, w, zi, g, k):
        nonlocal m0
        ze.append(np.repeat(np.arange(len(s)) + m0, s.shape[1]))
        sp.append(s.ravel())
        we.append((w * g[:, None]).ravel())
        ziel.append(zi)
        gew.append(g)
        art.append(np.full(len(s), k))
        m0 += len(s)
    for schritt, fl in ((2, par["flaeche"]), (1, par["flaeche"] * .3)):
        for dy, dx, f in ((0, 1, 1.), (1, 0, 1.), (1, 1, .5), (1, -1, .5)):
            dy, dx = dy * schritt, dx * schritt
            i, j = np.mgrid[abs(dy):nm.shape[0] - abs(dy), abs(dx):nm.shape[1] - abs(dx)]
            a_, c_, e_ = nm[i - dy, j - dx], nm[i, j], nm[i + dy, j + dx]
            k = (a_ >= 0) & (c_ >= 0) & (e_ >= 0)
            s = np.stack([a_[k], c_[k], e_[k]], 1)
            st_ = par["steil"] * ST * np.hypot(dy, dx)      # steiler 60 %: zwei Straßen auf verschiedener Höhe, keine Fläche
            k2 = ~F_[s].all(1) & (np.abs(alt[s[:, 0]] - alt[s[:, 1]]) < st_) & (np.abs(alt[s[:, 1]] - alt[s[:, 2]]) < st_)
            k2 &= ~aussen[s].any(1)
            s = s[k2]
            f16 = 16. / (schritt * ST) ** 2 * f
            dazu(s, np.tile([f16, -2 * f16, f16], (len(s), 1)), np.full(len(s), par["flaeche_ziel"] / 100 * (1.6 if schritt == 1 else 1)), np.full(len(s), fl), 9)
    for i, (k, l) in enumerate(L):
        if len(l) < 40:
            continue
        if k.startswith("quer"):                                                # Querneigung: Höhe rechts gegen links der Achse
            b = 2.4 if k == "querh" else 2.
            m = np.arange(0 if k == "querh" else 16, len(l), 2)
            S_, W_, ok = [], [], np.ones(len(m), bool)
            for o, f in ((b, 1.), (-b, -1.)):
                v = B.versatz(l, o)[m]
                ii, jj, e4 = bilinear(v, x0, y0)
                dr = (ii >= 0) & (jj >= 0) & (ii < nm.shape[0] - 1) & (jj < nm.shape[1] - 1)
                ok &= dr & shapely.contains_xy(poly, *v.T)
                ii, jj = np.where(dr, ii, 0), np.where(dr, jj, 0)
                for di, dj, w in e4:
                    c = nm[ii + di, jj + dj]
                    ok &= c >= 0
                    S_.append(c)
                    W_.append(w * f / (2 * b))
            S_, W_ = np.stack(S_, 1)[ok], np.stack(W_, 1)[ok]
            fr = ~F_[S_].all(1) if len(S_) else np.zeros(0, bool)
            if fr.any():
                q_ = par["quer_h"] if k == "querh" else par["quer_n"]
                dazu(S_[fr], W_[fr], np.full(fr.sum(), q_), np.full(fr.sum(), par["g_quer"] * (1 if k == "querh" else .4)), 4 if k == "querh" else 5)
            continue
        m = np.arange(16, len(l) - 16, 2)
        tr = [bilinear(l[m + o], x0, y0) for o in (-16, 0, 16)]
        S_, W_, ok = [], [], np.ones(len(m), bool)
        for (ii, jj, e4), f in zip(tr, (1., -2., 1.)):
            dr = (ii >= 0) & (jj >= 0) & (ii < nm.shape[0] - 1) & (jj < nm.shape[1] - 1)
            ok &= dr
            ii, jj = np.where(dr, ii, 0), np.where(dr, jj, 0)
            for di, dj, w in e4:
                c = nm[ii + di, jj + dj]
                ok &= c >= 0
                S_.append(c)
                W_.append(w * f)
        ok &= np.all([shapely.contains_xy(poly, *l[m + o].T) for o in (-16, 0, 16)], axis=0)
        if not ok.any():
            continue
        yl = F.hoehe(B.ac(l) + [.0013, .0029])
        spr = np.r_[0, np.cumsum(~(np.abs(np.diff(yl)) < .15))]                # Lücke oder Kante über 60 %: keine Fahrlinie
        ok &= spr[m + 16] == spr[m - 16]
        if not ok.any():
            continue
        S_, W_ = np.stack(S_, 1)[ok], np.stack(W_, 1)[ok]
        fr = ~F_[S_].all(1)
        if not fr.any():
            continue
        vor = np.abs((alt[S_] * W_).sum(1)).max()
        # Ziel je Stelle: nicht schlechter als vorher im Umkreis von 2 m, sonst wandert der Buckel nur
        ka = np.zeros(len(m))
        ka[ok] = np.abs((alt[S_] * W_).sum(1)) * 100
        ka = np.max([np.r_[np.zeros(max(v, 0)), ka, np.zeros(max(-v, 0))][max(-v, 0):][:len(m)] for v in range(-4, 5)], axis=0)[ok]
        S_, W_ = S_[fr], W_[fr]
        if k == "haupt" and par["g_dz"] > 0:                                    # keine langen Wellen: Höhe der durchgehenden Fahrbahn nahe am Bestand
            Sm, Wm = S_[:, 4:8], W_[:, 4:8] / -2.
            re_.append((m0, (alt[Sm] * Wm).sum(1) * par["g_dz"]))
            dazu(Sm, Wm, np.full(len(Sm), par["dz_h"]), np.full(len(Sm), par["g_dz"]), 6)
        zi = par["haupt"] if k == "haupt" else np.full(len(S_), par[k]) if k in ("ring", "knick") else np.clip(ka[fr] * .97, par["unten"], par[k])
        g = par["g_haupt"] if k == "haupt" else par["g_neben"] if k == "neben" else par["g_abb"] if k == "abbiegen" else par["g_" + k]
        dazu(S_, W_, np.full(len(S_), 1.) * zi / 100, np.full(len(S_), g), dict(haupt=1, neben=2, abbiegen=3, ring=7, knick=8, durch=10)[k])
    # Zellen neben dem Belag (nur Stütze für das Mitteln am Rand): dieselbe Änderung wie die nächste Zelle auf dem Belag
    ia, ii = np.flatnonzero(aussen & ~F_), np.flatnonzero(~aussen)
    jn = ii[cKDTree(p[ii]).query(p[ia])[1]]
    rechts = np.zeros(m0 + len(ia))
    rechts[m0:] = 3. * (alt[ia] - alt[jn])
    for a_, v in re_:
        rechts[a_:a_ + len(v)] = v
    dazu(np.stack([ia, jn], 1), np.tile([1., -1.], (len(ia), 1)), np.full(len(ia), 1.), np.full(len(ia), 3.), 0)
    ziel, gew, art = map(np.concatenate, (ziel, gew, art))
    A = sparse.csr_matrix((np.concatenate(we), (np.concatenate(ze), np.concatenate(sp))), (m0, n))
    u = np.flatnonzero(~F_)
    Au, c0 = A[:, u].tocsr(), A[:, np.flatnonzero(F_)] @ alt[F_] - rechts
    z, g = alt.copy(), np.ones(m0)
    L0 = np.full(n, par["lam"])
    linie = np.zeros(n, bool)                                                   # abseits aller Fahrlinien (Parkplätze, Höfe) stärker am Bestand halten
    linie[A[np.flatnonzero(np.isin(art, (1, 2, 3, 7, 8, 10)))].indices] = True
    ab = np.flatnonzero(~linie)
    if len(ab) and linie.any():
        L0[ab] *= 1 + (par["lam_ab"] - 1) * np.clip((cKDTree(p[linie]).query(p[ab])[0] - 1.5) / 3, 0, 1)
    Lx = L0.copy()
    for _ in range(int(par["runden"])):
        M = (Au.T @ sparse.diags(g) @ Au + sparse.diags(Lx[u])).tocsc()
        z[u] = splu(M, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True)).solve(Lx[u] * alt[u] - Au.T @ (g * c0))
        k = np.abs(A @ z - rechts) / gew
        g = np.where(art == 0, 1., np.sqrt(g * np.clip((k / ziel) ** 2, .1, 60.)))
        Lx = L0 * np.clip((np.abs(z - alt) / par["kapp"]) ** 2, 1, par["deckel"])
    k, kv = np.abs(A @ z - np.where(art == 6, rechts, 0)) / gew * 100, np.abs(A @ alt - np.where(art == 6, rechts, 0)) / gew * 100
    aus = ["%s Zonen %d Zellen %d frei %d Bed. %d %.0f s" % (nr, len(zonen), n, len(u), m0, time.time() - t0)]
    for i, nn in ((1, "haupt"), (2, "neben"), (3, "abbiegen"), (7, "ring"), (8, "knick"), (10, "durch"), (4, "quer haupt %"), (5, "quer neben %"), (6, "dz haupt"), (9, "fläche")):
        if (art == i).any():
            aus.append("%s %.1f->%.1f" % (nn, kv[art == i].max(), k[art == i].max()))
    aus.append("dz %.2f..%.2f m, 99,5 %% %.2f" % ((z - alt).min(), (z - alt).max(), np.quantile(np.abs(z - alt), .995)))
    print(" | ".join(aus), flush=True)
    H, O = np.full(X.shape, np.nan), np.full(X.shape, np.nan)
    H[D.reshape(X.shape)], O[D.reshape(X.shape)] = z, alt
    return dict(nr=nr, zonen=zonen, x0=x0, y0=y0, H=H, O=O, T=T, sw=sw)


def gruppen(zonen):
    g = list(range(len(zonen)))
    for i, a in enumerate(zonen):
        for j in range(i):
            b = zonen[j]
            if np.hypot(a[0] - b[0], a[1] - b[1]) < a[2] + b[2] + 14:
                k, m = g[i], g[j]
                g = [m if x == k else x for x in g]
    return [[z for z, x in zip(zonen, g) if x == k] for k in dict.fromkeys(g)]


def main(ein, aus, *par):
    import roads
    import vorfahrt as V
    p = {**PAR, **{a.split("=")[0]: float(a.split("=")[1]) for a in par}}
    ein = json.load(open(ein))
    W = roads.load_roads()
    an = V._netz(W)
    T, sw = pickle.load(open(B.R / "bau/belag_T.pkl", "rb")), pickle.load(open(B.R / "bau/belag_sw.pkl", "rb"))
    c = np.c_[T.mean(1)[:, 0] + B.OX, B.OZ - T.mean(1)[:, 2]]
    sp = B.ki_spuren()
    au = []
    fest = shapely.union_all([shapely.Point(e, n).buffer(r) for e, n, r in ein.get("fest", [])] + [w["line"].buffer(w["w"] / 2 + 1.5) for w in W if w["bridge"] and w["line"].distance(shapely.Point(498900, 5467100)) < 9000])
    shapely.prepare(fest)
    nur = os.environ.get("L590_NUR")                      # nur zum Abstimmen: Gruppen wie G01,G07
    for i, z in enumerate(gruppen(ein["zonen"])):
        if nur and "G%02d" % i not in nur:
            continue
        L = linien(W, an, z, sp, p)
        k = np.min([np.hypot(*(c - q[:2]).T) - q[2] for q in z], axis=0) < 45
        e = (*np.round(np.mean([q[:2] for q in z], 0)).astype(int),)
        au.append(("G%02d E%d N%d" % (i, *e), z, T[k], sw[k], L, fest, {**p, **ein.get("par", {})}))
    with Pool(min(4, len(au), int(os.environ.get("L590_PROZESSE", 4)))) as pool:
        o = pool.map(zone_rechnen, sorted(au, key=lambda a: -len(a[1])), chunksize=1)
    pickle.dump(o, open(aus, "wb"), 4)


if __name__ == "__main__":
    main(*sys.argv[1:])
