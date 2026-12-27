"""Gelände am Haus und steile Böschungen neben den Ortsstraßen nacharbeiten.

Die neue Fahrbahn zieht das Gelände an ihrem Rand mit. An einigen Häusern lag es danach unter dem Wandfuß, und zwischen Gehweg und altem
Gelände standen Böschungen über 200 %. Hier werden nur Höhen freier Geländeecken geändert (1GRASS, 1DIRT); Ecken, die auch Fahrbahn, Gehweg,
Bordstein oder die Blockkante benutzen, bleiben. Läuft auf dem fertigen Block „mit“, verglichen wird mit dem Block „ohne“.
"""
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree

BODEN = ("1GRASS", "1DIRT")
STEIL, HOECHSTENS = 1.9, .6                # Neigung, m Änderung je Ecke


class Flaeche:
    def __init__(s, t):
        d = (t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 2] - t[:, 0, 2]) - (t[:, 1, 2] - t[:, 0, 2]) * (t[:, 2, 0] - t[:, 0, 0])
        s.k = np.flatnonzero(np.abs(d) > 1e-7)
        s.t, s.d = t[s.k], d[s.k]
        s.b = shapely.STRtree(shapely.polygons(s.t[:, :, [0, 2]]))

    def __call__(s, p):
        """-> Höhe, Dreieck (-1: keins)"""
        i, j = s.b.query(shapely.points(p), predicate="intersects")
        a, b, c, q = s.t[j, 0], s.t[j, 1], s.t[j, 2], p[i]
        u = ((q[:, 0] - a[:, 0]) * (c[:, 2] - a[:, 2]) - (q[:, 1] - a[:, 2]) * (c[:, 0] - a[:, 0])) / s.d[j]
        v = ((b[:, 0] - a[:, 0]) * (q[:, 1] - a[:, 2]) - (b[:, 2] - a[:, 2]) * (q[:, 0] - a[:, 0])) / s.d[j]
        h = a[:, 1] + u * (b[:, 1] - a[:, 1]) + v * (c[:, 1] - a[:, 1])
        z, n = np.full(len(p), np.nan), np.full(len(p), -1)
        o = np.argsort(h)
        z[i[o]], n[i[o]] = h[o], s.k[j[o]]
        return z, n


def _neigung(t):
    m = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return np.hypot(m[:, 0], m[:, 2]) / np.maximum(np.abs(m[:, 1]), 1e-9), np.abs(m[:, 1]) / 2


def _fuesse(M):
    t = np.concatenate([np.asarray(m["v"])[:, :3][m["i"]] for m in M if m["name"].startswith("walls") and len(m["i"])]).astype(float)
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    e = e[np.abs(e[:, 0, 1] - e[:, 1, 1]) < .05]
    e = e[np.hypot(e[:, 0, 0] - e[:, 1, 0], e[:, 0, 2] - e[:, 1, 2]) > .5]
    return np.concatenate([e[:, 0] * (1 - s) + e[:, 1] * s for s in (.02, .25, .5, .75, .98)])


def nacharbeiten(datei, ohne, achsen):
    import kn5_read
    roh = bytearray(Path(datei).read_bytes())
    M = [m for m in kn5_read.read(datei)[2] if len(m["i"])]
    A = [m for m in kn5_read.read(ohne)[2] if len(m["i"])]
    alles = lambda N: np.concatenate([np.asarray(m["v"])[:, :3][m["i"]] for m in N if m["name"].startswith(("1ROAD", *BODEN))]).astype(float)
    G = [m for m in M if m["name"].startswith(BODEN)]
    V = [np.array(m["v"], np.float32) for m in G]
    fest = np.concatenate([np.asarray(m["v"])[np.unique(m["i"])][:, [0, 2]] for m in M if m["name"].startswith("1ROAD")])
    p = np.concatenate([v[:, :3] for v in V]).astype(float)
    ab = np.cumsum([0, *(len(v) for v in V)])
    T = np.concatenate([m["i"] + a for m, a in zip(G, ab)])
    _, eins, nr = np.unique(np.round(p * 500).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    nr = nr.ravel()
    q = p[eins]                                                     # gemeinsame Ecken einmal
    I = nr[T]
    b = np.minimum.reduce([np.abs(q[:, 0] - 19000), np.abs(q[:, 0] - 21000), np.abs(q[:, 2] - 1000), np.abs(q[:, 2] - 3000)])
    # Ecke eines anderen Netzes oder Kante einer Fahrbahn: fest
    frei = (cKDTree(fest).query(q[:, [0, 2]])[0] > .03) & (b > 15)
    # Ecken mit mehreren Höhen am selben Ort (Stützkante) bleiben
    _, k, z = np.unique(np.round(q[:, [0, 2]] * 200).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
    frei &= z[k.ravel()] == 1
    am_weg = shapely.union_all([shapely.LineString(a).buffer(14) for a in achsen])
    # Wandfüße im ganzen Block, die vorher auf dem Boden standen und jetzt frei sind (auch weiter weg vom Weg zieht das neue Netz am Gelände)
    P = _fuesse(M)
    alt = Flaeche(alles(A))(P[:, [0, 2]])[0]
    P = P[P[:, 1] - alt <= .02]
    jetzt = Flaeche(alles(M))(P[:, [0, 2]])[0]
    k = P[:, 1] - jetzt > .015
    print("Wandfuß-Proben neu frei vor der Nacharbeit:", int(k.sum()))
    nah = shapely.union(am_weg, shapely.union_all(shapely.buffer(shapely.points(P[k][:, [0, 2]]), 6)))
    shapely.prepare(nah)
    shapely.prepare(am_weg)
    frei &= shapely.contains_xy(nah, q[:, 0], q[:, 2])
    y0 = q[:, 1].copy()
    strasse = np.concatenate([np.asarray(m["v"])[:, :3][m["i"]] for m in M if m["name"].startswith("1ROAD")]).astype(float)
    bem = lambda q: _neigung(q[I])
    s, a = bem(q)
    mitte = lambda q: q[I].mean(1)
    naheach = shapely.contains_xy(am_weg, *mitte(q)[:, [0, 2]].T)
    print("Böschung über 200 %% vorher %.1f m², über 100 %% %.1f" % (a[(s > 2) & naheach].sum(), a[(s > 1) & naheach].sum()))
    # 1. steile Dreiecke: freie Ecken zum Mittel ihrer Nachbarn ziehen
    K = np.unique(np.sort(np.concatenate([I[:, [0, 1]], I[:, [1, 2]], I[:, [2, 0]]]), 1), axis=0)
    K = np.concatenate([K, K[:, ::-1]])
    l = 1 / np.maximum(np.hypot(*(q[K[:, 0]] - q[K[:, 1]])[:, [0, 2]].T), .05)
    ws = np.bincount(K[:, 0], l, len(q))
    for _ in range(60):
        s, a = bem(q)
        j = np.unique(I[(s > STEIL) & naheach])
        j = j[frei[j]]
        if not len(j):
            break
        m = np.bincount(K[:, 0], l * q[K[:, 1], 1], len(q))[j] / ws[j]
        q[j, 1] = np.clip(q[j, 1] + .3 * (m - q[j, 1]), y0[j] - HOECHSTENS, y0[j] + HOECHSTENS)
    # 2. Wandfüße: Gelände unter dem Fuß anheben
    for _ in range(8):
        z, d = Flaeche(np.concatenate([strasse, q[I]]))(P[:, [0, 2]])
        luecke = P[:, 1] - z
        k = np.flatnonzero((luecke > .015) & (luecke < .6))
        n = 0
        for i in k:
            j = d[i] - len(strasse)
            if j < 0:
                continue
            e = I[j][frei[I[j]]]
            if len(e):
                q[e, 1] = np.clip(q[e, 1] + (luecke[i] + .005) * (1.0 if len(e) == 3 else 1.5), y0[e] - HOECHSTENS, y0[e] + HOECHSTENS)
                n += 1
        if not n:
            break
    z = Flaeche(np.concatenate([strasse, q[I]]))(P[:, [0, 2]])[0]
    r = np.flatnonzero(P[:, 1] - z > .02)
    s, a = bem(q)
    print("Böschung über 200 %% nachher %.1f m², über 100 %% %.1f; Ecken bewegt %d, größte %.2f m; Wandfuß-Proben %d, noch frei %d" % (
        a[(s > 2) & naheach].sum(), a[(s > 1) & naheach].sum(), (np.abs(q[:, 1] - y0) > .001).sum(), np.abs(q[:, 1] - y0).max(), len(P), len(r)))
    for i in r[:20]:
        print("  Wandfuß frei E%.1f N%.1f %.2f m" % (P[i, 0] + 476000, 5469000 - P[i, 2], P[i, 1] - z[i]))
    o = np.flatnonzero((s > 2) & naheach & (a > .05))
    for i in o[np.argsort(-a[o])][:15]:
        c = q[I[i]].mean(0)
        print("  steil E%.1f N%.1f %.0f %% %.2f m²" % (c[0] + 476000, 5469000 - c[2], s[i] * 100, a[i]))
    dy = (q[:, 1] - y0)[nr]
    for m, v, a0 in zip(G, V, ab):
        v[:, 1] += dy[a0:a0 + len(v)].astype(np.float32)
        roh[m["vertex_offset"]:m["vertex_offset"] + v.nbytes] = v.tobytes()
    Path(datei).write_bytes(roh)


if __name__ == "__main__":
    import sys

    import reich_netz
    nacharbeiten(sys.argv[1], sys.argv[2], [np.c_[np.asarray(r["xy"], float)[:, 0] - 476000, 5469000 - np.asarray(r["xy"], float)[:, 1]] for r in reich_netz.wege()])
