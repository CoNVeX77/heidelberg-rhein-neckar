"""Unsichtbare Kollisionskörper für AC (1WALL).

AC wertet bei Wänden die Dreiecksausrichtung aus. Hauchdünne, doppelt belegte Flächen (Vorder- und Rückseite
deckungsgleich) kollidierten im Spiel nicht. Funktionierende
Referenzstrecken nutzen geschlossene Kästen mit nach außen zeigenden Flächen -> hier: durchgehendes Prisma
entlang einer Leitlinie, ohne innenliegende Stirnflächen, in räumlich kleinen Netzen (1-km-Zellen).
"""
import numpy as np


def wall_prism(P, thick=0.5, lo=-0.5, hi=1.1):
    """P: (n, 3) Leitlinie in AC-Koordinaten (y = Bezugshöhe, z. B. Fahrbahn). -> (V, T) oder None.

    Geschlossener Körper: Dicke thick mittig um die Leitlinie, Höhe lo..hi, Stirnflächen an beiden Enden.
    Alle Dreiecke zeigen nach außen (Rechte-Hand-Regel in AC-Koordinaten wie bei den übrigen Netzen).
    """
    P = np.asarray(P, np.float64)
    keep = np.r_[True, np.linalg.norm(np.diff(P[:, [0, 2]], axis=0), axis=1) > 0.05]
    P = P[keep]
    n = len(P)
    if n < 2:
        return None
    d = np.gradient(P[:, [0, 2]], axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    off = np.zeros((n, 3))
    off[:, 0], off[:, 2] = -d[:, 1] * thick / 2, d[:, 0] * thick / 2
    yl, yh = np.array([0.0, lo, 0.0]), np.array([0.0, hi, 0.0])
    V = np.vstack([P - off + yl, P - off + yh, P + off + yh, P + off + yl])      # Ecke c, Station i -> c * n + i
    i = np.arange(n - 1)
    T, C = [], []
    mid = (P[:-1] + P[1:]) / 2 + (yl + yh) / 2
    for c in range(4):
        a, b = c * n + i, ((c + 1) % 4) * n + i
        T += [np.column_stack([a, a + 1, b + 1]), np.column_stack([a, b + 1, b])]
        C += [mid, mid]
    tang = np.zeros((n, 3))
    tang[:, 0], tang[:, 2] = d[:, 0], d[:, 1]
    for st, sg in ((0, 1.0), (n - 1, -1.0)):                                     # Stirnflächen
        q = np.array([c * n + st for c in range(4)])
        T.append(np.array([[q[0], q[1], q[2]], [q[0], q[2], q[3]]]))
        C.append(np.tile(P[st] + (yl + yh) / 2 + tang[st] * sg * 0.2, (2, 1)))
    T, C = np.vstack(T), np.vstack(C)
    tri = V[T]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = (fn * (tri.mean(1) - C)).sum(1) < 0
    T[flip] = T[flip][:, ::-1]
    return V.astype(np.float32), T


def add_walls(k, name, runs, material, cell=1000.0, **kw):
    """runs: Liste von Leitlinien (n, 3) in AC-Koordinaten -> unsichtbare 1WALL-Netze je 1-km-Zelle. -> Anzahl Körper"""
    assert name.startswith("1WALL")
    cnt = 0
    for P in runs:
        P = np.asarray(P, np.float64)
        # an Zellgrenzen teilen, damit jedes Netz räumlich klein bleibt
        cid = np.floor(P[:, 0] / cell).astype(int) * 1000 + np.floor(P[:, 2] / cell).astype(int)
        cuts = [0] + [j for j in range(1, len(P)) if cid[j] != cid[j - 1]] + [len(P)]
        for a, b in zip(cuts[:-1], cuts[1:]):
            seg = P[max(0, a - 1):b] if a > 0 else P[a:b]                       # ein Punkt Überlappung
            vt = wall_prism(seg, **kw)
            if vt is None:
                continue
            cx, cz = int(np.floor(seg[-1, 0] / cell)) + 500, int(np.floor(seg[-1, 2] / cell)) + 500
            k.add_mesh(name, vt[0], vt[1], material, cast_shadows=False, visible=True, renderable=False,
                       lod_out=0.0, group=f"{name}_{cx}_{cz}")
            cnt += 1
    return cnt


def check(V, T):
    """-> (Anteil nach außen zeigender Dreiecke bezogen auf den Körperschwerpunkt je Dreieck grob, doppelte Flächen)"""
    tri = V[T]
    cen = np.round(tri.mean(1), 3)
    _, c = np.unique(cen, axis=0, return_counts=True)
    return int((c > 1).sum())
