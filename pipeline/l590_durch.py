"""Fahrlinien DURCH die Knoten: Linie von 30 m vor bis 30 m hinter dem Knoten für jedes befahrbare Paar von Ästen, dazu Kreisel
als geschlossene Linie und die Verkehrsspuren im Kreisel, zum Umlauf verbunden. Gebraucht von l590_feld.py.
"""
import numpy as np

import l590_basis as B
import vorfahrt as V

WEIT = 34.                          # 30 m und 4 m Arm der Wölbung


def geschlossen(r):
    return len(r["nodes"]) > 3 and r["nodes"][0] == r["nodes"][-1]


def _kette(an, a, weit):
    """wie vorfahrt._kette; auf einem geschlossenen Weg (Kreisel) am Schlussknoten weiter im Kreis"""
    r, i, s = a
    if geschlossen(r):
        p = np.asarray(r["xy"], float)[:, :2]
        n = len(p) - 1
        k = (i + s * np.arange(0, n)) % n
        return p[k]
    return V._kette(an, a, weit)[1]


def arme(an, n):
    """Äste am Knoten; am Schlussknoten eines Kreisels nur einmal je Richtung"""
    aus = []
    for r, i, s in V._arme(an, n):
        if geschlossen(r):
            m = len(r["nodes"]) - 1
            if any(x[0]["id"] == r["id"] and x[2] == s and x[1] % m == i % m for x in aus):
                continue
        aus.append((r, i, s))
    return aus


def fahrbar(a, b):
    """gibt es eine Richtung, in der man von a nach b oder von b nach a fahren darf"""
    def ein(x):                     # erlaubte Richtung in Stützpunktfolge: 1, -1 oder 0 (beide)
        return 1 if x[0]["oneway"] == "yes" or geschlossen(x[0]) else -1 if x[0]["oneway"] == "-1" else 0

    def hin(x):                     # vom Knoten weg
        return ein(x) in (0, x[2])

    def her(x):
        return ein(x) in (0, -x[2])
    return her(a) and hin(b) or her(b) and hin(a)


def paar(a, b, r):
    """Äste a, b (dicht, ab Knoten) -> (Linie, Öffnung in Grad); über 155 Grad gerade durch, sonst gerundet mit Radius r"""
    u, v = a[min(16, len(a) - 1)] - a[0], b[min(16, len(b) - 1)] - b[0]
    u, v = u / max(np.hypot(*u), 1e-9), v / max(np.hypot(*v), 1e-9)
    w = np.arccos(np.clip(u @ v, -1, 1))
    if w > 2.7:
        return B.dicht(np.vstack([a[::-1], b[1:]])), np.degrees(w)
    t = r / max(np.tan(w / 2), .15)
    k = int(round(t / .25))
    if k + 20 > min(len(a), len(b)) or t > 25:
        return None, np.degrees(w)
    q = np.linspace(0, 1, 40)[:, None]
    p0, p1 = a[k], b[k]             # Kegelschnitt durch die Berührpunkte, Scheitel am Knoten: für gerade Äste genau der Kreisbogen
    g = np.sin(w / 2)
    n = (1 - q) ** 2 + 2 * g * q * (1 - q) + q ** 2
    bo = ((1 - q) ** 2 * p0 + 2 * g * q * (1 - q) * a[0] + q ** 2 * p1) / n
    return B.dicht(np.vstack([a[k + 1:][::-1], bo, b[k + 1:]])), np.degrees(w)


def paare(an, n, radien=(6, 8, 12), weit=WEIT):
    """-> [(Ast a, Ast b, Radius, Öffnung, Linie)], Zahl der nur gegen die Fahrtrichtung möglichen Paare"""
    ar = arme(an, n)
    q = [B.dicht(_kette(an, a, weit))[:int(weit * 4) + 1] for a in ar]
    aus, gegen = [], 0
    for i in range(len(ar)):
        for j in range(i):
            if min(len(q[i]), len(q[j])) < 20:
                continue
            if not fahrbar(ar[i], ar[j]):
                gegen += 1
                continue
            for r in radien:
                l, w = paar(q[i], q[j], r)
                if l is not None:
                    aus.append((ar[i], ar[j], r, w, l))
                if w > 154.7:
                    break
    return aus, gegen


def ringe(W, Z):
    """Kreisel in der Fläche Z -> [(Weg, geschlossene Linie mit 10 m Überlappung)]"""
    aus = []
    for r in W:
        if geschlossen(r) and r["hw"] not in ("service", "track") and not r["bridge"] and r["line"].intersects(Z) and r["line"].length < 200:
            p = np.asarray(r["xy"], float)[:, :2]
            d = B.dicht(np.vstack([p, p[1:]]))
            aus.append((r, d[:int(r["line"].length * 4) + 40]))
    return aus


def umlauf(spuren, r):
    """Verkehrsspuren im Kreisel r hintereinander gehängt, soweit sie ihm folgen"""
    p = np.asarray(r["xy"], float)[:-1, :2]
    m = p.mean(0)
    S = {}
    for nm, q, _, _ in spuren:
        d = np.hypot(*(q - m).T)
        if d.max() < r["line"].length / 6.283 + 6:
            S[nm] = q
    if not S:
        return []
    kette = [next(iter(S))]
    while len(kette) < len(S) + 1:
        e = S[kette[-1]][-1]
        o = [(np.hypot(*(S[k][0] - e)), k) for k in S if k != kette[-1]]
        if not o or min(o)[0] > 8:
            break
        k = min(o)[1]
        if k in kette:
            break
        kette.append(k)
    v = np.vstack([S[k] for k in kette])
    return [(kette, B.dicht(np.vstack([v, v[:12]])))]
