"""Kohle-Bandbrücke des Großkraftwerks Mannheim über der Straße „Rheinfähre“ anheben.

LoD2 kennt nur Grundfläche und Dach. Die schräge, aufgeständerte Bandbrücke (Kachel 464_5476, Gebäude Nr. 493) stand deshalb
als 42 m hoher Klotz vom Boden bis zum Dach quer über der Straße. Hier werden nur die Ecken ihrer 21 Dreiecke umgeschrieben:
- Dachkante nach der Ausgleichsgeraden aus dem Oberflächenmodell, First 0,35 m höher, Unterkante 5 m tiefer (Bauhöhe geschätzt)
- der Ostgiebel wird zur Westwand des 7,9 m hohen Nachbarteils, die sonst offen stünde
- vier von fünf millimeterbreiten Splittern am Ostende werden zu Boden und neuem Ostgiebel
Dateigröße, Indexlisten und Netzzahl bleiben gleich. Kollision gibt es an dem Gebäude nicht.

Die Dreiecke werden an Grundriss und Höhen erkannt, nicht an Nummern. Ein schon angehobener Block bleibt unberührt, alles andere
bricht ab. Die Stufe gehört hinter hd_b36.py: Die Pakete P36 bis P38 prüfen ihren Eingangsblock per Prüfsumme.

  python hd_bandbruecke.py KARTENORDNER ZIELORDNER"""
from collections import Counter
from pathlib import Path
import struct
import sys

import numpy as np

import kn5_read

BLOCK = "block_463_5476.kn5"
WEST, OST = np.array([464104.29 - 476000, 5469000 - 5476729.1]), np.array([464386.4 - 476000, 5469000 - 5476522.9])
LAENGS = (OST - WEST) / np.hypot(*(OST - WEST))
QUER = np.array([LAENGS[1], -LAENGS[0]])                    # nach Nordosten
KANTE, NEIGUNG = 56.19, -.1406                              # Dachkante y = KANTE + NEIGUNG * s (Oberflächenmodell)
FIRST, BAUHOEHE = .35, 5.0
# Ecken im Grundriss: Meter längs ab Westende, Meter quer. e und f sind die Enden des Firsts.
ECKEN = dict(a=(.024, -.032), b=(.014, 7.962), c=(349.492, -.009), d=(349.481, 7.986), e=(4.016, 3.965), f=(345.490, 3.989))
LAGE, HOEHE = .03, .012                                     # Toleranzen
FEST = {"0": -5.864, "1": 3.516, "2": 37.57, "3": 44.38}    # Klotz: Fuß, Traufe des Nachbarteils, Traufe, First
# neu: u Unterkante, o Dachkante, g First, 0 und 1 wie oben. Links das Dreieck im Klotz, rechts sein neuer Platz.
# Gleiche Buchstabenfolge: Ecke für Ecke verschoben. Sonst neu gesetzt, der Umlaufsinn richtet sich nach der Sollrichtung.
WAENDE = {
    "b0 a0 a2": "bu au ao", "b0 a2 b2": "bu ao bo",                                 # Westgiebel
    "c0 c2 a2": "cu co ao", "a0 c0 a2": "au cu ao",                                 # Südwestseite q = 0
    "b0 b2 d2": "bu bo do", "d1 d0 b0": "du du bu", "d2 d1 b0": "do du bu",         # Nordostseite q = 8, das mittlere ohne Fläche
}
PLATZ = {
    "d2 c2 c1": ("c0 c1 d1", "west"), "d2 c1 d1": ("d0 c0 d1", "west"),             # Ostgiebel -> Westwand des Nachbarteils
    "c0 c1 c2": ("au cu du", "unten"), "c0 c0 c2": ("au du bu", "unten"),           # Splitter -> Boden
    "c1 c2 c2": ("cu du do", "ost"), "c0 c1 c1": ("cu do co", "ost"),               # Splitter -> Ostgiebel
}
BLEIBT = ("c0 c0 c1",)
DACH = {"e3 b2 a2": "eg bo ao", "c2 f3 e3": "co fg eg", "a2 c2 e3": "ao co eg", "b2 e3 f3": "bo eg fg", "d2 b2 f3": "do bo fg",
        "f3 c2 d2": "fg co do", "c2 c2 e3": "co co eg"}
RICHTUNG = dict(west=[-LAENGS[0], 0, -LAENGS[1]], ost=[LAENGS[0], 0, LAENGS[1]], unten=[0, -1, 0])


def _s(x, z):
    return (np.asarray(x) - WEST[0]) * LAENGS[0] + (np.asarray(z) - WEST[1]) * LAENGS[1]


def _q(x, z):
    return (np.asarray(x) - WEST[0]) * QUER[0] + (np.asarray(z) - WEST[1]) * QUER[1]


def _y(h, s):
    """Höhe der Klasse h an der Stelle s"""
    return FEST[h] if h in FEST else KANTE + NEIGUNG * s + dict(u=-BAUHOEHE, o=0., g=FIRST)[h]


def _art(t):
    return " ".join(sorted(t.split()))


ALT = Counter({("walls_", _art(t)): 1 for t in (*WAENDE, *PLATZ, *BLEIBT)}) + Counter({("roof_", _art(t)): 1 for t in DACH})
NEU = (Counter(("walls_", _art(t)) for t in (*WAENDE.values(), *(p[0] for p in PLATZ.values()), *BLEIBT))
       + Counter(("roof_", _art(t)) for t in DACH.values()))


def _namen(v):
    """Eckpunkte -> ['a0', ...] oder None, wenn ein Punkt keine Ecke der Bandbrücke ist"""
    s, q, r = _s(v[:, 0], v[:, 2]), _q(v[:, 0], v[:, 2]), []
    for si, qi, y in zip(s, q, v[:, 1]):
        e = [n for n, (es, eq) in ECKEN.items() if abs(si - es) < LAGE and abs(qi - eq) < LAGE]
        h = [h for h in "0123uog" if abs(y - _y(h, si)) < HOEHE]
        if not e or not h:
            return None
        r.append(e[0] + h[0])
    return r


def suchen(meshes):
    """-> [(Netz, Dreieck, Netzart, Eckennamen)] aller Dreiecke, deren drei Ecken auf Ecken der Bandbrücke liegen"""
    r = []
    for m in meshes:
        art = next((a for a in ("walls_", "roof_") if m["name"].startswith(a)), None)
        if art is None or not len(m["i"]):
            continue
        v = m["v"][:, :3].astype(float)
        s, q = _s(v[:, 0], v[:, 2]), _q(v[:, 0], v[:, 2])
        nah = (s > -1) & (s < 351) & (q > -1) & (q < 9)
        for j in np.flatnonzero(nah[m["i"]].all(1)):
            n = _namen(v[m["i"][j]])
            if n:
                r.append((m, int(j), art, n))
    return r


def _zaehlung(funde):
    return Counter((art, _art(" ".join(n))) for _, _, art, n in funde)


def _normale(p):
    p = np.asarray(p, np.float32).astype(float)
    n = np.cross(p[1] - p[0], p[2] - p[0])
    laenge = np.linalg.norm(n)
    return n / laenge if laenge > 1e-9 else None


def _wand(v, namen):
    """Ecke für Ecke verschoben, Normale bleibt (senkrechte Wand)"""
    neu = dict(zip(*(t.split() for t in next((a, b) for a, b in WAENDE.items() if _art(a) == _art(" ".join(namen))))))
    v = v.copy()
    for p, n in zip(v, namen):
        h = neu[n][1]
        p[1], p[7] = _y(h, _s(p[0], p[2])), dict(u=0., o=-BAUHOEHE / 5)[h]          # eine Texturkachel hat 5 m, dunkler Rand bei v = 0
    return v


def _platz(v, namen, fuss):
    """Dreieck an einen anderen Platz, Ecken im Grundriss aus den Wandecken"""
    ziel, richtung = next(z for a, z in PLATZ.items() if _art(a) == _art(" ".join(namen)))
    r, v = np.array(RICHTUNG[richtung], float), v.copy()
    for p, (e, h) in zip(v, ziel.split()):
        x, z = fuss[e]
        s, q = _s(x, z), _q(x, z)
        p[:3] = x, _y(h, s), z
        if richtung == "unten":
            p[6:8] = s / 5, q / 5
        elif richtung == "ost":
            p[6:8] = q / 5, dict(u=0., o=-BAUHOEHE / 5)[h]
        else:                                                                       # wie die übrigen Wände des Nachbarteils
            p[6:8] = q / 5, .3 - (p[1] - FEST["0"]) / 5
    if _normale(v[:, :3]) @ r < 0:
        v = v[::-1].copy()
    v[:, 3:6] = _normale(v[:, :3])
    return v


def _dach(v, namen):
    """Höhen und Normale neu, v an die flachere Dachfläche angepasst"""
    neu = dict(zip(*(t.split() for t in next((a, b) for a, b in DACH.items() if _art(a) == _art(" ".join(namen))))))
    v, traufe = v.copy(), np.array([n[1] == "2" for n in namen])
    breite = abs(ECKEN["e"][1] - ECKEN["a"][1])
    faktor = np.hypot(breite, FIRST) / np.hypot(breite, FEST["3"] - FEST["2"])
    v0 = v[traufe, 7].mean()
    v[~traufe, 7] = v0 + (v[~traufe, 7] - v0) * faktor
    for p, n in zip(v, namen):
        p[1] = _y(neu[n][1], _s(p[0], p[2]))
    n = _normale(v[:, :3])
    if n is None:                                                                   # Splitter ohne Fläche
        n = np.array([0., 1., 0.])
    if n[1] <= 0:
        raise ValueError("Bandbrücke: Dachdreieck zeigt nicht nach oben")
    v[:, 3:6] = n
    return v


def _huelle(raw, m):
    """Mittelpunkt und Radius wie in kn5.py nachführen, wenn sich die Ausdehnung des Netzes geändert hat"""
    nv = len(m["v"])
    p = np.frombuffer(raw, "<f4", count=nv * 11, offset=m["vertex_offset"]).reshape(nv, 11)[:, :3]
    if np.array_equal(p.min(0), m["v"][:, :3].min(0)) and np.array_equal(p.max(0), m["v"][:, :3].max(0)):
        return
    lo, hi = p.min(0), p.max(0)
    struct.pack_into("<4f", raw, m["vertex_offset"] + nv * 44 + 4 + m["i"].size * 2 + 16, *((lo + hi) / 2).tolist(),
                     float(np.linalg.norm(hi - lo) / 2) + .01)


def block(quelle):
    """-> Bytes des geänderten Blocks oder None, wenn die Bandbrücke schon angehoben ist"""
    quelle = Path(quelle)
    funde = suchen(kn5_read.read(quelle)[2])
    ist = _zaehlung(funde)
    if ist == NEU:
        return None
    if ist != ALT:
        n = Counter(art for _, _, art, _ in funde)
        raise ValueError(f"Bandbrücke: {quelle.name} hat {n['walls_']} Wand- und {n['roof_']} Dachdreiecke statt 14 und 7 "
                         f"oder andere als erwartet, fehlend {sorted((ALT - ist))}, zu viel {sorted((ist - ALT))}")
    fuss, netze = {}, {}
    for m, j, art, namen in funde:
        netze[id(m)] = m
        if art == "walls_" and _art(" ".join(namen)) in map(_art, WAENDE):          # Splitter und Giebel liegen 2 mm daneben
            for p, n in zip(m["v"][m["i"][j]], namen):
                fuss.setdefault(n[0], (float(p[0]), float(p[2])))
    nutzung = {k: np.bincount(m["i"].ravel(), minlength=len(m["v"])) for k, m in netze.items()}
    raw = bytearray(quelle.read_bytes())
    for m, j, art, namen in funde:
        if art == "walls_" and _art(" ".join(namen)) in map(_art, BLEIBT):
            continue
        ids = m["i"][j].astype(int)
        if (nutzung[id(m)][ids] != 1).any():
            raise ValueError(f"Bandbrücke: Ecken von {m['name']} Dreieck {j} gehören auch zu anderen Dreiecken")
        v = m["v"][ids].astype(float)
        if art == "roof_":
            v = _dach(v, namen)
        elif _art(" ".join(namen)) in map(_art, WAENDE):
            v = _wand(v, namen)
        else:
            v = _platz(v, namen, fuss)
        for i, p in zip(ids, v.astype("<f4")):
            o = m["vertex_offset"] + int(i) * 44
            raw[o:o + 44] = p.tobytes()
    for m in netze.values():
        _huelle(raw, m)
    return bytes(raw)


def anwenden(dst, ziel):
    """Angehobene Kopie von dst/BLOCK nach ziel schreiben -> Liste der geschriebenen Dateien. dst bleibt unverändert."""
    dst, ziel = Path(dst), Path(ziel)
    if dst.resolve() == ziel.resolve():
        raise ValueError("Quelle und Ziel gleich")
    raw = block(dst / BLOCK)
    if raw is None:
        return []
    if len(raw) != (dst / BLOCK).stat().st_size:
        raise ValueError(f"Bandbrücke: Dateigröße {BLOCK}")
    ziel.mkdir(parents=True, exist_ok=True)
    (ziel / BLOCK).write_bytes(raw)
    if _zaehlung(suchen(kn5_read.read(ziel / BLOCK)[2])) != NEU:
        (ziel / BLOCK).unlink()
        raise ValueError("Bandbrücke: Ergebnis entspricht nicht dem Soll")
    return [BLOCK]


if __name__ == "__main__":
    print(anwenden(*sys.argv[1:3]) or "schon angehoben, nichts geschrieben")
