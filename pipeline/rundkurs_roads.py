"""Haager Straße (Haag <-> Schönbrunn) als befahrbare Straße - Lückenschluss für die große Runde.

große Runde um die Karte "mit Nordost-Stück". L 595 (Haag) und K 4105 (Schönbrunn) verlassen beide
am Ostrand die Karte; dazwischen liegt in Wirklichkeit der asphaltierte Wirtschaftsweg "Haager Straße" (OSM-Wege
109392063, 966525304, 966525303, 31523392 in tracks.pkl) und im Ort Schönbrunn dessen Fortsetzung als Wohnstraße
(nicht im Datenbestand, hier aus dem Luftbild abgegriffen). Verlauf: build/rundkurs/trasse.py -> trasse.json.

extra_roads(roads) wird von roads.load_roads aufgerufen (wie hockenheim_access.extra_roads) und liefert EINEN Weg,
der an beiden Enden die vorhandenen Knoten der L 595 bzw. K 4105 benutzt.
"""
import json

import numpy as np

from config import BUILD

WAY_ID = 990000000001
WIDTH = 5.0
# Fortsetzung im Ort Schönbrunn bis zur K 4105 (UTM32, aus dem Luftbild)
DORF = [(494788.1, 5473006.2), (494783.5, 5473017.2), (494779.2, 5473028.3), (494775.7, 5473039.7),
        (494771.6, 5473051.0), (494766.7, 5473062.0), (494762.1, 5473073.1), (494757.6, 5473084.3),
        (494752.6, 5473095.2), (494747.6, 5473106.1), (494743.7, 5473117.5), (494742.1, 5473130.4),
        (494742.6, 5473142.7), (494740.7, 5473154.2), (494736.5, 5473165.2)]
# (mit build/rundkurs/dorf_fein.py in die Gasse zwischen den LoD2-Gebäuden gelegt: Abstand zur Bebauung >= 2,8 m)
FILE = BUILD / "rundkurs" / "trasse.json"


def _smooth(xy, rounds=3):
    """Ecken abrunden (Chaikin), Endpunkte bleiben."""
    p = np.asarray(xy, float)
    for _ in range(rounds):
        q = [p[0]]
        for a, b in zip(p[:-1], p[1:]):
            q += [a * 0.75 + b * 0.25, a * 0.25 + b * 0.75]
        q.append(p[-1])
        p = np.array(q)
    # sehr dichte Punkte ausdünnen
    keep = [0]
    for i in range(1, len(p) - 1):
        if np.linalg.norm(p[i] - p[keep[-1]]) >= 2.0:
            keep.append(i)
    keep.append(len(p) - 1)
    return p[keep]


def extra_roads(existing):
    if not FILE.exists() or any(r["id"] == WAY_ID for r in existing):
        return []
    T = json.loads(FILE.read_text(encoding="utf-8"))
    xy = np.array(T["xy"], float)

    def end_node(pt, hw_ok):
        """Vorhandener Wegend-Knoten in der Nähe von pt -> (Knoten-ID, Lage)."""
        best = None
        for r in existing:
            if r["hw"] not in hw_ok or len(r["nodes"]) < 2:
                continue
            for k in (0, -1):
                q = np.asarray(r["xy"][k], float)[:2]
                d = float(np.linalg.norm(q - pt))
                if d < 25 and (best is None or d < best[0]):
                    best = (d, r["nodes"][k], q)
        return best

    south = end_node(xy[0], ("secondary",))
    north = end_node(np.array([494735.0, 5473181.0]), ("tertiary",))
    if south is None or north is None:
        print("rundkurs_roads: Anschlussknoten nicht gefunden - Haager Straße wird nicht gebaut")
        return []
    line = np.vstack([south[2], xy[1:], np.array(DORF), north[2]])
    line = _smooth(line)
    nodes = [south[1]] + [-(WAY_ID + i) for i in range(1, len(line) - 1)] + [north[1]]
    return [dict(id=WAY_ID, xy=line, nodes=nodes, hw="unclassified", name="Haager Straße", ref="", lanes=None,
                 width=WIDTH, oneway="no", bridge=False, tunnel=False, layer=0, surface="asphalt", junction="")]
