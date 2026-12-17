"""Genaue Linie der großen Runde entlang der Straßengeometrie.

build/rundkurs/runde.json enthält unter "linie" nur die Knotenpunkte (gerade Sehnen bis 2 km zwischen Kreuzungen) und
unter "kanten" die befahrenen Wegstücke [Weg-ID, Station von, Station bis, …]. Für Karten (ComfyMap, Dashboard) wird
hier daraus die Linie auf der Straße gebildet.

    from runde_linie import linie          # -> (N, 2) UTM oder None
    python runde_linie.py                  # Länge und größte Abweichung zur Sehnenlinie
"""
import json

import numpy as np
import shapely
from shapely.ops import substring

from config import BUILD

FILE = BUILD / "rundkurs" / "runde.json"


def linie(roads=None, step=15.0, datei=None):
    """datei: andere Kantendatei im runde.json-Format; Vorgabe = build/rundkurs/runde.json."""
    f = FILE if datei is None else datei
    if not f.exists():
        return None
    rk = json.loads(f.read_text(encoding="utf-8"))
    if roads is None:
        from roads import load_roads
        roads = load_roads()
    by = {r["id"]: r for r in roads}
    nodes = np.array(rk["linie"], float)
    out = []
    for i, k in enumerate(rk["kanten"]):
        r = by.get(k[0])
        a, b = nodes[i], nodes[i + 1]
        if r is None:
            out.append(np.array([a, b]))
            continue
        s0, s1 = float(k[1]), float(k[2])
        g = substring(r["line"], min(s0, s1), max(s0, s1))
        c = np.asarray(g.coords, float)[:, :2] if g.geom_type == "LineString" and len(g.coords) >= 2 else np.array([a, b])
        if np.linalg.norm(c[0] - a) + np.linalg.norm(c[-1] - b) > np.linalg.norm(c[-1] - a) + np.linalg.norm(c[0] - b):
            c = c[::-1]                                     # Richtung an die Knotenfolge anpassen
        if max(np.linalg.norm(c[0] - a), np.linalg.norm(c[-1] - b)) > 60.0:
            c = np.array([a, b])                            # Wegstück passt nicht zu den Knoten -> Sehne
        out.append(c)
    xy = np.vstack(out)
    keep = np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 0.5]
    return np.asarray(shapely.simplify(shapely.LineString(xy[keep]), 1.5).coords, float)


if __name__ == "__main__":
    xy = linie()
    rk = json.loads(FILE.read_text(encoding="utf-8"))
    ch = shapely.LineString(rk["linie"])
    d = shapely.distance(shapely.points(xy), ch)
    L = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
    print(f"{len(xy)} Punkte, {L / 1000:.1f} km (runde.json: {rk['km']:.1f} km); größte Abweichung der Straße von der Sehnenlinie {d.max():.0f} m")
