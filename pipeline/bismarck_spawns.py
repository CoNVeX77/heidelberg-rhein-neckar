"""Startplätze oben auf dem Bismarckplatz.
Ersetzt die 99 Stellplätze der
Tiefgarage (parkhaus.stellplaetze) als Plätze 2–100.

Fläche: OSM-Platz „Bismarckplatz“ (way 565322208) ohne Fahrbahnen (Hauptstraßen + 3 m, Busspuren + 1,2 m) und Gebäude
-> data/osm/bismarck_frei.wkb (drei Inseln, ~7.900 m²). Raster 6,4 x 3,2 m, Blick nach Nordnordwest.

    python bismarck_spawns.py     Hindernisse prüfen (gebaute Blöcke/Objektdateien lesen – nur bei geschlossenem Spiel),
                                  N Plätze möglichst weit verteilt wählen -> data/osm/bismarck_spawns.pkl
plaetze(n)       -> [(xy, z, heading)] wie parkhaus.stellplaetze(); Höhe von der gebauten Fläche (+0,3 m)
frei_flaeche()   -> Fläche um die gewählten Plätze, die build_trees baumfrei hält
"""
import pickle

import numpy as np
import shapely

from config import BUILD, OSM_DIR

FREI = OSM_DIR / "bismarck_frei.wkb"
WAHL = OSM_DIR / "bismarck_spawns.pkl"
KURS = 345.0                  # Blickrichtung der Wagen (Grad, 0 = Nord)
ROW, COL = 6.4, 3.2           # Rasterabstand längs / quer
HALB = (2.5, 1.15)            # halbe Wagenlänge/-breite mit Reserve
N = 99
# Objektdateien, in denen feste Hindernisse stehen können (trees.kn5 nicht: dort hält frei_flaeche() die Plätze baumfrei)
OBJEKTE = ("lamps.kn5", "signs.kn5", "benches.kn5", "parks.kn5", "roadside_trees.kn5", "guardrails.kn5", "ampeln.kn5", "blitzer.kn5")


def _achsen():
    a = np.radians(KURS)
    ax = np.array([np.sin(a), np.cos(a)])
    return ax, np.array([ax[1], -ax[0]])


def _rechteck(p, plus=0.0):
    ax, side = _achsen()
    return shapely.Polygon([p + ax * a * (HALB[0] + plus) + side * b * (HALB[1] + plus) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def kandidaten():
    frei = shapely.from_wkb(FREI.read_bytes())
    ax, side = _achsen()
    c = np.array(frei.centroid.coords[0])
    out = []
    for i in range(-45, 46):
        for j in range(-45, 46):
            p = c + ax * i * ROW + side * j * COL
            if frei.contains(_rechteck(p)):
                out.append(p)
    return out


def _hindernisse(box):
    """Punkte fester Objekte (UTM, Höhe) im Kasten: Wände/Mauern des Blocks und alle Netze der Objektdateien."""
    import kn5_merge
    pts = []
    for f in [BUILD / "kn5" / "block_477_5472.kn5"] + [BUILD / n for n in OBJEKTE]:
        if not f.exists():
            continue
        nur_wand = f.name.startswith("block_")
        for m in kn5_merge.parse(f.read_bytes())[2]:
            n = m["name"]
            if nur_wand and not n.upper().startswith("1WALL"):
                continue
            v = m["v"][:, :3].astype(float)
            P = np.stack([v[:, 0] + 476000, 5469000 - v[:, 2], v[:, 1] + 100], 1)
            if nur_wand:                                   # Wände: auch Dreiecksmitten (lange Kanten)
                T = P[m["i"].astype(int).reshape(-1, 3)]
                P = np.concatenate([P, T.mean(1), (T[:, 0] + T[:, 1]) / 2, (T[:, 1] + T[:, 2]) / 2, (T[:, 0] + T[:, 2]) / 2])
            sel = (P[:, 0] > box[0]) & (P[:, 0] < box[2]) & (P[:, 1] > box[1]) & (P[:, 1] < box[3])
            if sel.any():
                pts.append(P[sel])
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def waehlen(n=N):
    import teleports
    cand = kandidaten()
    frei = shapely.from_wkb(FREI.read_bytes())
    x0, y0, x1, y1 = frei.bounds
    H = _hindernisse((x0 - 5, y0 - 5, x1 + 5, y1 + 5))
    tree = shapely.STRtree(shapely.points(H[:, :2])) if len(H) else None
    gut = []
    for p in cand:
        g = teleports._height(p)
        h = teleports.surface_any(p, g)
        if h is None:
            continue
        ecken = [teleports.surface_any(np.asarray(q), h) for q in np.asarray(_rechteck(p).exterior.coords)[:4]]
        if any(e is None or abs(e - h) > 0.35 for e in ecken):         # Stufe/Loch unter dem Wagen
            continue
        if tree is not None:
            idx = tree.query(_rechteck(p, 0.6), predicate="intersects")
            if len(idx) and (H[idx, 2] > h + 0.25).any():              # etwas Festes ragt über den Boden
                continue
        gut.append((p, h))
    print(f"Bismarckplatz: {len(cand)} Rasterplätze, {len(gut)} frei von Hindernissen/Stufen")
    if len(gut) < n:
        raise SystemExit(f"nur {len(gut)} Plätze, gebraucht {n}")
    P = np.array([p for p, _ in gut])
    wahl = [int(np.argmin(np.hypot(*(P - P.mean(0)).T)))]                # möglichst weit verteilt (größter Mindestabstand)
    d = np.hypot(*(P - P[wahl[0]]).T)
    while len(wahl) < n:
        k = int(np.argmax(d))
        wahl.append(k)
        d = np.minimum(d, np.hypot(*(P - P[k]).T))
    wahl.sort(key=lambda k: (-P[k][1], P[k][0]))
    out = [(P[k], float(gut[k][1]) + 0.3, KURS) for k in wahl]
    pickle.dump(out, open(WAHL, "wb"))
    ab = min(np.hypot(*(P[a] - P[b])) for a in wahl for b in wahl if a < b)
    print(f"{n} Plätze gewählt, kleinster Abstand {ab:.1f} m, Höhe {min(z for _, z, _ in out) - 0.3:.2f}…{max(z for _, z, _ in out) - 0.3:.2f} m -> {WAHL}")
    return out


def plaetze(n=N):
    """[(xy, z, heading)] – gewählte Plätze (waehlen() muss gelaufen sein)."""
    return pickle.load(open(WAHL, "rb"))[:n] if WAHL.exists() else []


def frei_flaeche():
    """Fläche, die build_trees baumfrei hält (gewählte Plätze + 2,5 m)."""
    pl = plaetze()
    return shapely.union_all([_rechteck(np.asarray(p), 2.5) for p, _, _ in pl]) if pl else None


if __name__ == "__main__":
    waehlen()
