"""Zwischenwege im Neuenheimer Feld.
Bestand vorher: im Campus (OSM 26946230) waren nur
die Straßen gebaut (residential 3,6 km, service 7,2 km); Fuß-/Radwege (footway 10,4 km, path 10,3 km), Fußgängerflächen
und private/Rettungs-Zufahrten lagen nur als Luftbild auf dem Gelände (Gras-Physik).

  Wege     footway, path, cycleway, pedestrian sowie service ohne Straßenbau (privat, Zufahrt, Rettungsweg, Parkgasse)
           -> data/osm/inf_wege.pkl, gebaut über build._tracks() wie Feld-/Parkwege: fester Belag = Asphaltstreifen mit
           Fahrbahn-Physik (1ROAD_trk), wassergebunden/Erde = Schotter (1DIRT). Auf dem Gelände, ohne eigenes Profil.
           Nicht: Treppen, Flure, Tunnel/Unterführungen, Brücken/Ebenen, Baustellen; Wege im Zoo und im Sportzentrum Nord
           (eigene Module); Wege, die schon in tracks.pkl/park_paths.pkl stehen; Stücke unter Gebäuden.
  Flächen  highway=pedestrian/footway mit area=yes -> data/osm/inf_paved.wkb (build._paved_extra_for, Asphalt).

    python inf_wege.py scan     build/inf/osm.pkl (build/inf/scan.py) -> inf_wege.pkl + inf_paved.wkb, Übersicht
Daten: © OpenStreetMap-Mitwirkende (ODbL).
"""
import pickle
import sys

import numpy as np
import shapely

from config import BUILD, OSM_DIR

QUELLE = BUILD / "inf" / "osm.pkl"
FILE, PAVED = OSM_DIR / "inf_wege.pkl", OSM_DIR / "inf_paved.wkb"
CAMPUS, SPORTZENTRUM = 26946230, 342043650
MIN_ANTEIL = 0.5
WEICH = ("fine_gravel", "gravel", "compacted", "dirt", "ground", "earth", "grass", "unpaved", "woodchips", "sand", "mud",
         "grass_paver", "stepping_stones")
KEIN_BELAG = ("metal", "wood")                                   # Stege
BREITE = {"footway": 2.4, "path": 2.4, "cycleway": 2.6, "pedestrian": 4.0, "service": 3.5}
BREITE_SERVICE = {"parking_aisle": 5.0, "driveway": 3.0, "emergency_access": 3.5}
BLOECKE = [(475, 5472), (475, 5474)]


def _breite(t):
    try:
        b = float(str(t.get("width", "")).replace(",", ".").replace("m", ""))
    except ValueError:
        b = 0.0
    hw = t["highway"]
    return float(np.clip(b, 1.8, 6.0)) if b else BREITE_SERVICE.get(t.get("service"), BREITE[hw])


def scan():
    from roads import load_roads
    W = [w for w in pickle.load(open(QUELLE, "rb")) if not w.get("node")]
    pg = lambda w: shapely.Polygon(w["xy"]).buffer(0)
    campus = pg(next(w for w in W if w["id"] == CAMPUS)).buffer(15)
    aus = [pg(w) for w in W if w["id"] == SPORTZENTRUM or w["tags"].get("tourism") == "zoo"]
    gebiet = campus.difference(shapely.union_all(aus).buffer(2))
    haeuser = shapely.union_all([pg(w) for w in W if "building" in w["tags"] and w.get("closed") and len(w["xy"]) >= 4
                                 and w["tags"].get("building") not in ("roof", "carport")]).buffer(0.3)
    gebaut = {r["id"] for r in load_roads()}
    schon = set()
    for f in ("tracks.pkl", "park_paths.pkl"):
        if (OSM_DIR / f).exists():
            schon |= {t["id"] for t in pickle.load(open(OSM_DIR / f, "rb"))}
    out, flaechen, n = [], [], {}
    for w in W:
        t = w["tags"]
        hw = t.get("highway")
        if hw not in BREITE or w["id"] in gebaut or w["id"] in schon or len(w["xy"]) < 2:
            continue
        if any(t.get(k, "no") != "no" for k in ("tunnel", "bridge", "indoor", "covered")) or t.get("layer", "0") != "0" \
                or "level" in t or t.get("surface") in KEIN_BELAG or t.get("access") == "no" and hw != "service":
            continue
        if w.get("closed") and t.get("area") == "yes":
            if hw in ("pedestrian", "footway"):
                g = pg(w).intersection(gebiet).difference(haeuser)
                if g.area > 4.0:
                    flaechen.append(g)
            continue
        ln = shapely.LineString(w["xy"])
        if ln.length < 2 or ln.intersection(gebiet).length / ln.length < MIN_ANTEIL:
            continue
        fest = t.get("surface") not in WEICH
        teile = ln.difference(haeuser)
        for i, g in enumerate(getattr(teile, "geoms", [teile])):
            if g.geom_type != "LineString" or g.length < 2.0:
                continue
            out.append(dict(id=w["id"] if i == 0 else -(w["id"] * 10 + i), hw="track", hw_osm=hw, xy=np.asarray(g.coords, float),
                            nodes=[], name=t.get("name", ""), tracktype="grade1" if fest else "grade3",
                            surface=t.get("surface", "asphalt" if fest else "gravel") if fest else "gravel",
                            bridge=False, tunnel=False, w=_breite(t), inf=True))
            k = (hw + ("/" + t["service"] if "service" in t else ""), "fest" if fest else "Schotter")
            n[k] = n.get(k, 0.0) + g.length
    pickle.dump(out, open(FILE, "wb"))
    fl = shapely.union_all(flaechen) if flaechen else shapely.Polygon()
    PAVED.write_bytes(shapely.to_wkb(fl))
    for k, L in sorted(n.items(), key=lambda x: -x[1]):
        print(f"  {k[0]:26s} {k[1]:8s} {L / 1000:6.2f} km")
    print(f"{len(out)} Wegstücke, {sum(n.values()) / 1000:.1f} km -> {FILE}")
    print(f"{len(flaechen)} Fußgängerflächen, {fl.area:.0f} m² -> {PAVED}")
    b = np.vstack([w["xy"] for w in out])
    print("Ausdehnung:", np.round(b.min(0)).tolist(), np.round(b.max(0)).tolist(), "-> Blöcke", BLOECKE)


def wege():
    return pickle.load(open(FILE, "rb")) if FILE.exists() else []


if __name__ == "__main__":
    scan() if sys.argv[1:] == ["scan"] else print(__doc__)
