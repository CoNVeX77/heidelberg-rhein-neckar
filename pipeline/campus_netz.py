"""Straßennetz Klinik Speyererhof, Max-Planck-Institut für Kernphysik und EMBL.

Gebaut waren nur die Durchgangsstraßen, es fehlten
Speyererhofweg, Johannes-Hoops-Weg, Meyerhofstraße und die Wege auf den Geländen. Gleicher Aufbau wie emmertsgrund_netz.py:
Die Wege stehen in pipeline/campus/wege.pkl und zählen nur in Prozessen, die einbau() aufrufen (campus_bau.py).

    python campus_netz.py OSM.pkl       wege.pkl und flaechen.wkb aus einem OSM-Auszug erzeugen

Daten: (c) OpenStreetMap-Mitwirkende, ODbL; LGL, www.lgl-bw.de, dl-de/by-2-0
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import shapely

ORDNER = Path(__file__).resolve().parent / "campus"
WEGE, FLAECHEN = ORDNER / "wege.pkl", ORDNER / "flaechen.wkb"
BLOECKE = [(477, 5470), (479, 5470)]
KACHELN = [(478, 5470), (479, 5470), (478, 5471)]
BOX = (478080.0, 5470110.0, 479130.0, 5471830.0)            # Rahmen für Gelände, Bäume und Ausstattung
GEBIET = shapely.union_all([shapely.box(478560, 5470120, 479120, 5470870), shapely.box(478590, 5470840, 478965, 5471800)])
ARTEN = {"residential", "living_street", "unclassified", "service", "tertiary", "road"}
DAZU = {24841417, 485656491, 147609387, 462171098, 931484193, 1511381746, 173166975, 173166976, 173166977}     # Promenadenweg, Parkplätze und Hof am Bierhelderhofweg
OHNE = {252979651,                                          # Einfahrt der Tiefgarage unter der Klinik
        51527932, 1463504608, 1463504609, 1463504610,       # Parkgassen auf Parkdecks (Modell in campus_bauten.py)
        52036898, 52036899, 52036900, 38211517}             # führen in Parkhaus und Anlieferung hinein
BODEN = {174703496}                                         # Laumanns Brücke: Geländemodell enthält den Damm samt Fahrbahn
# ohne Gehweg, Breite in m aus dem Luftbild
BREITE = {32022784: 4.2, 34748469: 4.2, 298205902: 5.2, 174703496: 5.4, 174703493: 5.6, 24841417: 3.6, 485656491: 3.2, 147609387: 3.2, 40023108: 3.6, 917589216: 6.5,
          38048368: 5.5, 40023499: 4.5, 1300764073: 4.5, 43122575: 4.5, 157482861: 5.0, 1026248517: 3.6, 42275775: 4.0}
LUECKE = (52036379, 145384891, 145384915, 709876005, 787538454, 914122614, 1026448116)     # Häuser, die im LoD2 fehlen


def auswahl(osm):
    """OSM-Auszug (Wege, Knoten, Relationen) -> (Wegliste wie orte_roads, Platzflächen)"""
    import bonfeld_roads
    import kirchheim_roads
    import roads
    import stuetzmauern
    W = pickle.load(open(osm, "rb"))[0]
    netz = {r["id"] for r in roads.load_roads()}
    wege, flaechen = [], []
    haus = shapely.union_all([shapely.Polygon(p).buffer(0) for i, t, p, _ in W if i in LUECKE])
    for i, t, p, n in W:
        hw = t.get("highway")
        if hw in ("footway", "pedestrian") and t.get("area") == "yes" and len(p) > 3:
            q = shapely.Polygon(p).buffer(0)
            if q.within(GEBIET) and not t.get("layer", "0").startswith("1"):
                flaechen.append(q)
            continue
        if hw not in ARTEN or i in netz or i in OHNE or len(p) < 2 or t.get("area") == "yes" or t.get("access") == "no":
            continue
        l = shapely.LineString(p)
        if i not in DAZU and l.intersection(GEBIET).length < .5 * l.length:
            continue
        lay = t.get("layer", "0")
        lay = int(lay) if lay.lstrip("-").isdigit() else 0
        if t.get("covered") == "yes" or t.get("tunnel", "no") != "no" or lay < 0:
            continue
        gasse = t.get("service") in ("parking_aisle", "driveway")
        w = BREITE.get(i) or t.get("width") or (3.5 if t.get("service") == "driveway" else 5.0 if gasse else None)
        wege.append(dict(id=i, hw="service" if i in BREITE else hw, xy=np.array(p), nodes=list(n), name=t.get("name", ""), ref=t.get("ref", ""), lanes=t.get("lanes"),
                         width=w, oneway=t.get("oneway", "no"), bridge=t.get("bridge", "no") != "no" and i not in BODEN, tunnel=False,
                         layer=0 if i in BODEN else lay, surface=t.get("surface", ""), junction=t.get("junction", ""), fussgaenger=False, gasse=gasse))
    bb = shapely.union_all([shapely.LineString(r["xy"]) for r in wege]).buffer(50).bounds
    bonfeld_roads.attach_dlm(wege, bb)
    for r in wege:
        if r["gasse"] or r["id"] in BREITE:
            r["brf"] = None
    innen = stuetzmauern._in_building
    stuetzmauern._in_building = lambda x, y: innen(x, y) | shapely.contains_xy(haus, x, y)
    try:
        rest, st = kirchheim_roads._fit(wege)
    finally:
        stuetzmauern._in_building = innen
    print("an die Bebauung angepasst:", st, "| entfallen:", sorted({r["id"] for r in wege} - {r["id"] for r in rest}))
    return rest, shapely.union_all(flaechen).difference(haus.buffer(.3))


def wege():
    return pickle.load(open(WEGE, "rb"))


def einbau(cache, dz, verdeckt=None, mit=True):
    """Wie emmertsgrund_netz.einbau(), aber mit den Wegen und Flächen des Campus"""
    import emmertsgrund_netz as E
    alt = E.wege, E.FLAECHEN
    E.wege, E.FLAECHEN = wege, FLAECHEN
    try:
        E.einbau(cache, dz, verdeckt, mit)
    finally:
        E.FLAECHEN = alt[1]                                 # E.wege wird erst beim Laden gerufen und bleibt für diesen Prozess umgelenkt


if __name__ == "__main__":
    ORDNER.mkdir(exist_ok=True)
    w, f = auswahl(sys.argv[1])
    pickle.dump(w, open(WEGE, "wb"))
    FLAECHEN.write_bytes(shapely.to_wkb(shapely.set_precision(f, 0.01)))
    print(len(w), "Wege", round(sum(shapely.LineString(r["xy"]).length for r in w) / 1000, 2), "km, Flächen", round(f.area), "m²")
