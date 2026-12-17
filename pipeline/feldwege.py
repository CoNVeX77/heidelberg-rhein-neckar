"""Feldwege im Handschuhsheimer und Dossenheimer Feld als echte Straßen.

Bisher: Wirtschaftswege (highway=track) lagen nur als 3 m breiter Streifen im Geländenetz (build._track_polys) – Höhe
roh aus dem Geländemodell, keine Einmündungen, nicht auf der Karte; asphaltierte Zufahrten (service/unclassified) und
Graswege (grade4/5) fehlten ganz.
Jetzt:
  - befestigte Wege (track grade1 / fester Belag, service, unclassified) -> Straße hw="service" (eine Spur, keine
    Markierung, kein Gehweg, kein KI-Verkehr), Knoten gemeinsam mit dem übrigen Netz  -> extra_roads()
  - sie entfallen dafür als Geländestreifen                                             -> strassen_ids()
  - unbefestigte Wege, die fehlten (grade4/5 …), kommen als schmaler Erdweg dazu       -> erdwege()
  - Karte: make_track.write_map zeichnet beide Arten ein                                -> karte()

    python feldwege.py scan     build/feldwege/osm.pkl (build/feldwege/scan.py) -> data/osm/feldwege.pkl, Übersicht
Daten © OpenStreetMap-Mitwirkende (ODbL).
"""
import pickle
import sys

import numpy as np
import shapely

from config import BUILD, OSM_DIR

FILE = OSM_DIR / "feldwege.pkl"
QUELLE = BUILD / "feldwege" / "osm.pkl"
# Feld zwischen A 5 / Neckar (West) und B 3 / Ortsrand (Ost), vom Neuenheimer Feld (Süd) bis zur Gemarkungsgrenze Schriesheim
GEBIET = [(474790, 5474450), (474680, 5475300), (474470, 5476000), (474330, 5476450), (474270, 5476800),
          (474380, 5477500), (474440, 5478000), (474370, 5479000), (474200, 5479750), (475600, 5479750),
          (475800, 5478150), (476300, 5477200), (476560, 5476700), (476700, 5475000), (476650, 5474450)]
BEBAUT = ("residential", "commercial", "industrial", "retail", "education")
MIN_ANTEIL = 0.6
HART = ("asphalt", "concrete", "paved", "concrete:plates", "concrete:lanes", "paving_stones", "sett")
KEIN_SERVICE = ("parking_aisle", "driveway", "drive-through", "emergency_access")
W_WEG, W_STRASSE, W_ERD = 3.2, 4.5, 2.2
KLEINBRUECKE = 12.0
# Allmendpfad: das letzte Stück schnitt die Ecke des neuen Parkplatzes (feldparkplatz.py, liegt dort 1,1 m unter dem
# Gelände, Hecke/Bordstein) -> vor dem Parkplatz vorbei zum Wiesenweg; Punkte in Parkplatz-Koordinaten (u längs, v quer)
# erster Punkt neu – der Umweg bleibt oberhalb der Rampe (feldparkplatz.rampe()), statt sie zu queren
UMWEG = {156202534: (269500380, [(6.5, 58.0), (3.5, 50.0), (3.0, 30.0)])}
BLOECKE = [(473, 5474), (475, 5474), (473, 5476), (475, 5476), (473, 5478), (475, 5478)]
_D = None


def _daten():
    global _D
    if _D is None:
        _D = pickle.load(open(FILE, "rb")) if FILE.exists() else dict(strassen=[], erdwege=[])
    return _D


def extra_roads(roads):
    have = {r["id"] for r in roads}
    return [dict(w, xy=np.array(w["xy"], float), nodes=list(w["nodes"])) for w in _daten()["strassen"] if w["id"] not in have]


def strassen_ids():
    return {w["id"] for w in _daten()["strassen"]}


def erdwege():
    """Zusätzliche Wegstreifen für build._tracks() (Format wie tracks.pkl, eigene Breite w)."""
    return [dict(w, xy=np.array(w["xy"], float)) for w in _daten()["erdwege"]]


def karte():
    """-> (befestigte Linien, unbefestigte Linien) als Listen von xy-Feldern für die Übersichtskarte."""
    fest = [np.asarray(w["xy"], float) for w in _daten()["strassen"]]
    lose = [np.asarray(w["xy"], float) for w in _daten()["erdwege"]]
    ids = strassen_ids() | {w["id"] for w in _daten()["erdwege"]}
    g = shapely.Polygon(GEBIET)
    tp = OSM_DIR / "tracks.pkl"
    if tp.exists():                                    # Schotterwege, die schon als Geländestreifen gebaut sind
        for w in pickle.load(open(tp, "rb")):
            if w["id"] in ids or len(w["xy"]) < 2:
                continue
            ln = shapely.LineString(w["xy"])
            if ln.length > 0 and ln.intersection(g).length / ln.length >= MIN_ANTEIL:
                lose.append(np.asarray(w["xy"], float))
    return fest, lose


def scan():
    from roads import load_roads
    W = pickle.load(open(QUELLE, "rb"))
    bebaut = shapely.union_all([shapely.Polygon(w["xy"]).buffer(0) for w in W
                                if w["tags"].get("landuse") in BEBAUT and len(w["xy"]) > 3
                                and np.allclose(w["xy"][0], w["xy"][-1])])
    feld = shapely.Polygon(GEBIET).difference(bebaut)
    _D0 = _daten()
    eigene = {w["id"] for w in _D0["strassen"]}
    netz = {r["id"] for r in load_roads()} - eigene
    spur = {w["id"]: w for w in pickle.load(open(OSM_DIR / "tracks.pkl", "rb"))}
    S, Erd = [], []
    for w in W:
        t = w["tags"]; hw = t.get("highway")
        if hw not in ("track", "service", "unclassified") or t.get("area") == "yes" or w["id"] in netz or len(w["xy"]) < 2:
            continue
        ln = shapely.LineString(w["xy"])
        if ln.length < 1 or ln.intersection(feld).length / ln.length < MIN_ANTEIL:
            continue
        if hw == "service" and t.get("service") in KEIN_SERVICE:
            continue
        hart = t.get("surface") in HART or (t.get("tracktype") == "grade1" and t.get("surface", "") == "") \
            or (hw != "track" and t.get("surface", "") == "" and t.get("tracktype", "") in ("", "grade1"))
        bruecke, tunnel = t.get("bridge", "no") != "no", t.get("tunnel", "no") != "no"
        if tunnel:                                     # Unterführung: bleibt wie bisher ungebaut
            continue
        if bruecke and ln.length < KLEINBRUECKE:       # Stege über Gräben: normale Fahrbahn
            bruecke = False
        if hart and w["id"] in UMWEG:
            import feldparkplatz
            nd, uvs = UMWEG[w["id"]]
            k = list(w["nodes"]).index(nd)
            w = dict(w, xy=np.vstack([np.asarray(w["xy"], float)[:k + 1], [feldparkplatz.uv(u, v) for u, v in uvs],
                                      np.asarray(w["xy"], float)[-1:]]),
                     nodes=list(w["nodes"][:k + 1]) + [-(w["id"] * 10 + i) for i in range(len(uvs))] + [w["nodes"][-1]])
        if hart:
            try:
                br = float(str(t.get("width", "")).replace(",", ".").replace("m", ""))
            except ValueError:
                br = 0.0
            br = float(np.clip(br, 2.8, 4.5)) if br else (W_STRASSE if hw == "unclassified" else W_WEG)
            lay = t.get("layer", "0")
            S.append(dict(id=w["id"], hw="service", hw_osm=hw, xy=np.asarray(w["xy"], float), nodes=list(w["nodes"]),
                          name=t.get("name", ""), ref="", lanes="1", width=br, oneway="no", bridge=bruecke, tunnel=tunnel,
                          layer=int(lay) if lay.lstrip("-").isdigit() else 0, surface=t.get("surface", "asphalt") or "asphalt",
                          junction="", brf=None, fsz=None))
        elif hw == "track" and w["id"] not in spur and not bruecke and not tunnel:
            Erd.append(dict(id=w["id"], hw="track", xy=np.asarray(w["xy"], float), nodes=list(w["nodes"]),
                            name=t.get("name", ""), tracktype="grade3", surface=t.get("surface", ""), bridge=False,
                            tunnel=False, w=W_ERD))
    pickle.dump(dict(strassen=S, erdwege=Erd), open(FILE, "wb"))
    km = lambda L: sum(np.linalg.norm(np.diff(w["xy"], axis=0), axis=1).sum() for w in L) / 1000
    print(f"Straßen: {len(S)} Wege, {km(S):.1f} km (davon bisher Geländestreifen {km([w for w in S if w['id'] in spur]):.1f} km, "
          f"Brücken {sum(w['bridge'] for w in S)}, Tunnel {sum(w['tunnel'] for w in S)})")
    print(f"Erdwege neu: {len(Erd)} Wege, {km(Erd):.1f} km")
    for w in S:
        if w["bridge"] or w["tunnel"]:
            print("  ", "Brücke" if w["bridge"] else "Tunnel", w["id"], w["name"], f"{km([w]) * 1000:.0f} m", np.round(w["xy"][0]))
    print("->", FILE)


if __name__ == "__main__":
    scan() if sys.argv[1:] == ["scan"] else print(__doc__)
