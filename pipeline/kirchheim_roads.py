"""Nebenstraßen am Kirchheimer Rathaus (Heidelberg-Kirchheim) ins Straßennetz.

Anlass: Am Kirchheimer Rathaus führte der Weg über Rasen, weil dort nur die
Durchgangsstraßen (tertiary) gebaut waren. Nebenstraßen gibt es sonst nur im Kern (osm_extract.CORE) und 350 m beiderseits
der B 3.

    python kirchheim_roads.py          # OSM-Extrakt lesen -> data/osm/kirchheim_roads.pkl (eigene Datei), Übersicht
    python kirchheim_roads.py liste    # nur Übersicht der gespeicherten Wege

Übernommen werden im Rahmen BOX alle Fahrstraßen wie in osm_extract.py (unclassified, residential, living_street,
service ohne Parkgassen/Zufahrten, ohne access=private/no) und die Fußgängerzone (highway=pedestrian als Linie, gebaut
wie eine Spielstraße). Breite/Spurzahl aus dem Basis-DLM wie bei bonfeld_roads.py.
Einbindung: roads.load_roads() ruft extra_roads(roads) auf (eine Zeile, wie rundkurs_roads). Die gemeinsame Datei
roads_dlm.pkl wird NICHT angefasst; osm_extract.py/dlm.py können sie neu erzeugen, ohne dass Kirchheim verloren geht.
Die Straßenbahn-Wendeschleife (eigener Gleiskörper) baut rails.py schon aus rail.pkl.
Daten: (c) OpenStreetMap-Mitwirkende, ODbL; LGL, www.lgl-bw.de, dl-de/by-2-0
"""
import pickle
import sys

import numpy as np
import shapely

from config import OSM_DIR

FILE = OSM_DIR / "kirchheim_roads.pkl"
BOX = (475350.0, 5469150.0, 476350.0, 5469750.0)          # E min, N min, E max, N max
# Hardtstraße, Querstraße 26708821 und die
# drei kurzen Zufahrten auf den Messplatz (flat_areas.messplatz_kirchheim) – nur diese Wege, keine Feldwege.
MESSPLATZ_IDS = {26708821, 26709382, 26709383, 26709318, 26709322, 26709334}
PED_WIDTH = 4.0
SIDEWALK_W = 2.2                                           # wie build.SIDEWALK_W
DROP = {775231253, 848034524, 32549109}                                         # Zufahrt E475672 N5469245: 19 % Gefälle, 20-cm-Stufen (Garagenrampe)


def scan(area=None, file=None, ids=None, min_share=0.0):
    """Gebiet/Datei/Zusatz-IDs/Mindestanteil im Gebiet als Parameter (orte_roads.py); ohne Angaben wie bisher."""
    import osmium

    import bonfeld_roads
    from osm_extract import MINOR, TR
    area = shapely.box(*BOX) if area is None else area
    file = FILE if file is None else file
    extra = MESSPLATZ_IDS if ids is None else ids      # eigener Name – `ids` heißt in way() die Knotenliste
    shapely.prepare(area)
    out = []

    class H(osmium.SimpleHandler):
        def way(self, w):
            t = w.tags
            hw = t.get("highway")
            ped = hw == "pedestrian"
            if hw not in MINOR and not ped:
                return
            if hw == "service" and t.get("service") in ("parking_aisle", "driveway", "drive-through", "emergency_access"):
                return
            if t.get("area") == "yes" or t.get("access") in ("private", "no"):
                return
            try:
                ll = np.array([(n.lon, n.lat) for n in w.nodes], np.float64)
                ids = [n.ref for n in w.nodes]
            except osmium.InvalidLocationError:
                return
            if len(ll) < 2 or (ped and ids[0] == ids[-1]):               # Platzflächen sind keine Wege
                return
            x, y = TR.transform(ll[:, 0], ll[:, 1])
            xy = np.stack([x, y], 1)
            ln = shapely.LineString(xy)
            if not ln.intersects(area) and w.id not in extra:
                return
            if min_share and w.id not in extra and ln.intersection(area).length < min_share * ln.length:
                return
            lay = t.get("layer", "0")
            out.append(dict(
                id=w.id, hw="living_street" if ped else hw, xy=xy, nodes=ids,
                name=t.get("name", ""), ref=t.get("ref", ""),
                lanes=t.get("lanes"), width=t.get("width") or (PED_WIDTH if ped else None), oneway=t.get("oneway", "no"),
                bridge=t.get("bridge", "no") not in ("no",), tunnel=t.get("tunnel", "no") not in ("no",),
                layer=int(lay) if lay.lstrip("-").isdigit() else 0,
                surface=t.get("surface", ""), junction=t.get("junction", ""), fussgaenger=ped))

    H().apply_file(str(OSM_DIR / "karlsruhe-regbez.osm.pbf"), locations=True)
    new = list({r["id"]: r for r in out}.values())
    bb = shapely.union_all([shapely.LineString(r["xy"]) for r in new]).buffer(50).bounds
    hit = bonfeld_roads.attach_dlm(new, bb)
    for r in new:                                                       # Fußgängerzone: keine Fahrbahnbreite der Nachbarstraße
        if r["fussgaenger"]:
            r["brf"] = None
    new = [r for r in new if r["id"] not in DROP]
    new, st = _fit(new)
    pickle.dump(new, open(file, "wb"))
    print(f"{len(new)} Wege -> {file} ({hit} mit DLM-Breite); an die Bebauung angepasst: {st}")


def _fit(rs):
    """Gassen im alten Ortskern: Fahrbahn so breit, wie zwischen den Häusern (LoD2) Platz ist; wo kein Gehweg passt,
    wird der Weg wie eine Zufahrt ohne Gehweg gebaut (hw = service, Klasse aus OSM bleibt in hw_osm)."""
    import roads as RD
    import stuetzmauern
    qs = np.arange(0.5, 6.01, 0.25)
    out, st = [], {"schmaler": 0, "ohne_gehweg": 0, "entfallen": 0}
    for r in rs:
        line = shapely.LineString(r["xy"])
        d = np.arange(0.5, line.length, 1.0)
        if len(d) < 2:
            out.append(r)
            continue
        pts = np.array([line.interpolate(x).coords[0] for x in d])
        p2 = np.array([line.interpolate(min(x + 0.3, line.length)).coords[0] for x in d])
        tv = p2 - pts
        tv /= np.maximum(np.linalg.norm(tv, axis=1, keepdims=True), 1e-9)
        nv = np.column_stack([-tv[:, 1], tv[:, 0]])
        clear = np.full(len(pts), np.inf)
        for q in qs[::-1]:
            for sg in (1, -1):
                h = stuetzmauern._in_building(pts[:, 0] + sg * q * nv[:, 0], pts[:, 1] + sg * q * nv[:, 1])
                clear[h] = q
        if stuetzmauern._in_building(pts[:, 0], pts[:, 1]).mean() > 0.3:       # Achse läuft durch Gebäude (Durchfahrt, Hof)
            st["entfallen"] += 1
            continue
        c10 = float(np.percentile(clear, 10))
        r["hw_osm"], r["frei"] = r["hw"], (round(c10, 2) if np.isfinite(c10) else None)
        w0 = RD.road_width(r)
        w = w0
        if c10 < w0 / 2 + 0.3:
            w = max(3.0, 2 * (c10 - 0.3))
            r["brf"], r["width"] = None, round(w, 1)
            st["schmaler"] += 1
        if c10 < w / 2 + SIDEWALK_W - 0.5 and r["hw"] != "service":
            r["hw"] = "service"
            if not r.get("width"):
                r["brf"], r["width"] = None, round(w, 1)
            st["ohne_gehweg"] += 1
        out.append(r)
    return out, st


def _load():
    return pickle.load(open(FILE, "rb")) if FILE.exists() else []


def extra_roads(existing):
    """Wege für roads.load_roads(): alles aus der eigenen Datei, was das Netz noch nicht kennt."""
    have = {r["id"] for r in existing}
    return [dict(r) for r in _load() if r["id"] not in have]


def liste(existing=None):
    rs = _load()
    km, n = {}, {}
    for r in rs:
        k = "Fußgängerzone" if r.get("fussgaenger") else r["hw"]
        km[k] = km.get(k, 0) + shapely.LineString(r["xy"]).length / 1000
        n[k] = n.get(k, 0) + 1
    print(f"{len(rs)} Wege, {sum(km.values()):.2f} km:", {k: f"{n[k]} / {km[k]:.2f} km" for k in sorted(km, key=lambda k: -km[k])})
    names = sorted({r["name"] for r in rs if r["name"]})
    print(f"{len(names)} Straßennamen:", ", ".join(names))
    blk = sorted({(int(x // 1000) - (int(x // 1000) + 1) % 2, int(y // 1000) - int(y // 1000) % 2) for r in rs for x, y in r["xy"]})
    print("Blöcke:", " | ".join(f"{a} {b}" for a, b in blk))
    if existing is not None:
        have = {r["id"] for r in existing}
        print("schon im Netz:", sum(r["id"] in have for r in rs))


if __name__ == "__main__":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    if len(sys.argv) < 2 or sys.argv[1] != "liste":
        scan()
    liste()
