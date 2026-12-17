"""Ausgerundete Einmündungen.

Der Belag einer Kreuzung ist die
Vereinigung der Straßenbänder – die Bordsteinecken sind deshalb rechtwinklig. Für die hier genannten Knoten werden die
einspringenden Ecken mit dem Radius R ausgerundet (Belag schließen: +R, −R) und als Zusatzbelag gespeichert; der Gehweg
weicht dort zurück, der Bordstein folgt dem Bogen.

    python ecken.py     -> data/osm/ecken_paved.wkb  (danach die betroffenen Blöcke neu bauen)
Einbindung: build._paved_extra_for lädt die Datei wie die übrigen Zusatzflächen.
"""
import shapely

from config import OSM_DIR

FILE = OSM_DIR / "ecken_paved.wkb"
# (Ost, Nord, Eckradius m, Umkreis m, Name)
ECKEN = [
    (476985.7, 5475251.9, 6.0, 16.0, "Mühlingstraße / B 3 Dossenheimer Landstraße (Knoten 13888176)"),
]


def build():
    from roads import load_roads
    roads = [r for r in load_roads() if not r["bridge"] and not r.get("tunnel")]
    tree = shapely.STRtree([r["line"] for r in roads])
    out = []
    for e, n, rad, reach, name in ECKEN:
        c = shapely.Point(e, n)
        near = [roads[i] for i in tree.query(c.buffer(reach + 40), predicate="intersects")]
        g = shapely.union_all([r["line"].buffer(r["w"] / 2, cap_style="flat", join_style="mitre") for r in near])
        fill = g.buffer(rad, join_style="round").buffer(-rad, join_style="round").difference(g)
        fill = fill.intersection(c.buffer(reach))
        parts = [q.buffer(0.15) for q in getattr(fill, "geoms", [fill]) if q.geom_type == "Polygon" and q.area > 0.5]
        out.extend(parts)
        print(f"{name}: {len(parts)} Ecken, zusammen {sum(q.area for q in parts):.1f} m² Belag, Radius {rad} m")
    mp = shapely.MultiPolygon([q for q in out if q.geom_type == "Polygon"])
    FILE.write_bytes(shapely.to_wkb(mp))
    print("->", FILE)
    return mp


if __name__ == "__main__":
    build()
