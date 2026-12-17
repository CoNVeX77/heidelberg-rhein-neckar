"""Neckar-Wasserfläche für die Ost-Erweiterung als EIGENE Probe-Datei.

Die installierte build/neckar_water.kn5 (build_neckar_water.py) deckt nur das alte Rechteck bis E 495 ab. Dieses
Skript erzeugt dasselbe für den Rahmen der Ost-Blöcke (E 495–507 / N 5470–5484), ohne gemeinsame Dateien anzufassen:
  1) Neckarachse + OSM-Flussflächen aus dem Karlsruhe-Extrakt für den Ost-Rahmen -> build/ost/wdata/water/*.wkb
  2) build_neckar_water mit umgestelltem Rahmen und Ordnern -> build/ost/neckar_water_ost.kn5
Daten: LGL BW (dl-de/by-2-0), (c) OpenStreetMap-Mitwirkende (ODbL)

python ost_neckar_water.py
"""
import os
import shutil

import shapely

import audit_neckar
import build_neckar_water as BNW
import extract_neckar as EN
from config import BUILD, DATA, OSM_DIR, OST_BLOCKS

E0, E1 = min(e for e, _ in OST_BLOCKS), max(e for e, _ in OST_BLOCKS) + 2
N0, N1 = min(n for _, n in OST_BLOCKS), max(n for _, n in OST_BLOCKS) + 2
WD = BUILD / "ost" / "wdata"
WB = BUILD / "ost" / "wbuild"


class NeckarOst(audit_neckar.Neckar):
    def way(self, w):
        if w.tags.get("waterway") != "river" or w.tags.get("name", "").casefold() != "neckar":
            return
        xy = [self.tr.transform(n.lon, n.lat) for n in w.nodes if n.location.valid()]
        if len(xy) > 1:
            line = shapely.LineString(xy)
            if line.intersects(shapely.box(E0 * 1000 - 2000, N0 * 1000 - 2000, E1 * 1000 + 2000, N1 * 1000 + 2000)):
                self.lines.append(line)


def main():
    (WD / "water").mkdir(parents=True, exist_ok=True)
    (WD / "bdlm").mkdir(parents=True, exist_ok=True)
    WB.mkdir(parents=True, exist_ok=True)
    shutil.copy2(DATA / "bdlm" / "vegwater.pkl", WD / "bdlm" / "vegwater.pkl")
    src = str(OSM_DIR / "karlsruhe-regbez.osm.pbf")
    ax = NeckarOst()
    ax.apply_file(src, locations=True)
    lines = shapely.union_all(ax.lines)
    h = EN.WaterAreas(lines.buffer(80))
    h.apply_file(src, locations=True)
    (WD / "water" / "neckar_axis.wkb").write_bytes(shapely.to_wkb(lines))
    (WD / "water" / "neckar_osm.wkb").write_bytes(shapely.to_wkb(shapely.union_all(h.polys)))
    print(f"Achse {lines.length / 1000:.1f} km, OSM-Flussflächen {len(h.polys)}")
    BNW.E_MIN, BNW.E_MAX, BNW.N_MIN, BNW.N_MAX = E0, E1, N0, N1
    BNW.REGION = shapely.box(E0 * 1000, N0 * 1000, E1 * 1000, N1 * 1000)
    BNW.DATA, BNW.BUILD = WD, WB
    BNW.main()
    os.replace(WB / "neckar_water.kn5", BUILD / "ost" / "neckar_water_ost.kn5")
    print("->", BUILD / "ost" / "neckar_water_ost.kn5")


if __name__ == "__main__":
    main()
