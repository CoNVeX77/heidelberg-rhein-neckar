"""Basis-DLM (LGL): Fahrbahnbreite/Spurzahl auf OSM-Wege übertragen, Ortslagen.

Ergebnis: data/osm/roads_dlm.pkl (Felder brf, fsz) und data/bdlm/ortslage.wkb
Datenquelle: LGL, www.lgl-bw.de, dl-de/by-2-0
"""
import glob
import pickle

import numpy as np
import pyogrio
import shapely
from shapely.geometry import Point

from config import DATA, E_MAX, E_MIN, N_MAX, N_MIN, OSM_DIR

BD = DATA / "bdlm"
BB = (E_MIN * 1000 - 500, N_MIN * 1000 - 500, E_MAX * 1000 + 500, N_MAX * 1000 + 500)
MAX_D = 7.0
MAX_ANG = 35.0


def _shp(name):
    return glob.glob(str(BD / "ex" / "**" / f"{name}.shp"), recursive=True)[0]


def _dir(line, s):
    a = np.array(line.interpolate(max(0, s - 2)).coords[0])
    b = np.array(line.interpolate(min(line.length, s + 2)).coords[0])
    d = b - a
    return d / max(np.linalg.norm(d), 1e-9)


def main():
    df = pyogrio.read_dataframe(_shp("ver01_l"), bbox=BB)
    # Straßenachsen mit Fahrbahntrennung tragen keine Breite -> nur Fahrbahnachsen nutzen
    df = df[~((df["OBJART_TXT"] == "AX_Strassenachse") & (df["FTR"].astype(str) == "2000"))]
    lines = list(df.geometry.values)
    brf = df["BRF"].astype(float).values
    fsz = df["FSZ"].astype(float).values
    tree = shapely.STRtree(lines)

    with open(OSM_DIR / "roads.pkl", "rb") as f:
        roads = pickle.load(f)
    hit = 0
    for r in roads:
        xy = r["xy"]
        line = shapely.LineString(xy)
        if line.length < 1:
            continue
        ss = np.arange(0, line.length, 10.0) + min(5.0, line.length / 2)
        ss = ss[ss < line.length]
        pts = shapely.points([line.interpolate(s).coords[0] for s in ss])
        idx, dist = tree.query_nearest(pts, max_distance=MAX_D, return_distance=True, all_matches=False)
        b_vals, f_vals = [], []
        for (pi, li) in zip(*idx):
            dw = _dir(line, ss[pi])
            L = lines[li]
            dl = _dir(L, L.project(pts[pi]))
            if abs(float(dw @ dl)) < np.cos(np.radians(MAX_ANG)):
                continue
            if not np.isnan(brf[li]):
                b_vals.append(brf[li])
            if not np.isnan(fsz[li]) and fsz[li] > 0:
                f_vals.append(fsz[li])
        r["brf"] = float(np.median(b_vals)) if len(b_vals) >= max(1, len(ss) // 3) else None
        r["fsz"] = int(round(np.median(f_vals))) if f_vals else None
        hit += r["brf"] is not None
    with open(OSM_DIR / "roads_dlm.pkl", "wb") as f:
        pickle.dump(roads, f)
    print(f"{len(roads)} Wege, davon {hit} mit DLM-Fahrbahnbreite")

    s = pyogrio.read_dataframe(_shp("sie01_f"), bbox=BB)
    ort = shapely.union_all(s.geometry.values)
    (BD / "ortslage.wkb").write_bytes(shapely.to_wkb(ort))
    print(f"Ortslagen: {len(s)} Flächen, {ort.area/1e6:.0f} km²")


if __name__ == "__main__":
    main()
