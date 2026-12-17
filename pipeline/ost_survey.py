"""Übersicht für die Ost-Erweiterung Neckartal / Eberbach / badischer Odenwald
.

Liest Hauptstraßen und Ortsnamen im Rahmen E 491–511 / N 5448–5490 aus den OSM-Extrakten (Karlsruhe + Stuttgart),
die Landesgrenze BW aus dem Basis-DLM (AX_Gebiet_Bundesland) und schreibt
  build/ost/survey.json     je 2-km-Block: km je Straße (ref bzw. Klasse), BW-Anteil, Orte, Status
  build/ost/uebersicht.png  Blockraster (grau = schon Karte, grün = OST_BLOCKS Stufe 1, gelb = Stufe 2),
                            Hauptstraßen, Neckar, Landesgrenze, Ortsnamen
Ändert nichts an den Pipeline-Daten.
Daten: (c) OpenStreetMap-Mitwirkende, ODbL; LGL, www.lgl-bw.de, dl-de/by-2-0

python ost_survey.py
"""
import json
import os

import numpy as np
import osmium
import pyogrio
import shapely
from PIL import Image, ImageDraw, ImageFont

import dlm
from config import BUILD, OSM_DIR
from osm_extract import MAIN, TR

X0, X1, Y0, Y1 = 491000, 511000, 5448000, 5490000
AREA_E = range(495, 509, 2)          # Blockspalten des Erkundungsbereichs (507 = letzte)
AREA_N = range(5452, 5486, 2)
PBFS = [OSM_DIR / "karlsruhe-regbez.osm.pbf", BUILD / "bonfeld" / "stuttgart-regbez.osm.pbf"]
OUT = BUILD / "ost"


class H(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.ways, self.places, self.water = [], [], []

    def node(self, n):
        pl = n.tags.get("place")
        if pl in ("city", "town", "village", "suburb", "hamlet") and n.tags.get("name"):
            x, y = TR.transform(n.location.lon, n.location.lat)
            if X0 <= x <= X1 and Y0 <= y <= Y1:
                self.places.append((n.tags["name"], pl, float(x), float(y)))
        if n.tags.get("natural") == "peak" and n.tags.get("name") in ("Katzenbuckel", "Hohe Warte", "Krähberg"):
            x, y = TR.transform(n.location.lon, n.location.lat)
            if X0 <= x <= X1 and Y0 <= y <= Y1:
                self.places.append((n.tags["name"], "peak", float(x), float(y)))

    def way(self, w):
        hw = w.tags.get("highway")
        ww = w.tags.get("waterway")
        if hw not in MAIN and ww != "river":
            return
        try:
            lonlat = np.array([(n.lon, n.lat) for n in w.nodes], np.float64)
        except osmium.InvalidLocationError:
            return
        if len(lonlat) < 2:
            return
        x, y = TR.transform(lonlat[:, 0], lonlat[:, 1])
        if x.max() < X0 or x.min() > X1 or y.max() < Y0 or y.min() > Y1:
            return
        xy = np.stack([x, y], 1)
        if ww == "river":
            self.water.append(xy)
            return
        self.ways.append((w.id, hw, w.tags.get("ref", ""), w.tags.get("name", ""), xy))


def stufen():
    """(stufe1, stufe2) aus config – OST_BLOCKS ist immer lesbar, auch ohne AC_OST=1."""
    import config
    s1 = list(getattr(config, "OST_BLOCKS", []))
    s2 = list(getattr(config, "OST_STUFE2", []))
    return s1, s2


def main():
    import config
    OUT.mkdir(parents=True, exist_ok=True)
    h = H()
    seen = set()
    for p in PBFS:
        h.apply_file(str(p), locations=True)
    ways = []
    for wid, hw, ref, name, xy in h.ways:
        if wid not in seen:
            seen.add(wid)
            ways.append((wid, hw, ref, name, xy))
    places = list({(a, k): (a, k, x, y) for a, k, x, y in h.places}.values())
    print(f"{len(ways)} Hauptstraßen-Wege, {len(places)} Orte, {len(h.water)} Flussstücke im Rahmen")
    # Landesgrenze BW
    df = pyogrio.read_dataframe(dlm._shp("geb01_f"), bbox=(X0, Y0, X1, Y1))
    bw = shapely.union_all(df[df["OBJART_TXT"] == "AX_Gebiet_Bundesland"].geometry.values)
    have = set(config.tiles_2km(extra=True))
    blocks = {}
    for e in AREA_E:
        for n in AREA_N:
            box = shapely.box(e * 1000, n * 1000, e * 1000 + 2000, n * 1000 + 2000)
            b = dict(vorhanden=(e, n) in have, bw=round(bw.intersection(box).area / 4e6, 3), strassen={}, orte=[])
            for wid, hw, ref, name, xy in ways:
                part = shapely.LineString(xy).intersection(box)
                if part.length > 0:
                    r0 = ref.split(";")[0].strip()
                    key = r0 if r0 else hw
                    b["strassen"][key] = round(b["strassen"].get(key, 0) + part.length / 1000, 2)
            b["orte"] = sorted(a for a, k, x, y in places if box.contains(shapely.Point(x, y)) and k != "suburb")
            b["km_haupt"] = round(sum(b["strassen"].values()), 2)
            blocks[f"{e}_{n}"] = b
    s1, s2 = stufen()
    for k, b in blocks.items():
        e, n = map(int, k.split("_"))
        b["stufe"] = 1 if (e, n) in s1 else 2 if (e, n) in s2 else 0
    tmp = OUT / "survey.json.tmp"
    tmp.write_text(json.dumps(blocks, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, OUT / "survey.json")
    # Textraster
    print("Raster (km Hauptstraße, * = vorhanden, BW-Anteil < 1 mit h):")
    for n in sorted(AREA_N, reverse=True):
        row = []
        for e in AREA_E:
            b = blocks[f"{e}_{n}"]
            tag = "*" if b["vorhanden"] else ("h" if b["bw"] < 0.99 else " ")
            row.append(f"{e}:{b['km_haupt']:5.1f}{tag}")
        print(n, " ".join(row))
    for ref in ("B 37", "B 45", "B 292", "B 27", "L 524", "L 590", "L 2311", "L 595", "K 4103"):
        xs = [xy for _, hw, r, _, xy in ways if ref in [q.strip() for q in r.split(";")]]
        if xs:
            a = np.vstack(xs)
            print(f"{ref}: {sum(shapely.LineString(x).length for x in xs) / 1000:.1f} km im Rahmen, "
                  f"E {a[:, 0].min():.0f}–{a[:, 0].max():.0f}, N {a[:, 1].min():.0f}–{a[:, 1].max():.0f}")
    draw(ways, places, h.water, bw, blocks, have, s1, s2)


def draw(ways, places, water, bw, blocks, have, s1, s2):
    S = 0.05                                     # px je m (1 km = 50 px)
    W, Hh = int((X1 - X0) * S), int((Y1 - Y0) * S)

    def px(x, y):
        return (x - X0) * S, (Y1 - y) * S

    im = Image.new("RGB", (W, Hh + 60), (250, 250, 247))
    d = ImageDraw.Draw(im, "RGBA")
    # Hessen/außerhalb BW schraffiert
    for e in range(X0 // 1000, X1 // 1000):
        for n in range(Y0 // 1000, Y1 // 1000):
            if not bw.intersects(shapely.box(e * 1000 + 1, n * 1000 + 1, e * 1000 + 999, n * 1000 + 999)):
                x0, y0 = px(e * 1000, n * 1000 + 1000)
                d.rectangle([x0, y0, x0 + 50, y0 + 50], fill=(230, 225, 240, 255))
    # Blöcke
    for e in range(491, 511, 2):
        for n in range(5448, 5490, 2):
            x0, y0 = px(e * 1000, n * 1000 + 2000)
            box = [x0, y0, x0 + 100, y0 + 100]
            if (e, n) in have:
                d.rectangle(box, fill=(150, 150, 150, 110))
            elif (e, n) in s1:
                d.rectangle(box, fill=(80, 190, 90, 110))
            elif (e, n) in s2:
                d.rectangle(box, fill=(240, 210, 60, 90))
            d.rectangle(box, outline=(120, 120, 120, 255))
            d.text((x0 + 3, y0 + 2), f"{e}_{n}", fill=(60, 60, 60, 255))
    # Grenze E 509 (Genauigkeit)
    gx, _ = px(509000, 0)
    d.line([(gx, 0), (gx, Hh)], fill=(220, 0, 0, 255), width=2)
    # Landesgrenze
    for g in getattr(bw.boundary, "geoms", [bw.boundary]):
        c = np.asarray(g.coords)
        d.line([px(x, y) for x, y in c], fill=(140, 40, 160, 255), width=3)
    # Neckar
    for xy in water:
        d.line([px(x, y) for x, y in xy], fill=(60, 120, 220, 255), width=4)
    col = {"motorway": ((40, 60, 200), 5), "trunk": ((200, 40, 40), 4), "primary": ((220, 60, 40), 4),
           "secondary": ((230, 140, 20), 3), "tertiary": ((90, 90, 90), 2)}
    for wid, hw, ref, name, xy in sorted(ways, key=lambda w: -list(col).index(w[1].replace("_link", "")) if w[1].replace("_link", "") in col else 0):
        base = hw.replace("_link", "")
        c, wd = col.get(base, ((90, 90, 90), 1))
        d.line([px(x, y) for x, y in xy], fill=c + (255,), width=wd)
    try:
        f = ImageFont.truetype("arial.ttf", 13)
        fb = ImageFont.truetype("arialbd.ttf", 15)
    except OSError:
        f = fb = ImageFont.load_default()
    # Straßennummern (einmal je Ref und Block)
    done = set()
    for wid, hw, ref, name, xy in ways:
        r0 = ref.split(";")[0].strip()
        if not r0 or not (r0.startswith("B") or r0.startswith("L") or r0.startswith("A")):
            continue
        mid = xy[len(xy) // 2]
        key = (r0, int(mid[0] // 2000), int(mid[1] // 2000))
        if key in done:
            continue
        done.add(key)
        x, y = px(*mid)
        d.text((x + 3, y - 7), r0, fill=(150, 20, 20, 255), font=f)
    for a, k, x, y in places:
        if k == "suburb":
            continue
        p = px(x, y)
        r = 5 if k in ("town", "city") else 3
        d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=(0, 0, 0, 255))
        d.text((p[0] + 6, p[1] - 8), a, fill=(0, 0, 0, 255), font=fb if k in ("town", "city", "peak") else f)
    d.text((5, Hh + 5), "Ost-Erweiterung: grau = Karte heute, grün = Stufe 1 (OST_BLOCKS), gelb = Stufe 2, "
                        "rot senkrecht = E 509 (Genauigkeitsgrenze), violett = Landesgrenze BW, lila Flächen = außerhalb BW",
           fill=(0, 0, 0, 255), font=f)
    d.text((5, Hh + 25), "Rot B-Straße, orange L-Straße (secondary), grau K-Straße (tertiary), blau Neckar. "
                         "Daten: (c) OpenStreetMap-Mitwirkende, ODbL; LGL BW dl-de/by-2-0", fill=(0, 0, 0, 255), font=f)
    im.save(OUT / "uebersicht.png")
    print("Bild:", OUT / "uebersicht.png", im.size)


if __name__ == "__main__":
    main()
