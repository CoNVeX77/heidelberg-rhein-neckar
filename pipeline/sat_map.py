"""Satellitenkarte für ComfyMap -> <layout>/map_mini.png

ComfyMap nimmt `map_mini.png` vor `map.png`, rechnet Positionen aber mit data/map.ini -> gleiche Pixelmaße wie
map.png (8192 x 7330, 4,64 m/px). AC-eigene Karte und CM nutzen weiter die Linienkarte map.png.
Hintergrund: Luftbild (data/dop, LGL DOP20), darüber Straßen halbtransparent + Namen wie in map.png.

python sat_map.py [ausgabeordner]     (Standard: build/sat_map/<layout>/map_mini.png)
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

import steinsberg
from config import BUILD, DOP_DIR, E_MAX, E_MIN, N_MAX, N_MIN, ORIGIN_E, ORIGIN_N
from roads import load_roads

W = 8192


def build(layout, roads, out_dir):
    import make_track
    from config import map_bounds_km, tile_exists       # Rahmen inkl. aktiver Erweiterung
    e0, e1, n0, n1 = map_bounds_km()
    xmin, xmax = e0 * 1000 - ORIGIN_E, e1 * 1000 - ORIGIN_E
    zmin, zmax = -(n1 * 1000 - ORIGIN_N), -(n0 * 1000 - ORIGIN_N)
    scale = (xmax - xmin) / W
    H = int(np.ceil((zmax - zmin) / scale))
    sat = Image.new("RGB", (W, H), (38, 52, 38))
    n = 0
    for ke in range(e0, e1):
        for kn in range(n0, n1):
            p = DOP_DIR / f"{ke}_{kn}.jpg"
            if not p.exists() or not tile_exists(ke, kn):
                continue
            x0 = (ke * 1000 - ORIGIN_E - xmin) / scale
            y0 = (-((kn + 1) * 1000 - ORIGIN_N) - zmin) / scale
            x1 = ((ke + 1) * 1000 - ORIGIN_E - xmin) / scale
            y1 = (-(kn * 1000 - ORIGIN_N) - zmin) / scale
            a, b, c, d = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
            im = Image.open(p).convert("RGB")
            if (ke, kn) == steinsberg.LOD2_TILE:          # Baustelle wie im Spiel übermalt
                im = steinsberg.dop_patch(ke, kn, im)
            im = im.resize((c - a, d - b), Image.LANCZOS)
            sat.paste(im, (a, b))
            n += 1
    if layout == "komplett":                                      # Luftbild der Nordschleife, gedreht wie im Spiel
        import nordschleife
        n += nordschleife.luftbild(sat, e0, n1, scale)
    # etwas dunkler/entsättigt, damit Straßen und Markierungen lesbar bleiben
    sat = ImageEnhance.Color(sat).enhance(0.85)
    sat = ImageEnhance.Brightness(sat).enhance(0.66)             # dunkler, damit die Straßen herausstechen
    img = sat.convert("RGBA")
    over = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(over)
    # jede gebaute Straße deckend mit dunklem Rand, nach Klasse gestaffelt – Autobahn/Schnellstraße hellblau,
    # Bundes-/Landes-/Kreisstraße weiß, Nebenstraße hellgrau. Kleine zuerst, große obenauf.
    def _klasse(r):
        hw = r["hw"]
        if hw.startswith(("motorway", "trunk")):
            return 3
        if hw.startswith(("primary", "secondary")):
            return 2
        return 1 if hw.startswith("tertiary") else 0
    STIL = {0: (3, (228, 232, 236, 255)), 1: (5, (255, 255, 255, 255)), 2: (6, (255, 255, 255, 255)), 3: (9, (120, 196, 255, 255))}
    lines = []
    for r in roads:
        px = (r["xy"][:, 0] - ORIGIN_E - xmin) / scale
        pz = (-(r["xy"][:, 1] - ORIGIN_N) - zmin) / scale
        lines.append((_klasse(r), list(zip(px, pz))))
    for kl in (0, 1, 2, 3):
        w, col = STIL[kl]
        for k_, pts in lines:
            if k_ == kl:
                dr.line(pts, fill=(12, 14, 18, 255), width=w + 4, joint="curve")
        for k_, pts in lines:
            if k_ == kl:
                dr.line(pts, fill=col, width=w, joint="curve")
    if layout == "komplett":
        try:
            from hockenheim_map import draw_course
            draw_course(over)
        except Exception as ex:                                   # Hockenheim-Zeichnung ist optional
            print("Hockenheim nicht gezeichnet:", ex)
    import runden                                                 # alle aktiven Runden (runden.py)
    for i_, rr in enumerate(runden.aktive() if layout == "komplett" else []):  # große Runde orange (wie die Routentafeln)
        import runde_linie                                        # Linie auf der Straße, nicht die Sehnen zwischen Knoten
        u = runde_linie.linie(roads, datei=rr["datei"])
        pts = list(zip((u[:, 0] - ORIGIN_E - xmin) / scale, (-(u[:, 1] - ORIGIN_N) - zmin) / scale))
        # zweite Runde schmaler obenauf, damit auf gemeinsamen Stücken beide zu sehen sind (wie ac-stats)
        dr.line(pts, fill=(12, 14, 18, 255), width=8 if i_ else 17, joint="curve")
        dr.line(pts, fill=tuple(rr["karte"]) + (255,), width=5 if i_ else 11, joint="curve")

    def to_px(utm):
        return np.column_stack([(utm[:, 0] - ORIGIN_E - xmin) / scale, (-(utm[:, 1] - ORIGIN_N) - zmin) / scale])
    # Zeitstrecken auch hier
    make_track.zeitstrecken_zeichnen(dr, roads, to_px, W, H, rand=True)
    if layout == "komplett":
        import nordschleife
        nordschleife.zeichnen(dr, to_px, rand=True)
    img.alpha_composite(over)
    n_lab = make_track._map_labels(img, roads, to_px)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "map_mini.png"
    rgb = img.convert("RGB")
    rgb.save(out, optimize=True)
    if out.stat().st_size > 60e6:                                 # zu groß -> 256 Farben mit Dithering
        import nordschleife
        # feste Palettenplätze für die Linienfarben – sonst gehen wenige rote/grüne Pixel (Zeitstrecken)
        # in der 256-Farben-Palette unter (L 596 kam graubraun heraus).
        fest = [235, 45, 60, 70, 225, 70, 255, 130, 20, 255, 255, 255, 12, 14, 18, 120, 196, 255,
                30, 110, 230, *nordschleife.FARBE]                # Ostrunde kam graublau heraus, Nordschleife neu
        pal = rgb.quantize(256 - len(fest) // 3, method=Image.Quantize.MEDIANCUT).getpalette()[:(256 - len(fest) // 3) * 3] + fest
        pi = Image.new("P", (1, 1))
        pi.putpalette(pal)
        rgb.quantize(palette=pi, dither=Image.Dither.FLOYDSTEINBERG).save(out, optimize=True)
    print(f"{layout}: {n} Luftbildkacheln, {n_lab} Beschriftungen, {W}x{H} -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


def main():
    roads = load_roads()
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else BUILD / "sat_map"
    for lid in ("komplett", "heidelberg"):
        build(lid, roads, base / lid)
    # autobahn ist bytegleich mit heidelberg (build() unterscheidet nur „komplett“) -> kopieren statt rechnen
    import shutil
    (base / "autobahn").mkdir(parents=True, exist_ok=True)
    shutil.copy2(base / "heidelberg" / "map_mini.png", base / "autobahn" / "map_mini.png")
    print("autobahn: Kopie von heidelberg")


if __name__ == "__main__":
    main()
