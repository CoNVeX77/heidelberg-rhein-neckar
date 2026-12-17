"""Vorschaubild eines Layouts (ui/<layout>/preview.png): Luftbild über das GANZE Layoutgebiet mit Straßennetz.
–
Vorher schnitt make_track für jedes Layout dieselbe 1-km-Kachel 477_5475 aus.

    bild(blocks, roads)  -> PIL-Bild 1024 x 576: Rahmen um die Detail-Blöcke, auf 16:9 erweitert; Kacheln außerhalb des
                            Layouts abgedunkelt, Ränder ohne Karte mit unscharfem Kartenbild gefüllt.
    python layout_preview.py [layout]   Probebild -> build/layout_preview_<layout>.png
"""
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from config import BUILD, DOP_DIR, tile_exists

SIZE = (1024, 576)
SS = 3                      # Überabtastung für glatte Linien


def bild(blocks, roads, runde=None, size=SIZE, rahmen=None):
    """rahmen = (e0, e1, n0, n1) in km: dieser Ausschnitt füllt das Bild (sonst der Rahmen um alle Blöcke)."""
    W, H = size[0] * SS, size[1] * SS
    if rahmen:
        e0, e1, n0, n1 = (v * 1000.0 for v in rahmen)
    else:
        e0, e1 = min(e for e, _ in blocks) * 1000.0, (max(e for e, _ in blocks) + 2) * 1000.0
        n0, n1 = min(n for _, n in blocks) * 1000.0, (max(n for _, n in blocks) + 2) * 1000.0
    pad = 0.012 * max(e1 - e0, n1 - n0)
    e0, e1, n0, n1 = e0 - pad, e1 + pad, n0 - pad, n1 + pad
    sc = min(W / (e1 - e0), H / (n1 - n0))                       # px je m: alles passt hinein
    cx, cy = (e0 + e1) / 2, (n0 + n1) / 2
    px = lambda e: (np.asarray(e) - cx) * sc + W / 2
    py = lambda n: (cy - np.asarray(n)) * sc + H / 2
    img = Image.new("RGB", (W, H), (24, 30, 26))
    drin = {(e + de, n + dn) for e, n in blocks for de in (0, 1) for dn in (0, 1)}
    ke0, ke1 = int(np.floor((cx - W / 2 / sc) / 1000)), int(np.ceil((cx + W / 2 / sc) / 1000))
    kn0, kn1 = int(np.floor((cy - H / 2 / sc) / 1000)), int(np.ceil((cy + H / 2 / sc) / 1000))
    maske = Image.new("L", (W, H), 0)                            # wo Luftbild liegt
    md = ImageDraw.Draw(maske)
    for ke in range(ke0, ke1):
        for kn in range(kn0, kn1):
            p = DOP_DIR / f"{ke}_{kn}.jpg"
            if not p.exists() or not tile_exists(ke, kn):
                continue
            a, b = int(round(float(px(ke * 1000)))), int(round(float(py((kn + 1) * 1000))))
            c, d = int(round(float(px((ke + 1) * 1000)))), int(round(float(py(kn * 1000))))
            if c <= a or d <= b:
                continue
            im = Image.open(p)
            im.draft("RGB", (max(c - a, 1) * 2, max(d - b, 1) * 2))
            im = im.convert("RGB").resize((c - a, d - b), Image.LANCZOS)
            if (ke, kn) not in drin:                             # Kartengebiet außerhalb dieses Layouts: gedämpft
                im = ImageEnhance.Brightness(ImageEnhance.Color(im).enhance(0.4)).enhance(0.55)
            img.paste(im, (a, b))
            md.rectangle([a, b, c - 1, d - 1], fill=255)
    img = ImageEnhance.Contrast(ImageEnhance.Color(img).enhance(1.12)).enhance(1.06)
    # Ränder ohne Karte: unscharfes, dunkles Kartenbild statt schwarzer Balken
    hint = img.resize((W // 24, H // 24), Image.BILINEAR)
    box = maske.getbbox()
    if box:
        hint = img.crop(box).resize((W, H), Image.BILINEAR).filter(ImageFilter.GaussianBlur(40 * SS))
        hint = ImageEnhance.Brightness(hint).enhance(0.45)
        img = Image.composite(img, hint, maske)
    over = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(over)
    def stufe(r):
        hw = r["hw"]
        return 2 if hw.startswith(("motorway", "trunk")) else 1 if hw.startswith(("primary", "secondary")) else None
    lin = {1: [], 2: []}
    for r in roads:
        k = stufe(r)
        if k:
            lin[k].append(list(zip(px(r["xy"][:, 0]), py(r["xy"][:, 1]))))
    km = (e1 - e0) / 1000.0
    f = max(0.55, min(1.6, 30.0 / km)) * SS                      # Linienbreite je nach Maßstab
    for k, (w, col) in ((1, (1.3, (255, 255, 255, 215))), (2, (2.2, (130, 205, 255, 255)))):
        for pts in lin[k]:
            dr.line(pts, fill=(10, 12, 16, 150), width=max(1, int(round((w + 1.4) * f))), joint="curve")
        for pts in lin[k]:
            dr.line(pts, fill=col, width=max(1, int(round(w * f))), joint="curve")
    if runde is not None and len(runde) > 1:
        pts = list(zip(px(runde[:, 0]), py(runde[:, 1])))
        dr.line(pts, fill=(10, 12, 16, 200), width=max(1, int(round(4.4 * f))), joint="curve")
        dr.line(pts, fill=(255, 135, 25, 255), width=max(1, int(round(2.8 * f))), joint="curve")
    img = img.convert("RGBA")
    img.alpha_composite(over)
    return img.convert("RGB").resize(size, Image.LANCZOS)


def _runde(roads):
    try:
        import runden                                             # Hauptrunde laut runden.py
        if runden.aktive():
            import runde_linie
            return runde_linie.linie(roads, datei=runden.aktive()[0]["datei"])
    except Exception as ex:                                       # noqa: BLE001 – Runde ist nur Zugabe
        print("Runde nicht gezeichnet:", ex)
    return None


def rahmen(lid):
    """komplett: das Kernrechteck füllt die Bildhöhe; die Ausläufer (Weinheim–Laudenbach, A 6 bis Bonfeld) laufen
    aus dem Bild, sonst wäre die Karte nur 40 % der Bildbreite."""
    from config import E_MAX, E_MIN, N_MAX, N_MIN
    return (E_MIN, E_MAX, N_MIN, N_MAX) if lid == "komplett" else None


if __name__ == "__main__":
    import make_track
    from roads import load_roads
    lid = sys.argv[1] if len(sys.argv) > 1 else "komplett"
    roads = load_roads()
    blocks = make_track.layouts(roads)[lid][2]
    out = BUILD / f"layout_preview_{lid}.png"
    bild(blocks, roads, _runde(roads) if lid == "komplett" else None, rahmen=rahmen(lid)).save(out)
    print(out)
