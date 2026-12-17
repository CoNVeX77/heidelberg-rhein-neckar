"""Nordschleife in der Karte.

Runde 1:1 aus Laserdaten, gedreht (40°) und 100 m tiefer nördlich von Siedelsbrunn, Tunnel ab L 535 (E484553 N5486000) bis T13.
Gebaut wird in build/nordschleife (Kopie der Bauskripte: pipeline/nordschleife_bau/):
    ring.py -> analyse.py -> kerb.py -> bruecken.py -> geo.py -> bau_ns.py karte -> pruef.py karte / frei.py karte
Fertige Dateien: build/nordschleife/karte/nordschleife_{strecke,gelaende,objekte}.kn5, nur im Layout „komplett“.
Ausschalten: AKTIV = False und make_track neu laufen lassen.
"""
import json

import numpy as np

from config import BUILD, ORIGIN_E, ORIGIN_N

AKTIV = True
DIR = BUILD / "nordschleife" / "karte"
DATEIEN = ("nordschleife_strecke.kn5", "nordschleife_gelaende.kn5", "nordschleife_objekte.kn5")
SICHT = {"nordschleife_strecke": 2500, "nordschleife_gelaende": 9000, "nordschleife_objekte": 1500}   # m Abstand zum Rechteck
# Detailpaket (nordschleife_bau/detailpaket.py): Tafeln, Brückenschilder, Beton, Abrieb, Farbe; nur Optik.
# DETAILS_AN = False + make_track schaltet es ab. Nach Neubau der Strecke detailpaket.py neu laufen lassen (liegt auf deren Ecken).
DETAILS_AN = True
DETAILS = BUILD / "nordschleife_details" / "nordschleife_details.kn5"
DETAILS_SICHT = 700                                                # m Abstand zum Rechteck der Objekte (größte Sichtweite 580)
WINTER = {"ns_grass": 0.8, "ns_wald": 0.8, "ns_luft_?": 0.35}       # seasonWinter je Material (winter.py)
QUELLE = "Nordschleife: Geländedaten und Luftbild ©GeoBasis-DE / LVermGeoRP (2025), dl-de/by-2-0."


def aktiv():
    return AKTIV and all((DIR / f).is_file() for f in DATEIEN)


def dateien():
    """[(Pfad, einbauen?)] aller Dateien für make_track; bei False wird eine alte Kopie entfernt."""
    return [(DIR / f, aktiv()) for f in DATEIEN] + [(DETAILS, aktiv() and DETAILS_AN and DETAILS.is_file())]


def ziele():
    """Teleportziele [(Name, UTM-Punkt, NHN-Höhe, Kompasskurs)]; nur in Fahrtrichtung der Runde."""
    if not aktiv():
        return []
    return [(d["name"], np.array([d["E"], d["N"]]), d["z"] + 0.5, d["kurs"])
            for d in json.loads((DIR / "ziele.json").read_text(encoding="utf-8"))]


def fern_zeilen():
    """Zeilen für fern.lua: Knoten = Dateiname, Rechteck der Datei, Sichtweite."""
    if not aktiv():
        return []
    r = json.loads((DIR / "rechtecke.json").read_text(encoding="utf-8"))
    z = [(n, r[n], w) for n, w in SICHT.items()]
    if dateien()[-1][1]:
        z.append((DETAILS.stem, r["nordschleife_objekte"], DETAILS_SICHT))
    return [f"  {{ '{n}', {q[0]:.0f}, {q[1]:.0f}, {q[2]:.0f}, {q[3]:.0f}, {w} }}," for n, q, w in z]


FARBE = (235, 60, 200)                                              # Runde in allen Karten (Spiel, Navi, ac-stats)


def linien():
    """(Runde (N, 3) ohne Schlusspunkt, Zufahrt (M, 3), Abschnittsname je Rundenpunkt) in UTM + NHN-Höhe; None ohne Daten.
    Erzeugt von nordschleife_bau/karten_linie.py."""
    f = DIR / "karten_linie.npz"
    if not aktiv() or not f.is_file():
        return None
    d = np.load(f)
    return d["runde"], d["zufahrt"], [str(n) for n in d["name"]]


def zeichnen(dr, to_px, rand=False):
    """Runde und Zufahrt in die Karte zeichnen."""
    if not aktiv():
        return
    d = np.load(DIR / "linie.npz")
    for xy, w, col in ((d["zufahrt"], 6, (255, 255, 255)), (np.vstack([d["runde"], d["runde"][:1]]), 9, FARBE)):
        p = [tuple(q) for q in to_px(xy)]
        if rand:
            dr.line(p, fill=(12, 14, 18, 255), width=w + 6, joint="curve")
        dr.line(p, fill=col + (255,), width=w, joint="curve")
    try:
        from PIL import ImageFont
        (x, y), = to_px(np.array([d["runde"].mean(0)]))
        dr.text((x, y), "Nürburgring Nordschleife", font=ImageFont.truetype("arialbd.ttf", 44), anchor="mm",
                fill=(255, 255, 255, 255), stroke_width=4, stroke_fill=(0, 0, 0, 255))
    except OSError:                                                 # Schrift fehlt -> nur die Linie
        pass


def luftbild(sat, e0, n1, scale):
    """DOP20 der Nordschleife, gedreht wie im Spiel, in die Luftbildkarte einsetzen (Rand 400 m weich).
    sat = PIL-Bild, e0/n1 = linke obere Ecke in km, scale = m je Bildpunkt."""
    if not aktiv():
        return 0
    from PIL import Image
    from scipy import ndimage
    q = DIR.parent
    kacheln = [(tuple(map(int, f.stem.split("_"))), f) for f in (q / "dop").glob("*.npy")]
    if not kacheln or not (q / "lage.npz").is_file():
        print("Nordschleife: Luftbildkacheln fehlen, Karte ohne Luftbild dort")
        return 0
    k0, b0 = min(k[0] for k, _ in kacheln), min(k[1] for k, _ in kacheln)
    nx, ny = max(k[0] for k, _ in kacheln) - k0 + 1, max(k[1] for k, _ in kacheln) - b0 + 1
    M5 = 200                                                        # Punkte je km (5 m), Zeile 0 = Süden
    mos, da = np.zeros((ny * M5, nx * M5, 3), "f4"), np.zeros((ny * M5, nx * M5), "f4")
    for (e, n), f in kacheln:
        a = np.load(f, mmap_mode="r").transpose(1, 2, 0)
        im = Image.fromarray(np.ascontiguousarray(a)).resize((M5, M5), Image.BOX)
        r, c = (n - b0) * M5, (e - k0) * M5
        mos[r:r + M5, c:c + M5] = np.asarray(im, "f4")[::-1]
        da[r:r + M5, c:c + M5] = 1
    rand = np.pad(da, 1)                                            # Abstand zum Rand der Abdeckung
    weich = np.clip(ndimage.distance_transform_edt(rand)[1:-1, 1:-1] * 5 / 400, 0, 1)
    x0, x1, z0, z1 = json.loads((DIR / "rechtecke.json").read_text(encoding="utf-8"))["nordschleife_gelaende"]
    e_a, e_b, n_a, n_b = x0 + ORIGIN_E, x1 + ORIGIN_E, ORIGIN_N - z1, ORIGIN_N - z0
    px0, px1 = int(np.ceil((e_a - e0 * 1000) / scale)), int((e_b - e0 * 1000) / scale)
    py0, py1 = int(np.ceil((n1 * 1000 - n_b) / scale)), int((n1 * 1000 - n_a) / scale)
    ee, nn = np.meshgrid(e0 * 1000 + (np.arange(px0, px1) + .5) * scale, n1 * 1000 - (np.arange(py0, py1) + .5) * scale)
    g = np.load(q / "lage.npz")                                     # wie nordschleife_bau/verbindung.py inv()
    echt = (np.c_[ee.ravel(), nn.ravel()] - g["POS"] + g["c2"]) @ g["M"].T + g["c"]
    ko = [(echt[:, 1] / 1000 - b0) * M5 - .5, (echt[:, 0] / 1000 - k0) * M5 - .5]
    w = ndimage.map_coordinates(weich, ko, order=1, cval=0).reshape(ee.shape)[..., None]
    neu = np.stack([ndimage.map_coordinates(mos[..., i], ko, order=1, mode="nearest").reshape(ee.shape) for i in range(3)], -1)
    box = (px0, py0, px1, py1)
    alt = np.asarray(sat.crop(box).convert("RGB"), "f4")
    sat.paste(Image.fromarray((alt * (1 - w) + neu * w).round().clip(0, 255).astype("u1")), box)
    return len(kacheln)
