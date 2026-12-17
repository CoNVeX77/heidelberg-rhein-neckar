"""Parkende Autos auf Parkplätzen und Parkstreifen, kartenweit.

Quelle: OSM-Parkflächen (areas.pkl „parking“, ebenerdig, nicht überdacht) und Parkgassen/Zufahrten (areas.pkl „service“).
  Parkplatz mit Gassen   Stellplätze quer zur Gasse auf beiden Seiten (5,4 m neben der Achse, Raster 2,6 m)
  Fläche ohne Gassen     schmal (< 3,4 m) = Längsparken, bis 7,5 m = eine Querreihe, sonst Reihen im Wechsel mit Fahrgassen
Je Parkplatz eine feste Belegung (FUELLUNG, aus der OSM-ID), je Stellplatz Zufall. Frei bleiben: Fahrbahnen und Gassen,
alle Startplätze der drei Layouts (AC_PIT/AC_START aus den installierten logic_*.kn5, 7 m), Hockenheimring,
Feldparkplatz Handschuhsheim (eigenes Modell), LoD2-Gebäude werden nicht geprüft (überdachte Flächen sind schon raus).

Fahrzeuge: fünf EIGENE neutrale Grundformen (Kleinwagen, Limousine, Kombi, SUV, Transporter), keine Marken, keine
Logos, keine Kennzeichen. Seit 13.12. nachmittags: gerundete Karosserie aus
Querschnitten, Radhäuser/Türfugen/Griffe im Seitenstreifen des Atlas (Form × Farbe), Zehneck-Räder mit Lauffläche,
Leuchten als eigene Flächen; ~216 Eckpunkte / 200 Dreiecke je Auto (vorher 102 / 66, Sicherung
build/parkautos_vor_schoener.py); Farben nach üblicher Verteilung. Rein visuell, KEINE Kollision. Je 2-km-Block
build/parkautos/parkautos_<E>_<N>.kn5, 200-m-Zellen, Sichtweite 220 m.

    python parkautos.py

Daten: (c) OpenStreetMap-Mitwirkende, ODbL
"""
import collections
import pickle

import numpy as np
import shapely

from config import AC_ROOT, BUILD, ORIGIN_E, ORIGIN_N, OSM_DIR, TRACK_NAME
from zaeune import Netz, _ac, block

AUSGABE = BUILD / "parkautos"
LOD = 220.0
ZELLE = 200.0
FUELLUNG = (0.04, 0.14)            # (vorher 0.12–0.42). Anteil belegter Stellplätze je Parkplatz (gleichverteilt dazwischen)
STELL_B, STELL_T = 2.6, 5.0        # Stellplatzraster quer / Tiefe
GASSE_HALB = 2.9                   # halbe Gassenbreite
START_FREI = 7.0
NAH_STRASSE = 140.0                # m: Autos weiter weg von jeder Straße sieht niemand aus der Nähe
HOCKENHEIMRING = shapely.box(467500, 5462500, 470500, 5465500)
FELDPARKPLATZ = shapely.Point(476385.7, 5476209.6).buffer(90)
# Ost-Stufe 2 endet an der Genauigkeitsgrenze E 508 750 / N 5 485 998 (wie ost2_grenze für Straßen);
# gilt nur östlich E 495 ab N 5452 (Stufe-2-Zeilen) -> bestehende Dateien (Bonfeld N 5450, Altgebiet) unverändert
GRENZE_E, GRENZE_N, GRENZE_N0 = 508750.0, 5485998.0, 5452000.0

# Lackfarben (RGB, Gewicht) – Atlasspalten 0..11
FARBEN = [((200, 202, 204), 14), ((150, 153, 157), 16), ((92, 95, 100), 14), ((24, 25, 27), 20), ((236, 236, 232), 14),
          ((28, 44, 84), 7), ((52, 84, 130), 3), ((140, 24, 26), 5), ((74, 20, 24), 2), ((34, 62, 44), 2),
          ((176, 150, 96), 1), ((198, 96, 28), 2)]
# Grundformen: Länge, Breite, Gürtellinie, Dachhöhe, Haube bis x (von vorn), Heck ab x (von hinten), Scheibenneigung v/h, Gewicht
FORMEN = {"klein": (3.95, 1.72, 0.92, 1.46, 0.95, 0.25, 0.55, 0.30, 22),
          "limo": (4.65, 1.80, 0.90, 1.42, 1.25, 0.95, 0.70, 0.75, 20),
          "kombi": (4.70, 1.82, 0.92, 1.47, 1.25, 0.20, 0.70, 0.35, 22),
          "suv": (4.50, 1.86, 1.05, 1.66, 1.15, 0.22, 0.55, 0.35, 26),
          "transporter": (5.10, 1.96, 1.10, 2.00, 0.75, 0.05, 0.45, 0.08, 10)}
# Atlas 1024²: 60 Seitenstreifen (Form × Farbe, je 512×32: links 16 px reiner Lack, dann die Fahrzeugseite mit
# Türfugen, Griffen, Schweller, Radhäusern), darunter ab Zeile 960 die festen Felder
AT = 1024
FELD = {"glas": (0, 960, 128, 1024), "seite2": (128, 960, 384, 1024), "seite3": (384, 960, 640, 1024),
        "reifen": (640, 960, 704, 1024), "licht_v": (704, 960, 768, 992), "licht_h": (704, 992, 768, 1024),
        "dunkel": (768, 960, 800, 992), "grill": (800, 960, 864, 992)}
Z_LO, BODEN_FREI = 0.15, 0.22
LACK_UV = (8 / 512, 0.30)          # Streifen-lokal: Punkt im reinen Lackfeld


def _uv(name, a=0.0, b=0.0):
    x0, y0, x1, y1 = FELD[name]
    return (x0 + 2 + a * (x1 - x0 - 4)) / AT, (y0 + 2 + b * (y1 - y0 - 4)) / AT


def _streifen_uv(uv, form_i, farbe):
    """Streifen-lokale UV (0..1) -> Atlas."""
    k = form_i * len(FARBEN) + farbe
    return np.column_stack([((k % 2) * 512 + uv[:, 0] * 512) / AT, ((k // 2) * 32 + 1.0 + uv[:, 1] * 30.0) / AT])


def _masse(form):
    L, B, gz, dz, xh, xk, nv, nh, _ = FORMEN[form]
    rr = 0.36 if form in ("suv", "transporter") else 0.31
    xv, xr = L / 2, -L / 2
    xaf = xv - (0.95 if form == "transporter" else 0.82)
    xar = xr + (1.05 if form == "transporter" else 0.85 if form == "limo" else 0.78)
    return dict(L=L, hb=B / 2, gz=gz, dz=dz, xv=xv, xr=xr, xw=xv - xh, xq=xr + xk, nv=nv, nh=nh, rr=rr, xaf=xaf, xar=xar)


def _streifen(form, c):
    """Seitenansicht der Karosserie unterhalb der Scheiben, 512×32 px."""
    m = _masse(form)
    S = np.empty((32, 512, 3), np.float32)
    S[:] = c
    X = m["xr"] + (np.arange(512) - 16 + 0.5) / 496 * m["L"]          # m je Spalte
    Z = m["gz"] - (np.arange(32) + 0.5) / 32 * (m["gz"] - Z_LO)       # m je Zeile
    S *= np.linspace(1.07, 0.90, 32)[:, None, None]                    # oben heller (Himmel), unten dunkler
    falz = int(np.argmin(np.abs(Z - (m["gz"] - 0.15))))
    S[falz] *= 0.78; S[max(falz - 1, 0)] *= 1.10                       # Sicke unter der Gürtellinie
    sill = 0.36 if form == "suv" else 0.30
    S[Z < sill] = (30, 30, 32)                                         # Schweller
    rr, xaf, xar = m["rr"], m["xaf"], m["xar"]
    if form == "klein":
        fugen = [xaf - rr - 0.14, xaf - rr - 0.14 - 1.20]
    elif form == "transporter":
        fugen = [xaf - rr - 0.10, xaf - rr - 1.20, xaf - rr - 2.55]
    else:
        f1, f3 = xaf - rr - 0.14, xar + rr + 0.04
        fugen = [f1, (f1 + f3) / 2 - 0.05, f3]
    gz_row = int(np.argmin(np.abs(Z - (m["gz"] - 0.24))))
    for k, xf in enumerate(fugen):
        j = int(np.argmin(np.abs(X - xf)))
        S[:, j][Z >= sill] *= 0.50                                     # Türfuge
        if k:                                                          # Griff am hinteren Türrand
            S[gz_row:gz_row + 2, j + 8:j + 22] = np.minimum(S[gz_row:gz_row + 2, j + 8:j + 22] * 0.45, 60)
    S[:, :16] = c                                                      # reiner Lack
    for xa in (xaf, xar):                                              # Radhaus
        mk = ((X[None, :] - xa) / (rr + 0.075)) ** 2 + ((Z[:, None] - rr) / (rr + 0.075)) ** 2 < 1
        mk[:, :16] = False
        S[mk] = (15, 15, 17)
    return S


def atlas():
    from dds import dds_bc1
    from PIL import Image
    A = np.full((AT, AT, 3), 30, np.float32)
    for fi, form in enumerate(FORMEN):
        for ci, (c, _) in enumerate(FARBEN):
            k = fi * len(FARBEN) + ci
            A[(k // 2) * 32:(k // 2) * 32 + 32, (k % 2) * 512:(k % 2) * 512 + 512] = _streifen(form, c)

    def glas(name, pfosten=()):
        x0, y0, x1, y1 = FELD[name]
        h, w = y1 - y0, x1 - x0
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        g = np.stack([30 + yy * 0.25, 38 + yy * 0.32, 50 + yy * 0.42], -1)
        band = np.clip(1 - np.abs((xx / w - 0.35) + (yy / h - 0.5) * 0.5) * 5, 0, 1)   # schräger Himmelsreflex
        g += band[..., None] * np.array([22, 27, 34])
        g[:4] = g[-4:] = (12, 12, 14); g[:, :5] = g[:, -5:] = (12, 12, 14)            # Dichtung/Rahmen
        for f in pfosten:
            g[:, int(f * w) - 6:int(f * w) + 6] = (12, 12, 14)
        A[y0:y1, x0:x1] = g
    glas("glas"); glas("seite2", (0.52,)); glas("seite3", (0.40, 0.74))
    x0, y0, x1, y1 = FELD["reifen"]                      # Rad: Reifen, Felge mit fünf Speichen, Nabe
    gy, gx = np.mgrid[0:64, 0:64]
    d, w = np.hypot(gx - 31.5, gy - 31.5), np.arctan2(gy - 31.5, gx - 31.5)
    rad = np.full((64, 64, 3), 17.0)
    rad[d < 22] = (58, 60, 64)                           # Felgenbett dunkel
    rad[(d < 21) & (np.abs(((w * 5 / (2 * np.pi)) % 1) - 0.5) < 0.19)] = (176, 178, 182)   # Speichen
    rad[(d < 22) & (d > 19.5)] = (168, 170, 174)         # Felgenhorn
    rad[d < 6] = (150, 152, 156)
    rad[d < 2.5] = (60, 62, 66)
    A[y0:y1, x0:x1] = rad
    for name, c0, c1 in (("licht_v", (236, 238, 232), (150, 156, 160)), ("licht_h", (176, 20, 18), (96, 10, 10))):
        x0, y0, x1, y1 = FELD[name]
        A[y0:y1, x0:x1] = c1
        A[y0 + 4:y1 - 4, x0 + 5:x1 - 5] = c0
        if name == "licht_h":
            A[y1 - 11:y1 - 5, x0 + 8:x0 + 26] = (226, 226, 220)                          # Rückfahrlicht
        else:
            A[y0 + 8:y1 - 8, x0 + 10:x0 + 26] = (250, 250, 246)                          # Linse
    x0, y0, x1, y1 = FELD["dunkel"]
    A[y0:y1, x0:x1] = (17, 17, 19)
    x0, y0, x1, y1 = FELD["grill"]
    A[y0:y1, x0:x1] = (14, 14, 16)
    A[y0 + 3:y1:6, x0:x1] = (52, 53, 56)                 # Lamellen
    return dds_bc1(Image.fromarray(np.clip(A, 0, 255).astype(np.uint8)))


# ---------------------------------------------------------------- Fahrzeugmodell (lokal: x vorn, y links, z oben)
def _modell(form):
    """-> (V (n,3), N (n,3), T (m,3), UV (n,2), art (n,) 0 = UV fest im Atlas, 1 = Streifen-lokal (Form × Farbe))."""
    m = _masse(form)
    L, hb, gz, dz, xv, xr, xw, xq, rr = (m[k] for k in ("L", "hb", "gz", "dz", "xv", "xr", "xw", "xq", "rr"))
    bo = BODEN_FREI
    V, T, UV, LK, GL = [], [], [], [], []

    def fl(P, uv, lack=0, glatt=True):
        o = len(V)
        V.extend(np.asarray(P, float)); UV.extend(uv); LK.extend([lack] * len(P)); GL.extend([glatt] * len(P))
        T.extend([(o, o + i, o + i + 1) for i in range(1, len(P) - 1)])

    def suv(x, z):                                           # Streifen-lokale UV der Fahrzeugseite
        return (16 + np.clip((x - xr) / L, 0, 1) * 496) / 512, float(np.clip((gz - z) / (gz - Z_LO), 0, 1))

    # Karosserie: Querschnitte (x, Breitenfaktor, Unterkante, Oberkante)
    zn = gz - {"klein": 0.20, "limo": 0.22, "kombi": 0.22, "suv": 0.17, "transporter": 0.10}[form]
    xs2 = xv - 0.45
    z2 = (zn - 0.02) + (gz - (zn - 0.02)) * ((xv - 0.10 - xs2) / max(xv - 0.10 - xw, 0.2)) + 0.025
    hz = {"klein": 0.03, "limo": 0.03, "kombi": 0.02, "suv": 0.02, "transporter": 0.0}[form]   # Heck fällt etwas ab
    S = [(xv, 0.80, 0.36, zn - 0.10), (xv - 0.10, 0.93, 0.27, zn - 0.02), (xs2, 0.985, bo, min(z2, gz)), (xw, 1.0, bo, gz),
         (xr + 0.48, 0.99, bo, gz - hz), (xr + 0.10, 0.94, 0.27, gz - hz - 0.04), (xr, 0.83, 0.38, gz - hz - 0.10)]

    def ring(x, f, zb, zt):
        mi = (zb + zt) / 2
        return [(x, f * hb * 0.94, zb), (x, f * hb, min(zb + 0.14, mi - 0.01)), (x, f * hb, max(zt - 0.12, mi + 0.01)),
                (x, f * hb * 0.88, zt)]
    R = [ring(*q) for q in S]
    for a, b in zip(R[:-1], R[1:]):
        for sg in (1, -1):
            for j in range(3):
                P = [a[j], b[j], b[j + 1], a[j + 1]]
                P = [(x, sg * y, z) for x, y, z in P]
                fl(P, [suv(x, z) for x, y, z in P], 1)
        P = [a[3], b[3], (b[3][0], -b[3][1], b[3][2]), (a[3][0], -a[3][1], a[3][2])]
        fl(P, [LACK_UV] * 4, 1)                              # Haube / Heckdeckel / (unter der Kabine verdeckt)
    for a in (R[0], R[-1]):                                  # Bug- und Heckfläche
        fl(a + [(x, -y, z) for x, y, z in a[::-1]], [LACK_UV] * 8, 1)
    # Leuchten und Lufteinlass, knapp vor der Fläche
    zb0, zt0 = S[0][2], S[0][3]
    zb1, zt1 = S[-1][2], S[-1][3]
    for sg in (1, -1):
        y0, y1 = sg * 0.30 * hb, sg * 0.74 * hb
        P = [(xv + 0.012, y0, zt0 - 0.13), (xv + 0.012, y1, zt0 - 0.13), (xv + 0.012, y1, zt0 - 0.02), (xv + 0.012, y0, zt0 - 0.02)]
        fl(P, [_uv("licht_v", 0, 1), _uv("licht_v", 1, 1), _uv("licht_v", 1, 0), _uv("licht_v", 0, 0)], glatt=False)
        y0, y1 = sg * 0.28 * hb, sg * 0.80 * hb
        P = [(xr - 0.012, y0, zt1 - 0.19), (xr - 0.012, y1, zt1 - 0.19), (xr - 0.012, y1, zt1 - 0.04), (xr - 0.012, y0, zt1 - 0.04)]
        fl(P, [_uv("licht_h", 0, 1), _uv("licht_h", 1, 1), _uv("licht_h", 1, 0), _uv("licht_h", 0, 0)], glatt=False)
    P = [(xv + 0.012, -0.5 * hb, zb0 + 0.01), (xv + 0.012, 0.5 * hb, zb0 + 0.01), (xv + 0.012, 0.5 * hb, zb0 + 0.10),
         (xv + 0.012, -0.5 * hb, zb0 + 0.10)]
    fl(P, [_uv("grill", 0, 1), _uv("grill", 1, 1), _uv("grill", 1, 0), _uv("grill", 0, 0)], glatt=False)
    P = [(xr - 0.012, -0.6 * hb, zb1 + 0.01), (xr - 0.012, 0.6 * hb, zb1 + 0.01), (xr - 0.012, 0.6 * hb, zb1 + 0.09),
         (xr - 0.012, -0.6 * hb, zb1 + 0.09)]
    fl(P, [_uv("dunkel", .5, .5)] * 4, glatt=False)          # dunkle Schürze hinten
    # Kabine: unten Gürtellinie, Scheiben nach innen geneigt, Dachkante gerundet, Dach leicht gewölbt
    hk, hd = hb * 0.93, hb * 0.77
    zu, zo = gz - 0.04, dz - 0.05
    xd0, xd1 = xw - m["nv"], xq + m["nh"]
    u = [(xw, hk, zu), (xw, -hk, zu), (xq, -hk, zu), (xq, hk, zu)]                       # vl, vr, hr, hl
    o = [(xd0, hd, zo), (xd0, -hd, zo), (xd1, -hd, zo), (xd1, hd, zo)]
    d = [(xd0 - 0.08, hd - 0.08, dz), (xd0 - 0.08, -hd + 0.08, dz), (xd1 + 0.08, -hd + 0.08, dz), (xd1 + 0.08, hd - 0.08, dz)]
    q4 = lambda n: [_uv(n, 0, 1), _uv(n, 1, 1), _uv(n, 1, 0), _uv(n, 0, 0)]
    fl([u[0], u[1], o[1], o[0]], q4("glas"), glatt=False)                               # Windschutzscheibe
    if form == "transporter":
        fl([u[2], u[3], o[3], o[2]], [LACK_UV] * 4, 1)                                   # Hecktüren
    else:
        fl([u[2], u[3], o[3], o[2]], q4("glas"), glatt=False)
    seite = "seite3" if form in ("kombi", "suv") else "seite2"
    for vorn_u, hint_u, vorn_o, hint_o in ((u[0], u[3], o[0], o[3]), (u[1], u[2], o[1], o[2])):
        if form == "transporter":                            # nur die Fahrerhausscheibe, dahinter Blech
            a_ = 0.36
            mu = tuple(np.array(vorn_u) + a_ * (np.array(hint_u) - vorn_u))
            mo = tuple(np.array(vorn_o) + a_ * (np.array(hint_o) - vorn_o))
            fl([vorn_u, mu, mo, vorn_o], q4("glas"), glatt=False)
            fl([mu, hint_u, hint_o, mo], [LACK_UV] * 4, 1)
        else:
            fl([vorn_u, hint_u, hint_o, vorn_o], q4(seite), glatt=False)
    for i in range(4):                                       # Dachkante
        j = (i + 1) % 4
        fl([o[i], o[j], d[j], d[i]], [LACK_UV] * 4, 1)
    mv, mh = (d[0][0], 0.0, dz + 0.03), (d[3][0], 0.0, dz + 0.03)
    fl([d[0], mv, mh, d[3]], [LACK_UV] * 4, 1)
    fl([mv, d[1], d[2], mh], [LACK_UV] * 4, 1)
    # Räder: Zehneck-Scheibe außen, Lauffläche unten nach innen
    wk = np.radians(np.arange(0, 360, 36))
    for xa in (m["xaf"], m["xar"]):
        for sg in (1, -1):
            ya, yi = sg * (hb + 0.015), sg * (hb - 0.20)
            rg = [(xa + rr * np.cos(a), ya, rr + rr * np.sin(a)) for a in wk]
            ur = [_uv("reifen", 0.5 + 0.5 * np.cos(a), 0.5 - 0.5 * np.sin(a)) for a in wk]
            fl(rg, ur)
            for i in range(5, 10):                           # untere Hälfte (180°…360°)
                j = (i + 1) % 10
                P = [rg[i], rg[j], (rg[j][0], yi, rg[j][2]), (rg[i][0], yi, rg[i][2])]
                fl(P, [ur[i], ur[j], ur[j], ur[i]])            # Rand der Radtextur = Reifenschwarz
    V, T = np.array(V), np.array(T)
    LKa, GLa = np.array(LK, int), np.array(GL, bool)
    # Außenseite sicherstellen (Flächenmitte gegen Fahrzeugmitte; Räder gegen ihre Achse)
    fn = np.zeros((len(T), 3))
    for t in range(len(T)):
        a, b, c = V[T[t]]
        n = np.cross(b - a, c - a)
        mp = (a + b + c) / 3
        ref = np.array([0.0, 0.0, 0.75])
        if mp[2] < 2 * rr + 0.01 and abs(abs(mp[1]) - hb) < 0.22 and min(abs(mp[0] - m["xaf"]), abs(mp[0] - m["xar"])) < rr:
            xa = m["xaf"] if abs(mp[0] - m["xaf"]) < abs(mp[0] - m["xar"]) else m["xar"]
            ref = np.array([xa, np.sign(mp[1]) * (hb - 0.12), rr])
        if n @ (mp - ref) < 0:
            T[t] = T[t][::-1]
            n = -n
        fn[t] = n / max(np.linalg.norm(n), 1e-9)
    # weich schattieren: Normalen gleicher Punkte mitteln, wenn die Flächen < 60° zueinander stehen
    vn = np.zeros((len(V), 3))
    for t in range(len(T)):
        vn[T[t]] = fn[t]
    key = collections.defaultdict(list)
    for i in np.where(GLa)[0]:
        key[tuple(np.round(V[i], 3))].append(i)
    N = vn.copy()
    for idx in key.values():
        for i in idx:
            nn = sum(vn[j] for j in idx if vn[j] @ vn[i] > 0.5)
            N[i] = nn / max(np.linalg.norm(nn), 1e-9)
    UVa = np.array(UV, float)
    alle = np.round(np.column_stack([V, N, UVa, LKa]), 3)
    _, erst, inv = np.unique(alle, axis=0, return_index=True, return_inverse=True)
    return V[erst], N[erst], inv.ravel()[T], UVa[erst], LKa[erst]


# ---------------------------------------------------------------- Stellplätze
def _starts():
    """Startplätze aller Layouts (UTM) aus den installierten logic_*.kn5."""
    import kn5_read
    out = []
    for f in (AC_ROOT / "content" / "tracks" / TRACK_NAME).glob("logic_*.kn5"):
        for name, m in kn5_read.read(f)[3]:
            if name.startswith(("AC_PIT", "AC_START", "AC_HOTLAP")):
                out.append((m[3][0] + ORIGIN_E, ORIGIN_N - m[3][2]))
    return np.unique(np.round(np.array(out), 1), axis=0)


def _rahmen(p, t, laenge=4.5, breite=1.85):
    q = np.array([-t[1], t[0]])
    return shapely.Polygon([p + t * a * laenge / 2 + q * b * breite / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def stellplaetze(poly, gassen):
    """-> [(Mitte xy, Richtung t (Fahrzeuglängsachse))] aller möglichen Stellplätze einer Parkfläche."""
    out = []
    innen = poly.buffer(0.4)
    if gassen:
        for ln in gassen:
            teil = ln.intersection(poly.buffer(1.0))
            for g in getattr(teil, "geoms", [teil]):
                if g.geom_type != "LineString" or g.length < 5:
                    continue
                for s in np.arange(STELL_B / 2 + 0.8, g.length - 0.8, STELL_B):
                    a, b = np.array(g.interpolate(max(s - 0.5, 0)).coords[0]), np.array(g.interpolate(s + 0.5).coords[0])
                    t = (b - a) / max(np.linalg.norm(b - a), 1e-9)
                    q = np.array([-t[1], t[0]])
                    p0 = np.array(g.interpolate(s).coords[0])
                    for sg in (1, -1):
                        out.append((p0 + q * sg * (GASSE_HALB + STELL_T / 2), q * sg))
        return out, innen
    rect = np.array(poly.minimum_rotated_rectangle.exterior.coords)[:4]
    e1, e2 = rect[1] - rect[0], rect[2] - rect[1]
    if np.linalg.norm(e1) < np.linalg.norm(e2):
        rect = np.roll(rect, -1, axis=0)
        e1, e2 = rect[1] - rect[0], rect[2] - rect[1]
    Lg, Bq = np.linalg.norm(e1), np.linalg.norm(e2)
    if Lg < 4.5 or Bq < 1.9:
        return out, innen
    ax, qu = e1 / Lg, e2 / Bq
    if Bq < 3.4:                                             # Längsparken
        for s in np.arange(3.0, Lg - 2.5, 5.8):
            out.append((rect[0] + ax * s + qu * Bq / 2, ax))
    elif Bq < 7.5:                                           # eine Querreihe
        for s in np.arange(STELL_B / 2 + 0.3, Lg - 1.0, STELL_B):
            out.append((rect[0] + ax * s + qu * Bq / 2, qu))
    else:                                                    # Reihe, Gasse 6 m, Doppelreihe, Gasse …
        v, k = STELL_T / 2 + 0.3, 0
        while v + STELL_T / 2 < Bq:
            for s in np.arange(STELL_B / 2 + 0.5, Lg - 1.0, STELL_B):
                out.append((rect[0] + ax * s + qu * v, qu))
            v += STELL_T if k % 2 else STELL_T + 6.0
            k += 1
    return out, innen


def sammeln():
    """-> [(xy, t, Form, Farbe)] aller parkenden Autos."""
    from roads import load_roads
    A = pickle.load(open(OSM_DIR / "areas.pkl", "rb"))
    roads = load_roads()
    fahr = [r["line"].buffer(r["w"] / 2 + 0.4) for r in roads if not r["tunnel"]]
    ftree = shapely.STRtree(fahr)
    ltree = shapely.STRtree([r["line"] for r in roads])
    gassen = [shapely.LineString(np.asarray(s["xy"])[:, :2]) for s in A["service"] if len(s["xy"]) >= 2]
    gtree = shapely.STRtree(gassen)
    starts = _starts()
    stree = shapely.STRtree(shapely.points(starts)) if len(starts) else None
    print(f"{len(A['parking'])} Parkflächen, {len(gassen)} Gassen/Zufahrten, {len(starts)} Startplätze")
    formen, fw = list(FORMEN), np.array([FORMEN[f][8] for f in FORMEN], float)
    cw = np.array([w for _, w in FARBEN], float)
    autos, zaehl = [], collections.Counter()
    for r in A["parking"]:
        if r.get("covered") == "yes" or str(r.get("layer", "")).startswith("-"):
            continue
        g = shapely.from_wkb(r["wkb"])
        for poly in getattr(g, "geoms", [g]):
            if poly.geom_type != "Polygon" or poly.area < 12 or poly.intersects(HOCKENHEIMRING) \
                    or poly.intersects(FELDPARKPLATZ):
                continue
            if not len(ltree.query(poly, predicate="dwithin", distance=LOD - 20)):
                zaehl["Parkfläche außer Sichtweite jeder Straße"] += 1
                continue
            rng = np.random.default_rng(abs(int(r["id"])) % (2 ** 32) + int(poly.area))
            gi = [i for i in gtree.query(poly, predicate="intersects")
                  if gassen[i].intersection(poly).length > 6]
            kand, innen = stellplaetze(poly, [gassen[i] for i in gi])
            if not kand:
                continue
            sperre = [gassen[i].buffer(GASSE_HALB - 0.4) for i in gtree.query(poly.buffer(8), predicate="intersects")]
            sperre += [fahr[i] for i in ftree.query(poly.buffer(3), predicate="intersects")]
            sp = shapely.union_all(sperre) if sperre else None
            fuell = rng.uniform(*FUELLUNG)
            gesetzt = []
            for p, t in kand:
                zaehl["Stellplätze"] += 1
                if rng.random() > fuell:
                    continue
                form = formen[rng.choice(len(formen), p=fw / fw.sum())]
                Lf, Bf = FORMEN[form][0], FORMEN[form][1]
                p = p + t * rng.uniform(-0.25, 0.25)
                tt = t * (1 if rng.random() < 0.7 else -1)
                w = rng.normal(0, 0.035)                      # nicht alle exakt gerade
                tt = np.array([tt[0] * np.cos(w) - tt[1] * np.sin(w), tt[0] * np.sin(w) + tt[1] * np.cos(w)])
                R = _rahmen(p, tt, Lf + 0.2, Bf + 0.35)
                if not innen.contains(R) or (sp is not None and sp.intersects(R)):
                    continue
                if any(R.intersects(o) for o in gesetzt[-60:]) or any(R.intersects(o) for o in gesetzt[:-60] if o.distance(R) < 0.01):
                    continue
                if p[0] >= 495000.0 and p[1] >= GRENZE_N0 and (p[0] > GRENZE_E - 3.0 or p[1] > GRENZE_N - 3.0):   # Ost-Stufe 2
                    zaehl["östlich/nördlich der Genauigkeitsgrenze"] += 1                     # (ost2_grenze.py)
                    continue
                if not len(ltree.query(shapely.Point(p), predicate="dwithin", distance=NAH_STRASSE)):
                    zaehl["Auto weiter als 140 m von jeder Straße"] += 1
                    continue
                if stree is not None and len(stree.query(R, predicate="dwithin", distance=START_FREI)):
                    zaehl["Startplatz frei gehalten"] += 1
                    continue
                gesetzt.append(R)
                autos.append((p, tt, form, int(rng.choice(len(FARBEN), p=cw / cw.sum()))))
                zaehl[form] += 1
            zaehl["Parkflächen mit Autos"] += bool(gesetzt)
    return autos, zaehl


def build():
    import gehweg_dz
    from geo import sample
    from kn5 import KN5
    autos, zaehl = sammeln()
    M = {f: _modell(f) for f in FORMEN}
    FORM_I = {f: i for i, f in enumerate(FORMEN)}
    # Höhe an den vier Radpunkten -> Ebene je Auto
    n = len(autos)
    P = np.array([a[0] for a in autos]); Tt = np.array([a[1] for a in autos])
    Q = np.column_stack([-Tt[:, 1], Tt[:, 0]])
    ecken = np.stack([P + Tt * a * 1.4 + Q * b * 0.75 for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))], 1)   # (n,4,2)
    Z = np.asarray(sample(ecken[:, :, 0].ravel(), ecken[:, :, 1].ravel(), nan=True), float) \
        + gehweg_dz.lookup(ecken[:, :, 0].ravel(), ecken[:, :, 1].ravel())
    Z = Z.reshape(n, 4)
    je = collections.defaultdict(Netz)
    for i, (p, t, form, farbe) in enumerate(autos):
        z = Z[i]
        if not np.all(np.isfinite(z)) or np.ptp(z) > 0.6:     # Böschung/Geländekante: kein Auto
            zaehl["Gelände zu schief/unbekannt"] += 1
            zaehl[form] -= 1
            continue
        V, N, T, UV, LK = M[form]
        q = Q[i]
        z0 = z.mean()
        sx = ((z[0] + z[1]) - (z[2] + z[3])) / 2 / 2.8        # Steigung längs
        sy = ((z[0] + z[2]) - (z[1] + z[3])) / 2 / 1.5        # Steigung quer
        X = p[0] + V[:, 0] * t[0] + V[:, 1] * q[0]
        Y = p[1] + V[:, 0] * t[1] + V[:, 1] * q[1]
        Zv = z0 + V[:, 2] + V[:, 0] * sx + V[:, 1] * sy + 0.01
        Nw = np.column_stack([N[:, 0] * t[0] + N[:, 1] * q[0], N[:, 0] * t[1] + N[:, 1] * q[1], N[:, 2]])
        uv = UV.copy()
        st = LK == 1
        uv[st] = _streifen_uv(UV[st], FORM_I[form], farbe)
        je[block(p[0], p[1])].add(_ac(X, Y, Zv), np.column_stack([Nw[:, 0], Nw[:, 2], -Nw[:, 1]]), T, uv)
    AUSGABE.mkdir(parents=True, exist_ok=True)
    for alt in AUSGABE.glob("parkautos_*.kn5"):
        alt.unlink()                                          # nur eigene Ausgabe, wird neu geschrieben
    tex, ntri = atlas(), 0
    for (be, bn), netz in sorted(je.items()):
        k = KN5(f"parkautos_{be}_{bn}")
        k.add_texture("pa_atlas.dds", tex)
        k.add_material("pa_auto", "ksPerPixel", {"ksAmbient": 0.36, "ksDiffuse": 0.4, "ksSpecular": 0.35,
                                                  "ksSpecularEXP": 60.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                       {"txDiffuse": "pa_atlas.dds"})
        V, N, T, UV = netz.mesh()
        k.add_mesh("pa_auto", V, T, "pa_auto", normals=N, uv=UV, cast_shadows=True, lod_out=LOD, group="pa_auto")
        ntri += len(T)
        k.flush_groups(cell=ZELLE)
        k.write(AUSGABE / f"parkautos_{be}_{bn}.kn5")
    for k_, v in zaehl.most_common():
        print(f"  {k_:28s} {v:,}")
    print(f"-> {AUSGABE} ({len(je)} Blöcke, {ntri:,} Dreiecke)")


if __name__ == "__main__":
    build()
