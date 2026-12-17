"""Gemeinsame Einstellungen für die Heidelberg-Karte."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"          # heruntergeladene Zips (LoD2 bleibt hier liegen)
DGM_DIR = DATA / "dgm"      # 1-km-Kacheln, float32 1 m Raster (.npy), Zeile 0 = Norden
DOP_DIR = DATA / "dop"      # 1-km-Kacheln, JPG 0,5 m/px (2000x2000), Zeile 0 = Norden
LOD2_DIR = RAW / "lod2"
OSM_DIR = DATA / "osm"
BUILD = ROOT / "build"

# Gebiet in UTM32 (EPSG:25832), km. LGL-2-km-Raster: Ost ungerade, Nord gerade.
E_MIN, E_MAX = 457, 495
N_MIN, N_MAX = 5452, 5486

# Ursprung der AC-Welt, Meter. FEST (= Mitte des ursprünglichen Rechtecks 457-495 / 5452-5486): Alle gebauten KN5,
# KI-Splines, Teleports und Spawns hängen daran. Bei Gebietserweiterungen NICHT aus den Grenzen neu berechnen.
ORIGIN_E = 476000.0
ORIGIN_N = 5469000.0

# Erweiterungen außerhalb des Rechtecks:
# 2-km-Blöcke (Ost ungerade, Nord gerade) wie im LGL-Raster. Korridor A 6 folgt, sobald die Daten da sind.
EXTRA_BLOCKS = [(505, 5450), (507, 5450),       # Bonfeld (Bad Rappenau)
                # A-6-Korridor Sinsheim - Bad Rappenau (Route verlässt das Rechteck bei E 495033 N 5452571)
                (495, 5450), (497, 5450), (499, 5450), (501, 5450), (503, 5450), (495, 5452), (497, 5452), (499, 5452)]
# Nord-Erweiterung B 3 / A 5 Weinheim - Laudenbach.
# Bis 18:15 nur mit der Umgebungsvariable AC_NORD=1 wirksam (Vorbereitung); seitdem fester Teil der Karte.
NORD_BLOCKS = [(473, 5486), (475, 5486),                             # Lützelsachsen, A 5
               (471, 5488), (473, 5488), (475, 5488), (477, 5488),   # Weinheimer Kreuz, Weinheim, Burgen
               (473, 5490), (475, 5490), (477, 5490),                # Weinheim Nord, B 38 mit Saukopftunnel (Ostportal)
               (473, 5492), (475, 5492),                             # Sulzbach, Hemsbach, AS Hemsbach
               (473, 5494), (475, 5494),                             # Laudenbach
               (473, 5496)]                                          # B 3 / K 4229 bis zur Landesgrenze
NORD_ACTIVE = True          # freigeschaltet 1.12.2026 18:15
EXTRA_BLOCKS = EXTRA_BLOCKS + NORD_BLOCKS
# Ost-Erweiterung Neckartal / Eberbach / badischer Odenwald.
# VORBEREITUNG: zählt NUR mit der Umgebungsvariable AC_OST=1 (wie damals AC_NORD). Ohne sie ist config für alle
# anderen Läufe unverändert (tiles_2km, tiles_1km, tile_exists, in_map, extra_boxes). Letzte Spalte E 507
# (Genauigkeitsgrenze x <= 32768 m = E 508768). Übersicht build/ost/uebersicht.png, Skripte ost_*.py.
OST_BLOCKS = [(497, 5482),                                                       # B 45 bis zur Landesgrenze
              (497, 5480), (499, 5480), (501, 5480), (503, 5480), (503, 5482),   # L 2311 Ittertal, Gaimühle
              (495, 5478), (497, 5478), (499, 5478), (501, 5478), (503, 5478), (505, 5478),  # Eberbach, L 524, Katzenbuckel, Waldbrunn
              (495, 5476), (497, 5476), (499, 5476), (501, 5476), (503, 5476), (505, 5476),  # B 37 ab Hirschhorn, Pleutersbach, Rockenau, Dielbach
              (495, 5474), (497, 5474), (499, 5474), (501, 5474), (503, 5474), (505, 5474),  # L 595 Moosbrunn, Allemühl, Schollbrunn
              (495, 5472), (497, 5472), (499, 5472), (501, 5472), (503, 5472), (505, 5472),  # Krösselbach, Zwingenberg, L 634
              (497, 5470), (499, 5470), (501, 5470), (503, 5470), (505, 5470)]   # Schwanheim, L 590, Neckargerach, Guttenbach
# Stufe 2 (nur Liste, noch nicht vorbereitet): übrige Blöcke E 495–507 / N 5452–5484
OST_STUFE2 = [(e, n) for n in range(5452, 5486, 2) for e in range(495, 509, 2)
              if (e, n) not in OST_BLOCKS and (e, n) not in EXTRA_BLOCKS]
import os as _os  # noqa: E402
OST_ACTIVE = True
EXTRA_BLOCKS = EXTRA_BLOCKS + OST_BLOCKS
# Ost Stufe 2 (81 Blöcke)
OST2_ACTIVE = True
if OST2_ACTIVE:
    EXTRA_BLOCKS = EXTRA_BLOCKS + OST_STUFE2
# Genauigkeitsgrenze der AC-Welt (float32): |x|, |z| <= 32768 m um ORIGIN -> E 443232–508768, N 5436232–5501768
PRAEZ_E_MAX = ORIGIN_E + 32768.0
# False = Erweiterung wird gebaut/geprüft, ist aber noch NICHT Teil der installierten Strecke (make_track, Bäume,
# Fernkacheln lassen sie aus). Erst auf True stellen, wenn alle EXTRA_BLOCKS in build/kn5 liegen und geprüft sind.
EXTRA_ACTIVE = True

TRACK_NAME = "heidelberg_rhein_neckar"
# Rechnerabhängige Pfade stehen in config_local.py (Vorlage: config_local.example.py), nicht im Repository.
try:
    from config_local import AC_ROOT, BLENDER
except ImportError:
    AC_ROOT = Path(r"C:\Program Files (x86)\Steam\steamapps\common\assettocorsa")
    BLENDER = Path(r"C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe")
AC_ROOT, BLENDER = Path(AC_ROOT), Path(BLENDER)


def tiles_2km(extra=None):
    for e in range(E_MIN, E_MAX, 2):
        for n in range(N_MIN, N_MAX, 2):
            yield e, n
    if EXTRA_ACTIVE if extra is None else extra:
        yield from EXTRA_BLOCKS


def tiles_1km(extra=None):
    for e in range(E_MIN, E_MAX):
        for n in range(N_MIN, N_MAX):
            yield e, n
    if EXTRA_ACTIVE if extra is None else extra:
        for e, n in EXTRA_BLOCKS:
            for de in (0, 1):
                for dn in (0, 1):
                    yield e + de, n + dn


def tile_exists(ke, kn):
    """1-km-Kachel gehört zum Kartengebiet (Rechteck oder Erweiterung)."""
    if E_MIN <= ke < E_MAX and N_MIN <= kn < N_MAX:
        return True
    return any(e <= ke < e + 2 and n <= kn < n + 2 for e, n in EXTRA_BLOCKS)


def extra_boxes(margin=0.0):
    """Rechtecke (x0, y0, x1, y1) in m der Erweiterungsblöcke."""
    return [(e * 1000 - margin, n * 1000 - margin, e * 1000 + 2000 + margin, n * 1000 + 2000 + margin)
            for e, n in EXTRA_BLOCKS]


def in_map(x, y, margin=0.0, extra=None):
    """bool je Punkt: innerhalb des Kartengebiets (Rechteck oder Erweiterungsblock), margin m nach innen vom
    AUSSENRAND (Nähte zwischen Rechteck und Erweiterung bzw. zwischen Erweiterungsblöcken zählen nicht als Rand).
    extra=None -> Erweiterung nur, wenn EXTRA_ACTIVE."""
    import numpy as np
    x, y = np.asarray(x, float), np.asarray(y, float)
    use = EXTRA_ACTIVE if extra is None else extra

    def raw(px, py):
        m = (px >= E_MIN * 1000) & (px <= E_MAX * 1000) & (py >= N_MIN * 1000) & (py <= N_MAX * 1000)
        if use:
            for x0, y0, x1, y1 in extra_boxes():
                m |= (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)
        return m
    m = raw(x, y)
    if margin > 0:
        for dx, dy in ((margin, 0), (-margin, 0), (0, margin), (0, -margin)):
            m &= raw(x + dx, y + dy)
    return m


def map_bounds_km():
    """(e0, e1, n0, n1) in km: Rahmen um das ganze aktive Kartengebiet (für Kartenbilder)."""
    t = list(tiles_1km())
    return min(e for e, _ in t), max(e for e, _ in t) + 1, min(n for _, n in t), max(n for _, n in t) + 1
