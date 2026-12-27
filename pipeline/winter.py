"""Seit Version 1.5 nicht mehr Teil der Karte. make_track.py ruft keine Funktion hier auf; bodenbelag.py
und paket11_felder.py nutzen weiter _hoehen, _adj und BODEN.

Winterbild der Karte, automatisch nach
Datum. Nichts wird doppelt gebaut: CSP kennt je Material den Regler seasonWinter (weißt Grün/Helles ein) und
seasonAutumn (färbt Laub braun-gelb); die Bedingung HD_WINTER hängt am Datum der Sitzung (YEAR_PROGRESS, Dez–Feb).
Abstufung nach Höhe wie auf dem Foto: im Tal kahl-graue Bäume und leichter Reif, oben Raureif.
  - Bäume: Materialien je Höhenstufe und Art (trees.mat_name / trees.aufteilen, STUFEN_M)
  - Boden: Luftbild-Materialien terrain_E_N (1 km) und far_E_N (2 km) nach mittlerer Geländehöhe in Klassen
  - Fahrbahn, Gehwege, Gebäude bleiben unverändert (kein Schnee auf der Straße, Grip wie immer)
Eichung im Spiel (8.12., Januar-Datum über __CM_DATE): Boden 0,15 = nichts, 0,24 leichter Reif, 0,31 deutlich,
0,40 geschlossene Schneedecke. Bäume 0,3 blassgrün, 0,34 + Herbst braun-kahl (Tal), 0,5 + Herbst grau bereift, 1,0 Raureif.
ksAlphaRef NICHT anfassen: make_track setzt für die Bäume den CSP-Sonderwert -193.
    python winter.py            -> Klassen zählen, Abschnitt nach build/winter_ext.ini (zum Ansehen)
"""
import pickle

import numpy as np

import trees
from config import BUILD, E_MAX, E_MIN, N_MAX, N_MIN, tiles_2km

# YEAR_PROGRESS kennt CSP nur, wenn das Datum ausdrücklich vorgegeben ist
# (race.ini __CM_DATE); ohne Vorgabe blieb am 8.12. Sommer, obwohl CSP intern mit dem echten Datum rechnet. Deshalb liest
# ein Streckenskript den Kalendertag (ac.getSim().dayOfYear – echtes Datum, Vorgabe aus CM oder vom Server) und füttert
# den eigenen Bedingungseingang HD_WINTER_IN (ac.setTrackCondition). Winter 1.12. (Tag 335) bis 1.3. (Tag 60), je 7 Tage
# Übergang.
LUA = """-- Wintermodus nach Datum - erzeugt von pipeline/winter.py (nicht von Hand aendern)
local warte, alt = 0, -1
local function winter(d)
  if d >= 335 or d <= 60 then return 1 end
  if d > 328 then return (d - 328) / 7 end
  if d < 67 then return (67 - d) / 7 end
  return 0
end
function script.update(dt)
  warte = warte - dt
  if warte > 0 then return end
  warte = 5
  local d = ac.getSim().dayOfYear
  local w = winter(d)
  if w ~= alt then                                  -- nur bei Aenderung setzen (Verdacht: 5-s-Haenger)
    ac.setTrackCondition('HD_WINTER_IN', w)
    alt = w
    ac.log('winter.lua: Tag ' .. d .. ' -> Winter ' .. w)
  end
end
"""
# Bäume je Höhenstufe (trees.STUFEN_M: <200, <260, <320, darüber): (seasonWinter, seasonAutumn, ksAmbient)
LAUB = [(0.34, 1.0, 0.22), (0.52, 1.0, 0.30), (0.85, 0.5, 0.38), (1.00, 0.0, 0.45)]
NADEL = [0.20, 0.40, 0.70, 1.00]                      # nur seasonWinter – Nadelbäume bleiben unten dunkelgrün
# Boden: mittlere Höhe der Kachel -> seasonWinter
BODEN_M = (200.0, 260.0, 320.0)
BODEN = [0.23, 0.27, 0.31, 0.35]
CACHE = BUILD / "winter_hoehen.pkl"


def _hoehen():
    """{(ke, kn): mittlere Höhe m ü. NN} aller 1-km-Kacheln der Karte (einmal berechnet, dann aus dem Cache)."""
    kacheln = sorted({(e + de, n + dn) for e, n in tiles_2km() for de in (0, 1) for dn in (0, 1)})
    if CACHE.exists():
        d = pickle.load(open(CACHE, "rb"))
        if set(d) == set(kacheln):
            return d
    import geo
    g = np.arange(50.0, 1000.0, 100.0)
    gx, gy = np.meshgrid(g, g)
    d = {}
    for ke, kn in kacheln:
        z = geo.sample(ke * 1000 + gx.ravel(), kn * 1000 + gy.ravel())
        d[(ke, kn)] = float(np.nanmean(z)) if np.isfinite(z).any() else 110.0
    pickle.dump(d, open(CACHE, "wb"))
    return d


def klassen():
    """-> [Liste der Materialnamen je Bodenklasse] für terrain_* und far_*."""
    h = _hoehen()
    out = [[] for _ in BODEN]
    for (ke, kn), z in sorted(h.items()):
        out[int(np.searchsorted(BODEN_M, z))].append(f"terrain_{ke}_{kn}")
    for e, n in sorted(set(tiles_2km())):
        zs = [h[k] for k in ((e, n), (e + 1, n), (e, n + 1), (e + 1, n + 1)) if k in h]
        out[int(np.searchsorted(BODEN_M, float(np.mean(zs))))].append(f"far_{e}_{n}")
    return out


def _adj(mats, werte, was):
    keys = "".join(f"KEY_{i} = {k}\nVALUE_{i} = {v:g}\nVALUE_{i}_OFF = {o}\n" for i, (k, v, o) in enumerate(werte))
    return f"\n[MATERIAL_ADJUSTMENT_...]\n; Winter: {was}\nMATERIALS = {', '.join(mats)}\n{keys}CONDITION = HD_WINTER\n"


def ext_config(ext=None):
    """Abschnitt für ext_config.ini; ext = Ordner extension der Strecke -> winter.lua wird dort geschrieben."""
    if ext is not None:
        (ext / "winter.lua").write_text(LUA, encoding="utf-8")
    cfg = ("\n; Wintermodus (winter.py) – Dezember bis Februar nach dem Kalendertag (winter.lua)\n"
           "[CONDITION_...]\nNAME = HD_WINTER\nINPUT = HD_WINTER_IN\nLUT = (|0=0|1=1|)\nLAG = 0\n"
           "\n[SCRIPT_...]\nACTIVE = 1\nSCRIPT = winter.lua\n")
    for s, (w, a, amb) in enumerate(LAUB):
        cfg += _adj([trees.mat_name(s, False)], [("seasonWinter", w, 0), ("seasonAutumn", a, 0), ("ksAmbient", amb, "ORIGINAL")],
                    f"Laubbäume Stufe {s}")
    for s, w in enumerate(NADEL):
        cfg += _adj([trees.mat_name(s, True)], [("seasonWinter", w, 0)], f"Nadelbäume Stufe {s}")
    for s, (namen, w) in enumerate(zip(klassen(), BODEN)):
        for i in range(0, len(namen), 80):                  # lange Listen in Portionen
            cfg += _adj(namen[i:i + 80], [("seasonWinter", w, 0)], f"Boden Klasse {s}")
    import nordschleife                                          # Nordschleife (liegt durchweg über 320 m echt)
    if nordschleife.aktiv():
        for m, w in nordschleife.WINTER.items():
            cfg += _adj([m], [("seasonWinter", w, 0)], "Nordschleife")
    return cfg


if __name__ == "__main__":
    for s, n in enumerate(klassen()):
        print(f"Bodenklasse {s} (seasonWinter {BODEN[s]}): {len(n)} Materialien")
    c = ext_config()
    (BUILD / "winter_ext.ini").write_text(c, encoding="utf-8")
    print(len(c), "Zeichen ->", BUILD / "winter_ext.ini")
