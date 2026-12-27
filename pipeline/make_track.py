"""Baut den AC-Track-Ordner aus build/kn5 und installiert ihn nach content/tracks."""
import json
import shutil
import hd_export

if __name__ == "__main__":
    hd_export.stage_cli()

import config
import hd_zusatz
import hd_abschluss

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from build import BASE_H, to_ac
from config import AC_ROOT, BUILD, DOP_DIR, E_MAX, E_MIN, N_MAX, N_MIN, ORIGIN_E, ORIGIN_N, TRACK_NAME
from geo import Field
from kn5 import KN5, translation
from roads import load_roads
import shapely
import landmarks
import teleports
from config import tiles_2km

N_PITS = 100          # 100 Plätze, damit genug KI-Plätze im Server möglich sind

# Kein KEY=WALL hier: 1WALL-Netze sind in AC eingebaute Kollisionswände. Als Oberfläche definiert, verhielten
# sie sich wie Boden (nur Reifen-Kontakt) und das Auto fuhr durch Leitplanken.
SURFACES = """
[SURFACE_0]
KEY=ROAD
FRICTION=0.99
DAMPING=0
WAV=
WAV_PITCH=0
FF_EFFECT=NULL
DIRT_ADDITIVE=0
IS_VALID_TRACK=1
BLACK_FLAG_TIME=0
SIN_HEIGHT=0
SIN_LENGTH=0
IS_PITLANE=0
VIBRATION_GAIN=0
VIBRATION_LENGTH=0

[SURFACE_1]
KEY=GRASS
FRICTION=0.85
DAMPING=0.01
WAV=grass.wav
WAV_PITCH=0
FF_EFFECT=NULL
DIRT_ADDITIVE=1
IS_VALID_TRACK=1
BLACK_FLAG_TIME=0
SIN_HEIGHT=0.006
SIN_LENGTH=1.6
IS_PITLANE=0
VIBRATION_GAIN=0.06
VIBRATION_LENGTH=1.2

[SURFACE_2]
KEY=PIT
FRICTION=0.99
DAMPING=0
WAV=
WAV_PITCH=0
FF_EFFECT=NULL
DIRT_ADDITIVE=0
IS_VALID_TRACK=1
BLACK_FLAG_TIME=0
SIN_HEIGHT=0
SIN_LENGTH=0
IS_PITLANE=1
VIBRATION_GAIN=0
VIBRATION_LENGTH=0

[SURFACE_3]
KEY=DIRT
FRICTION=0.88
DAMPING=0
WAV=
WAV_PITCH=0
FF_EFFECT=NULL
DIRT_ADDITIVE=0.5
IS_VALID_TRACK=1
BLACK_FLAG_TIME=0
SIN_HEIGHT=0.004
SIN_LENGTH=2.0
IS_PITLANE=0
VIBRATION_GAIN=0.04
VIBRATION_LENGTH=1.5

[SURFACE_4]
KEY=SAND
FRICTION=0.75
DAMPING=0.12
WAV=
WAV_PITCH=0
FF_EFFECT=NULL
DIRT_ADDITIVE=1
IS_VALID_TRACK=1
BLACK_FLAG_TIME=0
SIN_HEIGHT=0.015
SIN_LENGTH=0.5
IS_PITLANE=0
VIBRATION_GAIN=0.2
VIBRATION_LENGTH=0.4
"""
# SURFACE_4 SAND für die Kiesbetten am Hockenheimring
# (1SAND_hhr_kies_*). Ohne Eintrag hatten sie keine eigene Physik (kein Abbremsen, man fuhr auf dem Gras darunter).


def write_spawn_kn5(path, spawns, extra=()):
    k = KN5("logic")
    for i, (a, h) in enumerate(spawns):
        for nm in (f"AC_PIT_{i}", f"AC_START_{i}"):
            k.add_dummy(nm, translation(*a, heading_deg=h))
    a, h = spawns[0]
    k.add_dummy("AC_HOTLAP_START_0", translation(*a, heading_deg=h))
    for nm, a in extra:                             # Hallzonen-Knoten AC_AUDIO_n (hall.py)
        k.add_dummy(nm, translation(*a))
    k.write(path)


MAP_LABEL_HW = ("motorway", "trunk", "primary", "secondary", "tertiary")
# Kreisstraßen-Namen (klein) + Gipfel/Orte
MAP_POIS = [("Königstuhl", 480090, 5471726)]


def _map_labels(img, roads, to_px):
    """Namen/Nummern der großen Straßen entlang der Straße in die Karte schreiben (für ComfyMap)."""
    import shapely
    from PIL import ImageFont
    try:
        fonts = {True: ImageFont.truetype("arialbd.ttf", 30), False: ImageFont.truetype("arialbd.ttf", 21),
                 "small": ImageFont.truetype("arialbd.ttf", 17)}
    except OSError:
        print("Karte: Schrift Arial fehlt, Beschriftung nur vorläufig")
        fonts = {True: ImageFont.load_default(), False: ImageFont.load_default(), "small": ImageFont.load_default()}
    groups = {}
    for r in roads:
        if r["hw"] not in MAP_LABEL_HW or r["len"] < 30:
            continue
        ref = (r.get("ref") or "").split(";")[0].strip()
        big = r["hw"] in ("motorway", "trunk")
        if r["hw"] == "tertiary":                          # nur Namen, kleine Schrift
            if r["name"]:
                groups.setdefault((r["name"], "small"), []).append(r["line"])
            continue
        text = ref if (big and ref) else (r["name"] or ref)
        if text:
            groups.setdefault((text, big), []).append(r["line"])
        if not big and ref.startswith(("B ", "L ")) and r["name"]:      # Bundes-/Landesstraße zusätzlich mit Nummer
            groups.setdefault((ref, True), []).append(r["line"])
    placed = []                                             # (x, y, Text)
    n = 0
    rank = {True: 0, False: 1, "small": 2}
    for (text, big), lines in sorted(groups.items(), key=lambda kv: (rank[kv[0][1]], -sum(g.length for g in kv[1]))):
        total = sum(g.length for g in lines)
        if total < (800 if big is True else 900 if big == "small" else 400):
            continue
        merged = shapely.line_merge(shapely.union_all(lines))
        step = 3200.0 if big is True else 1500.0
        for g in getattr(merged, "geoms", [merged]):
            if g.length < 250:
                continue
            for s in np.arange(min(g.length / 2, step / 2), g.length, step):
                p = g.interpolate(s)
                a, b = g.interpolate(max(0, s - 40)), g.interpolate(min(g.length, s + 40))
                (x, y), = to_px(np.array([[p.x, p.y]]))
                (ax, ay), (bx, by) = to_px(np.array([[a.x, a.y], [b.x, b.y]]))
                ang = np.degrees(np.arctan2(-(by - ay), bx - ax))
                if ang > 90:
                    ang -= 180
                if ang < -90:
                    ang += 180
                if any((abs(x - px) < 150 and abs(y - py) < 150 and t == text) or (abs(x - px) < 60 and abs(y - py) < 34)
                       for px, py, t in placed):
                    continue
                f = fonts[big]
                tw = int(f.getlength(text)) + 12
                th = (f.size if hasattr(f, "size") else 12) + 12
                tile = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
                ImageDraw.Draw(tile).text((6, 4), text, font=f, fill=(255, 255, 255, 255), stroke_width=3,
                                          stroke_fill=(0, 0, 0, 255))
                tile = tile.rotate(ang, expand=True, resample=Image.BICUBIC)
                img.alpha_composite(tile, (int(max(0, min(img.width - tile.width, x - tile.width / 2))),
                                           int(max(0, min(img.height - tile.height, y - tile.height / 2)))))
                placed.append((x, y, text))
                n += 1
    fpoi = fonts[True]
    for text, E, N in MAP_POIS:                             # Gipfel/Orte: Dreieck + Name
        (x, y), = to_px(np.array([[E, N]]))
        d = ImageDraw.Draw(img)
        d.polygon([(x, y - 14), (x - 12, y + 8), (x + 12, y + 8)], fill=(255, 210, 60, 255), outline=(0, 0, 0, 255))
        d.text((x + 16, y - 18), text, font=fpoi, fill=(255, 210, 60, 255), stroke_width=3, stroke_fill=(0, 0, 0, 255))
        n += 1
    return n


def zeitstrecken_zeichnen(dr, roads, to_px, W, H, rand=False):
    """Zeitstrecken (rot, alle aus zeitstrecke.STRECKEN) und Rallye-Strecken (grün) zwischen den Flaggenlinien, weiße Punkte an Start/Ziel.
    rand=True: dunkler Rand (für die Luftbildkarte)."""
    try:
        import rallye
        import zeitstrecke
        farbig = []
        for _key in zeitstrecke.STRECKEN:                # alle Straßen-Zeitstrecken, Farbe wie L 596
            zs = zeitstrecke.tore(roads, _key)
            m = (zs["s"] >= zs["tore"][0]["s"]) & (zs["s"] <= zs["tore"][1]["s"])
            farbig.append((zs["xy"][m], [g["p"] for g in zs["tore"]], (235, 45, 60, 255), 10))
        for k, d in rallye._daten().items():
            t = rallye.tore(k)["tore"]
            mm = (d["st"] >= t[0]["s"]) & (d["st"] <= t[1]["s"])
            farbig.append((d["axy"][mm], [g["p"] for g in t], (70, 225, 70, 255), 8))
        for xy, enden, col, w in farbig:
            pts = to_px(np.asarray(xy, float))
            if not ((pts[:, 0] > 0) & (pts[:, 0] < W) & (pts[:, 1] > 0) & (pts[:, 1] < H)).any():
                continue
            if rand:
                dr.line([tuple(q) for q in pts], fill=(12, 14, 18, 255), width=w + 6, joint="curve")
            dr.line([tuple(q) for q in pts], fill=col, width=w, joint="curve")
            for q in to_px(np.asarray(enden, float)):
                dr.ellipse((q[0] - 9, q[1] - 9, q[0] + 9, q[1] + 9), fill=(255, 255, 255, 255), outline=(0, 0, 0, 255), width=3)
    except Exception as ex:  # noqa: BLE001 – die Karte darf an der Einfärbung nicht scheitern
        print(f"Karte: Zeitstrecken nicht eingefärbt ({ex})")


def write_map(dst, roads):
    W = 8192
    from config import map_bounds_km                  # Rahmen inkl. aktiver Erweiterung (Bonfeld/A 6)
    e0, e1, n0, n1 = map_bounds_km()
    xmin, xmax = e0 * 1000 - ORIGIN_E, e1 * 1000 - ORIGIN_E
    zmin, zmax = -(n1 * 1000 - ORIGIN_N), -(n0 * 1000 - ORIGIN_N)
    scale = (xmax - xmin) / W
    H = int(np.ceil((zmax - zmin) / scale))
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    for r in roads:
        x = r["xy"][:, 0] - ORIGIN_E
        z = -(r["xy"][:, 1] - ORIGIN_N)
        px = (x - xmin) / scale
        pz = (z - zmin) / scale
        w = 8 if r["hw"].startswith(("motorway", "trunk")) else 6 if r["hw"].startswith(("primary", "secondary")) else 3
        dr.line(list(zip(px, pz)), fill=(255, 255, 255, 255), width=w)
    import feldwege                                   # unbefestigte Feldwege (Handschuhsheimer/Dossenheimer
    for xy in feldwege.karte()[1]:                    # Feld) dünn und halb durchsichtig; die befestigten sind Straßen (oben)
        dr.line([((x - ORIGIN_E - xmin) / scale, (-(y - ORIGIN_N) - zmin) / scale) for x, y in xy[:, :2]],
                fill=(255, 255, 255, 150), width=2)

    # Der separat erzeugte Hockenheimring ist kein Teil des Straßennetzes.
    if dst.name == 'komplett':
        from hockenheim_map import draw_course
        draw_course(img)

    def to_px(utm):
        return np.column_stack([(utm[:, 0] - ORIGIN_E - xmin) / scale, (-(utm[:, 1] - ORIGIN_N) - zmin) / scale])
    # Verlauf aus rundkurs.py orange in die Karte zeichnen
    import runden                                         # alle aktiven Runden (runden.py)
    for _i, _rr in enumerate(runden.aktive() if dst.name == "komplett" else []):
        import runde_linie                                # Linie auf der Straße statt Sehnen zwischen Knoten
        _pts = to_px(runde_linie.linie(roads, datei=_rr["datei"]))
        dr.line([tuple(p) for p in _pts], fill=tuple(_rr["karte"]) + (255,), width=4 if _i else 9, joint="curve")   # 2. Runde schmaler obenauf
    # Zeitstrecke L 596 rot, Rallye Königstuhl grün,
    # jeweils zwischen den Flaggenlinien; weiße Punkte = Start/Ziel. Dieselbe Zeichnung nutzt sat_map.py (ComfyMap).
    zeitstrecken_zeichnen(dr, roads, to_px, W, H)
    if dst.name == "komplett":
        import nordschleife
        nordschleife.zeichnen(dr, to_px)
    n_lab = _map_labels(img, roads, to_px)
    print(f"Karte {W}x{H}: {n_lab} Straßenbeschriftungen")
    img.save(dst / "map.png")
    (dst / "data" / "map.ini").write_text(
        "[PARAMETERS]\n"
        f"WIDTH={W}\nHEIGHT={H}\nMARGIN=0\nSCALE_FACTOR={scale:.6f}\n"
        f"X_OFFSET={-xmin:.3f}\nZ_OFFSET={-zmin:.3f}\nDRAWING_SIZE=10\nMAX_SIZE=1000\n")
    return img


def kartenbild(dst, lid, roads):
    """Karte und Umriss eines Straßenlayouts. Braucht die Schrift Arial."""
    ui = dst / "ui" / lid
    ui.mkdir(parents=True, exist_ok=True)
    mp = write_map(dst / lid, roads)
    mp.resize((512, int(512 * mp.height / mp.width))).save(ui / "outline.png")


CREDITS = ("Gelände/Luftbild/Gebäude: LGL, www.lgl-bw.de, dl-de/by-2-0. "
           # Randgebiete (nachbar_download.py), beide dl-de/by-2-0
           "Randgebiete: ©GeoBasis-DE / LVermGeoRP (Rheinland-Pfalz), © HVBG (Hessen), dl-de/by-2-0. "
           "Nordschleife: ©GeoBasis-DE / LVermGeoRP (2025), dl-de/by-2-0. "                     # nordschleife.py
           "Straßen, Gleise: © OpenStreetMap-Mitwirkende, ODbL. "
           "Fassadenfarben gemessen aus Mapillary-Straßenbildern (CC BY-SA 4.0).")


IMPORT_EXT = BUILD.parent / "import" / "de_heidelberg" / "content" / "tracks" / "de_heidelberg_c3583c" / "extension"


def write_ext_config(dst):
    """CSP-Konfiguration (Gras, Regen, Wasser, Licht, Bäume). Grasatlas aus der DrivEarth-Strecke."""
    from motorway_lighting import LIGHTS as motorway_lights
    ext = dst / "extension"
    ext.mkdir(parents=True, exist_ok=True)
    groups = ""
    src_cfg = IMPORT_EXT / "ext_config.ini"
    if (IMPORT_EXT / "grassfx.dds").exists():
        hd_export.copy(IMPORT_EXT / "grassfx.dds", ext / "grassfx.dds")
        lines, keep = [], False
        for ln in src_cfg.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith("["):
                keep = ln.startswith("[GRASS_FX_TEXTURE_GROUP_")
            if keep:
                lines.append(ln)
        groups = "\n".join(lines)
    # Lichtglocke zwischen Heidelberg und Mannheim (km relativ zum Streckenursprung)
    lx, lz = (469.4 - ORIGIN_E / 1000), -(5477.7 - ORIGIN_N / 1000)
    cfg = f"""; CSP-Konfiguration – erzeugt von der Heidelberg-Pipeline
[ABOUT]
AUTHOR = heidelberg-rhein-neckar
VERSION = 1.5
NOTES = Gelaende/Luftbild/Gebaeude LGL BW (dl-de/by-2-0), Randgebiete GeoBasis-DE / LVermGeoRP und HVBG (dl-de/by-2-0), Strassen OSM (ODbL), Grasatlas/Baeume aus lokalem DrivEarth-Export

[INCLUDE]
INCLUDE = common/conditions.ini, common/materials_track.ini

[BASIC]
SUPPORTS_WIND = 1

[WIND]
DYNAMIC_FLAGS = AUTO
TREES_NORMALIZATION = 0.8, 1
GRASS_NORMALIZATION = 0.8, 1

[LIGHTING]
LIT_MULT = 1.0
CAR_LIGHTS_LIT_MULT = 1.0
SPECULAR_MULT = 1.0

[GRASS_FX]
TEXTURE = grassfx.dds
TEXTURE_GRID = 8, 4
TEXTURE_BASE_CHANCE = 1
TEXTURE_GROUP_0_CHANCE = 0.02
TEXTURE_GROUP_1_CHANCE = 0.01
TEXTURE_GROUP_2_CHANCE = 0.04
GRASS_MATERIALS = terrain_?
OCCLUDING_MATERIALS = road, road_rk, kerb_rk, sidewalk, concrete, paint, fac_?, track, track_gravel, steel, xing, water, andreas, hhr_?, site_ground, site_marking
MASK_BLUR = 1
SHAPE_SIZE = 1.0, 2.2
SHAPE_TIDY = 0.4
SHAPE_CUT = 0.3
MASK_MAIN_THRESHOLD = 0.15

{groups}

[RAIN_FX]
PUDDLES_MATERIALS = road, road_rk, hhr_race, hhr_asphalt, ns_asphalt, ns_road
SOAKING_MATERIALS = road, road_rk, hhr_race, hhr_asphalt, kerb_rk, sidewalk, terrain_?, far_?, track, track_gravel, ns_asphalt, ns_road, ns_beton, ns_kerb, ns_grass, ns_wald, ns_kronen, ns_luft_?
SMOOTH_MATERIALS = fac_?, concrete, steel
LINES_MATERIALS = paint

[TRACK_MAP]
ROADS_MATERIALS = road, road_rk, kerb_rk, sidewalk
GRASS_MATERIALS = terrain_?, far_?
WALLS_MATERIALS = fac_?, concrete
WATER_MATERIALS = water

[Material_Water]
Materials = water
Type = LAKE

[LIGHT_POLLUTION]
ACTIVE = 1
RELATIVE_POSITION = {lx:.3f}, 0, {lz:.3f}
RADIUS_KM = 14.0
DENSITY = 1.5
COLOR = 1.00, 0.80, 0.55

{motorway_lights}

[SHADER_REPLACEMENT_0]
MATERIALS = trees, trees_?
PROP_0 = ksAlphaRef, -193

[SHADER_REPLACEMENT_1]
MATERIALS = shader:ksTree?
MATERIAL_FLAG_0 = 1
"""
    if (BUILD / "lamps.kn5").exists():                          # Laternen innerorts
        import lamps
        cfg += lamps.ext_config()
    if (BUILD / "tunnels.kn5").exists():                        # Tunnelbeleuchtung (tunnels.py)
        import tunnels
        cfg += tunnels.ext_config()
    if (BUILD / "blitzer.kn5").exists():                        # Blitzer-Skript (blitzer.py)
        import blitzer
        cfg += blitzer.ext_config()
    if (BUILD / "parkhaus.kn5").exists():                       # Licht der Tiefgarage (parkhaus.py)
        import parkhaus
        cfg += parkhaus.ext_config()
    if (BUILD / "parks.kn5").exists():                          # Parkleuchten (parks_build.py)
        import parks_build
        cfg += parks_build.ext_config()
    if (BUILD / "theodor_heuss.kn5").exists():                  # Lichtmasten der Theodor-Heuss-Brücke
        import theodor_heuss
        cfg += theodor_heuss.ext_config()
    if (BUILD / "ernst_walz.kn5").exists():                     # Ernst-Walz-Brücke (ernst_walz.py)
        import ernst_walz
        cfg += ernst_walz.ext_config()
    import runden                                               # je aktive Runde ein Lua (runden.py)
    for _rr in runden.aktive():
        if (BUILD / _rr["lua"]).exists():                       # Zeitnahme große Runde (runde_zeit.py)
            import runde_zeit
            cfg += runde_zeit.ext_config(_rr["lua"])
    if (BUILD / "fenster").is_dir():                            # vereinzelt beleuchtete Fenster (fenster.py)
        import fenster                                          # greift erst, wenn `python fenster.py` die Masken erzeugt hat
        for f in fenster.dateien():
            hd_export.copy(f, ext / f.name)
        cfg += fenster.ext_config()
    if (BUILD / "fensterlicht.kn5").exists():                   # zufällig beleuchtete Fenster (fensterlicht.py)
        import fensterlicht
        cfg += fensterlicht.ext_config()
    if (BUILD / "sites.kn5").exists():                          # Leuchtfelder der Tankstellendächer nachts
        import sites                                            # (sites.SCHOEN / tankstellen.py; leer im alten Stil)
        cfg += sites.ext_config()
    if (dst / "landmarks.kn5").exists():                        # Schlossbeleuchtung Heidelberg (schlosslicht.py)
        import schlosslicht
        cfg += schlosslicht.ext_config()
    if (dst / "nordschleife_nacht.kn5").is_file():
        import nordschleife
        cfg += nordschleife.licht_config()
    (ext / "winter.lua").unlink(missing_ok=True)                 # Wintermodus entfernt
    if (ext / "feuerwerk.lua").exists():                        # Feuerwerk bei Nacht, Alte Brücke (feuerwerk.py)
        import feuerwerk
        cfg += feuerwerk.ext_config()
    if (dst / "feldparkplatz.kn5").exists():                    # Parkplatzlaternen Handschuhsheimer Feld
        import feldparkplatz
        cfg += feldparkplatz.ext_config()
    if (ext / "ampeln.lua").exists():                           # Ampelschaltung (ampeln.py, signs.py)
        import ampeln
        cfg += ampeln.ext_config()
    if (ext / "fern.lua").exists():                             # Detailnetze ferner Blöcke (kn5_detailknoten)
        cfg += ("\n[SCRIPT_...]\n; Detailnetze ferner Bloecke abschalten (kn5_detailknoten.py)\n"
                "ACTIVE = 1\nSCRIPT = fern.lua\n")
    if (ext / "geteilt.ini").exists():                          # geteilte Texturen (textur_teilen.py)
        cfg += (ext / "geteilt.ini").read_text(encoding="utf-8")
    import paket13_aktiv
    cfg += paket13_aktiv.bewuchs()
    import esso_aktiv
    cfg += esso_aktiv.licht()
    import hd14_aktiv
    cfg += hd14_aktiv.licht()
    cfg = hd_zusatz.light(cfg)
    (ext / "ext_config.ini").write_text(cfg, encoding="utf-8")


def layouts(roads):
    """Layout-ID -> (Anzeigename, Beschreibung, Detail-Blöcke, Spawn-Art)."""
    allb = set(tiles_2km())
    hd = {(e, n) for e in range(471, 485, 2) for n in range(5464, 5480, 2)} & allb
    mw = shapely.union_all([r["line"] for r in roads if r["hw"].startswith("motorway")]).buffer(600)
    ab = {(e, n) for e, n in allb if mw.intersects(shapely.box(e * 1000, n * 1000, e * 1000 + 2000, n * 1000 + 2000))}
    return {
        "heidelberg": ("Heidelberg", "Heidelberg mit Neuenheim, Handschuhsheim, Leimen, Eppelheim, "
                       "Neckargemünd (14x16 km, beste FPS).", hd, "start"),
        "autobahn": ("Autobahnen A5/A6/A656", "Autobahnen A5, A6 und A656 mit 600 m Umgebung.", ab, "a5"),
        "komplett": ("Komplett", "Ganzes Gebiet Mannheim – Heidelberg – Walldorf – Sinsheim.", allb, "start"),
    }


def layout_spawns(roads, kind, blocks=None):
    # Platz 1 = fester Startpunkt (teleports.SPAWN_ADDR), alle anderen einzeln auf
    # Parkplätzen über die Karte verteilt (nur in Detailblöcken des Layouts). Autobahn-Layout: Platz 1 auf der A5.
    if kind == "a5":
        first = teleports.spawn_on_road(roads, 473600, 5471500, ("motorway",), 1)[0]
    else:
        first = teleports.home_spawn(roads)
    if blocks is None:
        blocks = set(tiles_2km())
    # Plätze 2–100 stehen auf den 99 Stellplätzen der Tiefgarage Bismarckgarten (parkhaus.py), wenn das
    # Layout deren Detailblock hat; sonst (Autobahn-Layout) wie bisher einzeln auf Parkplätzen über die Karte verteilt.
    # statt der Tiefgarage jetzt oberirdisch auf den Inseln des Bismarckplatzes (bismarck_spawns.py).
    import bismarck_spawns
    bp = bismarck_spawns.plaetze(N_PITS - 1)
    # Plätze 2–100 stehen in den Buchten des neuen Parkplatzes im Handschuhsheimer Feld (feldparkplatz.py).
    import feldparkplatz
    fp = feldparkplatz.plaetze(N_PITS - 1) if feldparkplatz.BLOCK in set(blocks) else []
    if len(fp) == N_PITS - 1:
        pts = [first] + fp
    elif (477, 5472) in set(blocks) and len(bp) == N_PITS - 1:
        pts = [first] + bp
    else:
        pts = [first] + teleports.map_pits(N_PITS - 1, set(blocks), first[0])
    return [(to_ac(np.array([p[0]]), np.array([p[1]]), np.array([z]))[0], h) for p, z, h in pts], pts


def netz_laenge(roads, blocks):
    """Länge der Straßenachsen (m), deren Mitte in einem Detail-Block liegt (Block = 2 km, E ungerade, N gerade)."""
    tot = 0.0
    for r in roads:
        m = r["line"].interpolate(0.5, normalized=True)
        if (int((m.x / 1000 - 1) // 2) * 2 + 1, int((m.y / 1000) // 2) * 2) in blocks:
            tot += r["line"].length
    return tot


def main():
    import sys
    roads = load_roads()
    dst = AC_ROOT / "content" / "tracks" / TRACK_NAME
    dst.mkdir(parents=True, exist_ok=True)
    only_logic = sys.argv[1:] == ["logic"]
    import paket10_aktiv
    import paket11_aktiv
    L = layouts(roads)
    cache = getattr(config,"HD_MONTAGE",BUILD)

    if not only_logic:
        # Netze zusammenfassen (kn5_merge, Bildrate: Bildzeit wächst mit der Gesamtzahl der Netze).
        # Blöcke, Fernsicht und die Objektdateien aus kn5_merge.MERGE_OBJECTS kommen aus build/kn5_merged.
        import kn5_merge
        from os import getenv
        selected = getenv("HD_INPUT_RUN")
        if selected:
            from hd_build_paths import inputs
            block_sources = inputs(selected, tiles_2km())
            teleports.HD_BLOCKS = {f.name:f for f in block_sources}
            if cache == BUILD:
                cache = BUILD/'hd_eingang'/selected
        else:
            block_sources = sorted((BUILD / "kn5").glob("block_*.kn5"))
        print("Blockquelle", selected or str(BUILD / "kn5"), flush=True)
        srcs = (block_sources + sorted((BUILD / "far").glob("far_*.kn5"))
                + [BUILD / n for n in sorted(kn5_merge.MERGE_OBJECTS) if (BUILD / n).exists()])
        srcs = [p for p in srcs if ".sync-conflict-" not in p.name]   # Konfliktkopien der Dateisynchronisierung nicht verarbeiten
        merged = kn5_merge.cache_many(srcs, cache / "kn5_merged")
        # Detailnetze je Block unter Knoten blkd_E_N (kn5_detailknoten), fern.lua schaltet sie nach
        # Abstand – ausgeblendete, aber eingeschaltete Netze ferner Blöcke kosteten in komplett ~4 ms je Bild.
        import kn5_detailknoten
        blk = [p for p in srcs if p.name.startswith("block_")]
        detail = kn5_detailknoten.cache_many([merged[p] for p in blk], cache / "kn5_detail")
        for p in blk:
            merged[p] = detail[merged[p]]
        # gleiche Fassaden-/Dach-/Asphalttexturen nur einmal in
        # extension/geteilt/ statt in jedem Block (−3 GB); CSP setzt sie per SHADER_REPLACEMENT ein (textur_teilen.py)
        import textur_teilen
        geteilt = textur_teilen.cache_many([merged[p] for p in blk], cache / "kn5_geteilt")
        for p in blk:
            merged[p] = geteilt[merged[p]]
        # Zäune/Mauern/Hecken (zaeune.py) – gleiche Texturen in allen Blöcken ebenfalls teilen
        # Dachaufbauten (dachaufbauten.py) genauso
        _zn = sorted((BUILD / "zaeune").glob("zaeune_*.kn5")) + sorted((BUILD / "dachaufbauten").glob("dachaufbauten_*.kn5")) \
            + sorted((BUILD / "parkautos").glob("parkautos_*.kn5")) \
            + sorted((BUILD / "bodenbelag").glob("bodenbelag_*.kn5")) \
            + sorted((BUILD / "fahrbahndetails").glob("fahrbahndetails_*.kn5"))   # Autos, Belag, Kanaldeckel
        _zn_g = textur_teilen.cache_many(_zn, cache / "kn5_geteilt")
        # Pakete 7/8 sind fertige KN5-Varianten. Vor dem Kopieren gegen die Basis prüfen.
        import paket78
        import hd_paketbau
        paket78.MERGED = cache / 'kn5_merged'
        paket78.SHARED = cache / 'kn5_geteilt'
        hd_paketbau.prepare(blk, merged, cache/'hd_varianten', roads)
        varianten = paket78.replacements()
        for p in (*blk, BUILD / "signs.kn5"):
            if p.name in varianten:
                merged[p] = varianten[p.name]
        # Die geprüften Paket-10-Varianten setzen auf den fertigen Detailblöcken auf.
        p10 = paket10_aktiv.varianten({p.name: merged[p] for p in blk})
        for p in blk:
            if p.name in p10:
                merged[p] = p10[p.name]
        hd_export.copy(p10[paket10_aktiv.FELD], dst / paket10_aktiv.FELD)
        paket11_aktiv.vorbereiten(blk, merged, dst)
        import paket13_aktiv
        paket13_aktiv.vorbereiten(blk, merged, dst)
        import esso_aktiv
        esso_aktiv.vorbereiten(blk, merged, dst)
        import hd14_aktiv
        hd14_aktiv.vorbereiten(dst)
        hd_zusatz.install(dst)
        for _ord in ("zaeune", "dachaufbauten", "parkautos", "bodenbelag", "fahrbahndetails"):
            for _alt in dst.glob(f"{_ord}_*.kn5"):
                if not (BUILD / _ord / _alt.name).exists():
                    _alt.unlink()
        for _z in _zn:
            hd_export.copy(varianten.get(_z.name, _zn_g[_z]), dst / _z.name)
        (dst / "extension").mkdir(parents=True, exist_ok=True)
        (dst / "extension" / "geteilt.ini").write_text(
            textur_teilen.installieren(cache / "kn5_geteilt", [p.name for p in blk] + [z.name for z in _zn],
                                       dst / "extension"), encoding="utf-8")
        import parkdecks
        import hd_fahrbahn_export
        # Erst nach der letzten Blockvariante. Der gemeinsame Paketcache bleibt unverändert.
        fahrbahn = hd_fahrbahn_export.export({p.name: merged[p] for p in blk}, dst)
        for p in srcs:
            if p.name in fahrbahn:
                continue
            if p.parent == BUILD:
                continue                                        # Objektdateien unten an ihrer Stelle
            if p.name == parkdecks.DECK_BLOCK:
                parkdecks.export_deck(merged[p], dst / p.name)
            else:
                hd_export.copy(merged[p], dst / p.name)
        (dst / "extension").mkdir(parents=True, exist_ok=True)
        _zus = [f.name for _ord in ("zaeune", "dachaufbauten", "parkautos", "bodenbelag", "fahrbahndetails", "details")
                for f in (BUILD / _ord).glob(f"{_ord}_*.kn5")]      # Blockzusatzdateien fern abschalten
        (dst / "extension" / "fern.lua").write_text(paket13_aktiv.fern(kn5_detailknoten.lua([p.name for p in blk], zusatz=_zus)),
                                                    encoding="utf-8")

        def _obj(name):                                         # Objektdatei kopieren (zusammengefasst, falls vorgesehen)
            hd_export.copy(merged.get(BUILD / name, BUILD / name), dst / name)
        if (BUILD / "trees.kn5").exists():
            hd_export.copy(BUILD / "trees.kn5", dst / "trees.kn5")
        if (BUILD / "trees_ext.kn5").exists():                  # Bäume der Erweiterung (Bonfeld/A 6)
            hd_export.copy(BUILD / "trees_ext.kn5", dst / "trees_ext.kn5")
        if (BUILD / "roadside_trees.kn5").exists():
            hd_export.copy(BUILD / "roadside_trees.kn5", dst / "roadside_trees.kn5")
        if (BUILD / "neckar_water.kn5").exists():
            _obj("neckar_water.kn5")
        if (BUILD / "motorway_details.kn5").exists():
            _obj("motorway_details.kn5")
        if (BUILD / "lamps.kn5").exists():                      # Laternen innerorts (lamps.py)
            _obj("lamps.kn5")
        if (BUILD / "landmarks.kn5").exists():                  # 3D-Scans LAD BW (landmarks.py)
            hd_export.copy(varianten.get("landmarks.kn5", BUILD / "landmarks.kn5"), dst / "landmarks.kn5")
        if (BUILD / "tunnels.kn5").exists():                    # Tunnelröhren (tunnels.py)
            _obj("tunnels.kn5")
        if (BUILD / "guardrails.kn5").exists():                 # Leitplanken Landstraßen (guardrails_rural.py)
            _obj("guardrails.kn5")
        if (BUILD / "signs.kn5").exists():                      # Ampeln, Schilder, Ortstafeln, Leitpfosten (signs.py)
            _obj("signs.kn5")
        if (BUILD / "sites.kn5").exists():                      # Tankstellen, Bahnsteige (sites.py)
            _obj("sites.kn5")
        if (BUILD / "stift_neuburg.kn5").exists():              # Klostermauern Stift Neuburg (stift_neuburg.py)
            hd_export.copy(BUILD / "stift_neuburg.kn5", dst / "stift_neuburg.kn5")
        if (BUILD / "feuerwache.kn5").exists():                 # Berufsfeuerwehr + Gerätehaus Handschuhsheim
            hd_export.copy(BUILD / "feuerwache.kn5", dst / "feuerwache.kn5")
        if (BUILD / "weisser_stein.kn5").exists():
            hd_export.copy(BUILD / "weisser_stein.kn5", dst / "weisser_stein.kn5")
        import nordschleife                                     # Nordschleife mit Tunnel ab L 535
        for _ns, _an in nordschleife.dateien():
            if _an:
                hd_export.copy(_ns, dst / _ns.name)
            else:
                (dst / _ns.name).unlink(missing_ok=True)
        if (BUILD / "tuerme.kn5").exists():                     # Türme und Schornsteine (tuerme.py), alle Layouts
            hd_export.copy(BUILD / "tuerme.kn5", dst / "tuerme.kn5")
        if (BUILD / "freileitung.kn5").exists():                # Gittermasten + Leiterseile (freileitung.py)
            hd_export.copy(BUILD / "freileitung.kn5", dst / "freileitung.kn5")
        for _th in (BUILD / "turmhelme").glob("turmhelme_*.kn5"):   # Kirchtürme/Helme aus OSM-3D (turmhelme.py)
            hd_export.copy(_th, dst / _th.name)
        for _alt in dst.glob("maerkte_*.kn5"):                     # Blöcke ohne Markt mehr -> alte Datei weg
            if not (BUILD / "maerkte" / _alt.name).exists():
                _alt.unlink()
        for _alt in dst.glob("turmhelme_*.kn5"):
            if not (BUILD / "turmhelme" / _alt.name).exists():
                _alt.unlink()
        for _alt in dst.glob("details_*.kn5"):
            if not (BUILD / "details" / _alt.name).exists():
                _alt.unlink()
        for _dt in (BUILD / "details").glob("details_*.kn5"):     # kleine Details aus OSM (details.py)
            hd_export.copy(_dt, dst / _dt.name)
        for _mk in (BUILD / "maerkte").glob("maerkte_*.kn5"):     # Märkte/Schnellrestaurants (maerkte.py)
            hd_export.copy(_mk, dst / _mk.name)
        if (BUILD / "hauptbahnhof.kn5").exists():               # Hauptbahnhof Heidelberg (hauptbahnhof.py)
            hd_export.copy(BUILD / "hauptbahnhof.kn5", dst / "hauptbahnhof.kn5")
        if (BUILD / "sandsteinbau.kn5").exists():               # Stadthalle + UB (sandsteinbau.py)
            hd_export.copy(BUILD / "sandsteinbau.kn5", dst / "sandsteinbau.kn5")
        for _eig in ("schloss_mannheim", "wasserturm", "sap_arena", "zoo", "sportzentrum", "pforte", "schlosshof", "steinsberg", "burgen"):    # Mannheimer Bauten (eigene Module)
            if (BUILD / f"{_eig}.kn5").exists():
                hd_export.copy(BUILD / f"{_eig}.kn5", dst / f"{_eig}.kn5")
        if (BUILD / "rallye.kn5").exists():                     # Flaggenlinien + Tafeln der Rallye-Strecke (rallye.py)
            hd_export.copy(BUILD / "rallye.kn5", dst / "rallye.kn5")
        if (BUILD / "zeitstrecke.kn5").exists():                # Flaggenlinien + Tafeln der Zeitstrecke (zeitstrecke.py)
            hd_export.copy(BUILD / "zeitstrecke.kn5", dst / "zeitstrecke.kn5")
        if (BUILD / "fensterlicht.kn5").exists():               # Leuchtfenster (fensterlicht.py)
            hd_export.copy(BUILD / "fensterlicht.kn5", dst / "fensterlicht.kn5")
            paket11_aktiv.licht(dst, "fensterlicht.kn5")
        if (BUILD / "feldparkplatz.kn5").exists():              # Buchtenlinien Parkplatz Handschuhsheimer Feld
            hd_export.copy(BUILD / "feldparkplatz.kn5", dst / "feldparkplatz.kn5")
        if (BUILD / "drift.kn5").exists():                      # Drift-Gelände Hockenheim (drift.py)
            hd_export.copy(BUILD / "drift.kn5", dst / "drift.kn5")
        if (BUILD / "blitzer.kn5").exists():                    # Blitzer (blitzer.py) + Streckenskript
            hd_export.copy(BUILD / "blitzer.kn5", dst / "blitzer.kn5")
        if (BUILD / "benches.kn5").exists():                    # Sitzbänke aus OSM (benches.py)
            _obj("benches.kn5")
        if (BUILD / "parkhaus.kn5").exists():                   # Tiefgarage Bismarckgarten (parkhaus.py)
            hd_export.copy(BUILD / "parkhaus.kn5", dst / "parkhaus.kn5")
            # P4-Wegweiser folgen den vorhandenen Wänden und Leuchten.
            from paket78 import digest as p4_digest
            p4 = BUILD / "deck15" / "aktiv" / "p4_detail.kn5"
            if (p4_digest(dst / "parkhaus.kn5") != "9f0691c53a3daff37503afaaa8e762dbe1150da652b41238ec43cd13ec67317c"
                    or p4_digest(p4) != "6f18f5577dc57070f2c995e136b7395670e3a63500e0a0bf3e5c3047b0fea53a"):
                raise RuntimeError("P4-Wegweiser am aktuellen Parkhaus prüfen")
            hd_export.copy(p4, dst / p4.name)
        if (BUILD / "parks.kn5").exists():                      # Park-Ausstattung (parks.py)
            _obj("parks.kn5")
        if (BUILD / "theodor_heuss.kn5").exists():              # Theodor-Heuss-Brücke (theodor_heuss.py)
            hd_export.copy(BUILD / "theodor_heuss.kn5", dst / "theodor_heuss.kn5")
        if (BUILD / "ernst_walz.kn5").exists():                 # Ernst-Walz-Brücke (ernst_walz.py)
            hd_export.copy(BUILD / "ernst_walz.kn5", dst / "ernst_walz.kn5")
            (dst / "extension").mkdir(parents=True, exist_ok=True)
            hd_export.copy(BUILD / "blitzer.lua", dst / "extension" / "blitzer.lua")
        import runden                                           # je aktive Runde ein Lua
        for _rr in runden.aktive():
            if (BUILD / _rr["lua"]).exists():                   # Zeitnahme große Runde
                hd_export.copy(BUILD / _rr["lua"], dst / "extension" / _rr["lua"])
        if (BUILD / "ampeln.lua").exists():                     # Ampelschaltung
            (dst / "extension").mkdir(parents=True, exist_ok=True)
            hd_export.copy(BUILD / "ampeln.lua", dst / "extension" / "ampeln.lua")
        if (BUILD / "feuerwerk.lua").exists():                  # Feuerwerk Alte Brücke (feuerwerk.py)
            (dst / "extension").mkdir(parents=True, exist_ok=True)
            hd_export.copy(BUILD / "feuerwerk.lua", dst / "extension" / "feuerwerk.lua")
        import hd_anschluss38
        hd_anschluss38.export(dst)
        write_ext_config(dst)
        # alte Einzel-Layout-Dateien entfernen (Track hat jetzt Layouts)
        for old in ("models.ini", "logic.kn5", "map.png"):
            (dst / old).unlink(missing_ok=True)
        for old in ("ui_track.json", "preview.png", "outline.png"):
            (dst / "ui" / old).unlink(missing_ok=True)
        if (dst / "data").exists():
            shutil.rmtree(dst / "data")

    dests = teleports.destinations(roads)
    layout_of_dest = {}
    for lid, (_, _, blocks, _) in L.items():
        for name, p, z, h in dests:
            b = (int(p[0] // 1000) - (0 if int(p[0] // 1000) % 2 else 1), int(p[1] // 1000) - (int(p[1] // 1000) % 2))
            if b in blocks or (lid == "komplett" and name.startswith("Nordschleife")):   # liegt außerhalb der Blöcke
                layout_of_dest.setdefault(name, []).append(lid)
    mp = None
    import hall                                      # Hall in Tunneln/Unterführungen
    tk = dst / "tunnels.kn5" if (dst / "tunnels.kn5").exists() else BUILD / "tunnels.kn5"
    hall_all = hall.zones(roads, tk)
    for lid, (title, desc, blocks, sk) in L.items():
        ld = dst / lid
        (ld / "data").mkdir(parents=True, exist_ok=True)
        spawns, raw = layout_spawns(roads, sk, blocks)
        hz = hall.in_blocks(hall_all, blocks)
        write_spawn_kn5(dst / f"logic_{lid}.kn5", spawns, hall.dummies(hz))
        (ld / "data" / "audio_sources.ini").write_text(hall.audio_sources_ini(hz), encoding="utf-8")
        print(f"  {lid}: {len(hz)} Hallzonen")
        if only_logic:
            continue
        names = [f"logic_{lid}.kn5"] + [f"block_{e}_{n}.kn5" for e, n in sorted(blocks)]
        # Befahrbarer GP-Kurs in der Gesamtkarte; Rennlogik im eigenen Layout.
        # GP mit Abzweigen + alte
        # Waldschleife + Schikanen aus hockenheim_komplett.py, Tribünen ohne die Teile auf der alten Trasse.
        _hk = BUILD / "hockenheim" / "komplett"
        _hk_files = ("hockenheim_course_komplett.kn5", "hockenheim_altkurs.kn5", "hockenheim_altkurs_schik.kn5")
        _hv_alt = BUILD / "hockenheim" / "package" / "hockenheim_venue_alt.kn5"
        if lid == "komplett" and all((_hk / f).is_file() for f in _hk_files) and _hv_alt.is_file():
            for f in _hk_files:
                hd_export.copy(_hk / f, dst / f)
                names.append(f)
            hd_export.copy(_hv_alt, dst / "hockenheim_venue_alt.kn5")
            names.append("hockenheim_venue_alt.kn5")
        elif lid == "komplett" and (dst / "hockenheim_course.kn5").is_file():
            names.append("hockenheim_course.kn5")
            if (BUILD / "hockenheim_venue.kn5").exists():      # Tribünen/Zäune (hockenheim_venue.py)
                hd_export.copy(BUILD / "hockenheim_venue.kn5", dst / "hockenheim_venue.kn5")
                names.append("hockenheim_venue.kn5")
        if (dst / "trees.kn5").exists():
            names.append("trees.kn5")
        from config import EXTRA_ACTIVE, EXTRA_BLOCKS
        if EXTRA_ACTIVE and (dst / "trees_ext.kn5").exists() and any(b in blocks for b in EXTRA_BLOCKS):
            names.append("trees_ext.kn5")
        if (479, 5472) in blocks and (dst / "roadside_trees.kn5").exists():
            names.append("roadside_trees.kn5")
        if (dst / "neckar_water.kn5").exists():
            names.append("neckar_water.kn5")
        if (dst / "motorway_details.kn5").exists():
            names.append("motorway_details.kn5")
        if (dst / "lamps.kn5").exists():
            names.append("lamps.kn5")
        if (dst / "landmarks.kn5").exists():
            names.append("landmarks.kn5")
        if (dst / "tunnels.kn5").exists():
            names.append("tunnels.kn5")
        if (dst / "guardrails.kn5").exists():
            names.append("guardrails.kn5")
        if (dst / "signs.kn5").exists():
            names.append("signs.kn5")
        if (dst / "sites.kn5").exists():
            names.append("sites.kn5")
        if (dst / "stift_neuburg.kn5").exists() and (481, 5474) in blocks:
            names.append("stift_neuburg.kn5")
        if (dst / "feuerwache.kn5").exists() and ((475, 5470) in blocks or (475, 5474) in blocks):
            names.append("feuerwache.kn5")
        if (dst / "weisser_stein.kn5").exists() and (479, 5476) in blocks:   # Weißer Stein (weisser_stein.py)
            names.append("weisser_stein.kn5")
        import nordschleife                                     # nur im Komplett-Layout
        if lid == "komplett" and nordschleife.aktiv():
            names += [p.name for p, an in nordschleife.dateien() if an]
        if (dst / "tuerme.kn5").exists():
            names.append("tuerme.kn5")
        if (dst / "freileitung.kn5").exists():
            names.append("freileitung.kn5")
        for _be, _bn in sorted(blocks):                         # Turmhelme nur über vorhandenen Blöcken
            if (dst / f"turmhelme_{_be}_{_bn}.kn5").exists():
                names.append(f"turmhelme_{_be}_{_bn}.kn5")
            if (dst / f"maerkte_{_be}_{_bn}.kn5").exists():
                names.append(f"maerkte_{_be}_{_bn}.kn5")
            if (dst / f"details_{_be}_{_bn}.kn5").exists():
                names.append(f"details_{_be}_{_bn}.kn5")
            if (dst / f"zaeune_{_be}_{_bn}.kn5").exists():
                names.append(f"zaeune_{_be}_{_bn}.kn5")
            if (dst / f"dachaufbauten_{_be}_{_bn}.kn5").exists():
                names.append(f"dachaufbauten_{_be}_{_bn}.kn5")
            if (dst / f"parkautos_{_be}_{_bn}.kn5").exists():
                names.append(f"parkautos_{_be}_{_bn}.kn5")
            if (dst / f"bodenbelag_{_be}_{_bn}.kn5").exists():
                names.append(f"bodenbelag_{_be}_{_bn}.kn5")
            if (dst / f"fahrbahndetails_{_be}_{_bn}.kn5").exists():
                names.append(f"fahrbahndetails_{_be}_{_bn}.kn5")
        if (dst / "hauptbahnhof.kn5").exists() and (475, 5472) in blocks:
            names.append("hauptbahnhof.kn5")
        if (dst / "sandsteinbau.kn5").exists() and ((477, 5472) in blocks or (479, 5472) in blocks):
            names.append("sandsteinbau.kn5")
        for _eig, _bl in (("schloss_mannheim", ((459, 5480), (461, 5480))), ("wasserturm", ((461, 5480),)), ("sap_arena", ((463, 5478),)), ("zoo", ((475, 5472),)), ("sportzentrum", ((475, 5474),)), ("pforte", ((475, 5472), (475, 5474))), ("schlosshof", ((479, 5472),)), ("steinsberg", ((491, 5456),)), ("burgen", ((475, 5480), (475, 5478)))):
            if (dst / f"{_eig}.kn5").exists() and any(q in blocks for q in _bl):
                names.append(f"{_eig}.kn5")
        if (dst / "rallye.kn5").exists() and ((479, 5470) in blocks or (481, 5468) in blocks):
            names.append("rallye.kn5")
        import zeitstrecke                                      # Bögen/KP aller Zeitstrecken (zeitstrecke.BLOECKE)
        if (dst / "zeitstrecke.kn5").exists() and any(q in blocks for q in zeitstrecke.BLOECKE):
            names.append("zeitstrecke.kn5")
        if (dst / "fensterlicht.kn5").exists() and (BUILD / "fensterlicht.kn5").exists():
            # Layouts mit nur einem Teil der Blöcke
            # bekommen eine eigene Datei nur mit den Fenstern ihrer Blöcke; sonst hängen Fenster über der Fernsicht.
            import fensterlicht
            _n, _alle = fensterlicht.teil(blocks, dst / f"fensterlicht_{lid}.kn5")
            if _n == _alle:
                names.append("fensterlicht.kn5")
            elif _n:
                names.append(f"fensterlicht_{lid}.kn5")
                paket11_aktiv.licht(dst, f"fensterlicht_{lid}.kn5")
            print(f"  Fensterlicht {lid}: {_n} von {_alle} Netzen", flush=True)
        if (dst / "feldparkplatz.kn5").exists() and (475, 5476) in blocks:
            names.append("feldparkplatz.kn5")
        if (dst / "drift.kn5").exists() and (467, 5464) in blocks:   # nur wo der Block als Detail geladen ist
            names.append("drift.kn5")
        if (dst / "blitzer.kn5").exists():
            names.append("blitzer.kn5")
        if (dst / "benches.kn5").exists():
            names.append("benches.kn5")
        if (dst / "parkhaus.kn5").exists() and (477, 5472) in blocks:   # nur mit dem Detailblock (Rampen, Gelände)
            names.append("parkhaus.kn5")
            if (dst / "p4_detail.kn5").exists():
                names.append("p4_detail.kn5")
        if (dst / "parks.kn5").exists():
            names.append("parks.kn5")
        if (dst / "theodor_heuss.kn5").exists() and (477, 5472) in blocks:   # Decks der Brücke liegen im Detailblock
            names.append("theodor_heuss.kn5")
        if (dst / "ernst_walz.kn5").exists() and (475, 5472) in blocks:      # Decks der Brücke liegen im Detailblock
            names.append("ernst_walz.kn5")
        names += [f"far_{e}_{n}.kn5" for e, n in sorted(set(tiles_2km()) - blocks) if (dst / f"far_{e}_{n}.kn5").exists()]
        paket10_aktiv.ergaenzen(names, dst)
        paket11_aktiv.ergaenzen(names, dst)
        import paket13_aktiv
        paket13_aktiv.ergaenzen(names, dst)
        import esso_aktiv
        esso_aktiv.ergaenzen(names, dst)
        import hd14_aktiv
        hd14_aktiv.ergaenzen(lid, names, dst)
        hd_zusatz.add(lid, names, dst)
        hd_abschluss.add(names, blocks)
        (dst / f"models_{lid}.ini").write_text(
            "".join(f"[MODEL_{i}]\nFILE={n}\nPOSITION=0,0,0\nROTATION=0,0,0\n\n" for i, n in enumerate(names)))
        (ld / "data" / "surfaces.ini").write_text(SURFACES.lstrip())
        ui = dst / "ui" / lid
        kartenbild(dst, lid, roads)
        if lid == "komplett":                                   # ganzes Gebiet statt einer Kachel
            import layout_preview
            layout_preview.bild(blocks, roads, layout_preview._runde(roads),
                                rahmen=layout_preview.rahmen(lid)).save(ui / "preview.png")
        else:
            prev = Image.open(DOP_DIR / "477_5475.jpg").convert("RGB").resize((1024, 1024))
            prev.crop((0, 212, 1024, 788)).save(ui / "preview.png")
        (ui / "ui_track.json").write_text(json.dumps({
            "name": f"Heidelberg – Rhein-Neckar ({title})",
            "description": f"Freeroam. {desc} Fläche {len(blocks) * 4} km². {CREDITS} {landmarks.credits()}",
            "tags": ["freeroam", "city", "autobahn", "germany", "heidelberg"],
            "geotags": ["49.4084 N", "8.6900 E"], "country": "Germany", "city": "Heidelberg",
            # der Ladebildschirm liest die Zahl als Meter,
            # „1388 km²“ wurde zu 1,4 km. Jetzt Länge des befahrbaren Netzes in den Detail-Blöcken, Fläche in den Text.
            "length": str(int(round(netz_laenge(roads, blocks), -3))), "width": "3-14 m", "pitboxes": str(N_PITS),
            "run": "freeroam", "author": "heidelberg-rhein-neckar", "version": "1.5", "year": 2026,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        near, far = hd_export.counts(names)
        print(f"Layout {lid:10s}: {near:3d} Detail-Blöcke, {far:3d} Nur-Fern, Spawn {sk}")
    if not only_logic:
        # Normalen, Campbell, Neckarbäume, Waldhänge auf den fertigen Modellen (hd_abschluss.py)
        import tempfile
        with tempfile.TemporaryDirectory(prefix="abschluss_", dir=cache) as _tmp:
            _ber = hd_abschluss.anwenden(dst, Path(_tmp) / "lauf", {p.name: p for p in blk})
        (cache / "abschluss.json").write_text(json.dumps(_ber, indent=2), encoding="utf-8")
    _, raw = layout_spawns(roads, "start")
    app, allp = teleports.write_app(dests, raw, to_ac, layout_of_dest, list(L))
    (dst / "teleports_csp_extra_options.ini").write_text(teleports.server_snippet(allp, to_ac), encoding="utf-8")
    print(f"Teleport-App: {len(allp)} Ziele, Track: {dst}")
    # Navi-Netz in extension/
    # (Server-Skript und Offline-App lesen es dort zuerst), Offline-App nach apps/lua (wie heidelberg_teleport)
    import navi
    if hasattr(config,"HD_MONTAGE"):
        hd_export.navi_output(navi, cache)
    navi.schreiben(roads, L)
    hd_export.copy(navi.NETZ, dst / "extension" / navi.NETZ.name)
    app_navi = teleports.AC_ROOT / "apps" / "lua" / navi.APP.name
    app_navi.mkdir(parents=True, exist_ok=True)
    for f in navi.APP.iterdir():
        hd_export.copy(f, app_navi / f.name)
    # Navi auch als App im Fahrzeugdisplay (CSP Android Auto), sofern CSP es mitbringt
    aa_apps = teleports.AC_ROOT / "extension" / "lua" / "cars" / "android_auto" / "apps"
    if aa_apps.is_dir():
        aa_navi = aa_apps / navi.APP_AA.name
        aa_navi.mkdir(exist_ok=True)
        for f in navi.APP_AA.iterdir():
            hd_export.copy(f, aa_navi / f.name)
    print(f"Navi: Netz -> {dst / 'extension'}, App -> {app_navi}, Fahrzeugdisplay -> {aa_apps if aa_apps.is_dir() else 'fehlt'}")

    if hasattr(config, "HD_MONTAGE"):
        hd_export.complete(cache.parent, selected, hd_paketbau.A)


if __name__ == "__main__":
    main()
