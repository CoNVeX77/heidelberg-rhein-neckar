"""Spawn-Punkte und Teleport-Ziele (auf Straßen gerückt) + CSP-Lua-App."""
import numpy as np
import shapely
from PIL import Image, ImageDraw

from config import AC_ROOT, TRACK_NAME

HD_BLOCKS = {}
from geo import Field

SPAWN_ADDR = (477703.0, 5473074.0)      # Startplatz 1 (UTM32 E/N), wird auf die nächste Hauptstraße gerückt
SPAWN_NAME = "Bismarckplatz"
MAIN = ("primary", "secondary", "tertiary", "trunk")

# Name, UTM E/N (ungefähr), erlaubte Straßenklassen
# Ziele gegen places.pkl, Straßennamen und
# Bahnsteige abgeglichen – acht lagen 350 bis 1.400 m daneben.
DESTINATIONS = [
    ("Bismarckplatz", 477703, 5473074, MAIN),            # Bismarckstraße am Platz (vorher in Neuenheim)
    ("Tiefgarage Bismarckgarten (Einfahrt)", 477754, 5473101, MAIN),   # Sofienstraße vor der Rampe (parkhaus.py)
    ("Theodor-Heuss-Brücke", 477700, 5473600, ("secondary", "primary")),
    ("Hauptbahnhof Heidelberg", 476565, 5472508, MAIN),  # Kurfürsten-Anlage vor dem Bahnhof
    ("Altstadt / Neckarstaden", 478183, 5473346, MAIN),  # vorher auf der Neuenheimer Seite
    ("Neuenheimer Feld", 476420, 5474330, None),
    ("Handschuhsheim Mitte", 477200, 5475030, None),     # Dossenheimer Landstraße an der Tiefburg
    ("Ziegelhausen", 482369, 5474354, MAIN),
    ("Neckargemünd", 485240, 5471433, MAIN),
    # Ortsmitte an der B 37 und Darsberg an der
    # Darsberger Straße (beide Hauptnetz, schon gebaut); Altstadt und Hangstraße nur, wenn die Ortsstraßen aktiv sind
    # (orte_roads.NS_AKTIV, Probebau build/neckarsteinach) – sonst lägen die Ziele neben der Fahrbahn
    ("Neckarsteinach", 488137, 5472815, MAIN),            # B 37 Hauptstraße am Altstadt-Eingang
    ("Darsberg", 489263, 5473943, MAIN),                  # K 36 Greiner Straße im Ort
    *([("Neckarsteinach Altstadt", 488132, 5473028, None, "Kirchenstraße"),
       ("Neckarsteinach Goethestraße", 488794, 5472288, ("residential",), "Goethestraße")]
      if __import__("orte_roads").NS_AKTIV else []),
    # Schlierbach an der B 37 und zwei Punkte am Hang (orte_roads steil)
    ("Schlierbach", 481900, 5473690, MAIN),
    ("Schlierbach Wolfsbrunnen", 481500, 5473400, ("residential",), "Schloss-Wolfsbrunnenweg"),
    ("Schlierbach Am Schlierbachhang", 482153, 5473440, ("residential",), "Am Schlierbachhang"),
    ("Schlierbach Klingelhüttenweg", 481150, 5473240, ("residential",), "Klingelhüttenweg"),
    ("Parkplatz Handschuhsheimer Feld", 476350, 5476268, ("service",), "Wiesenweg"),   # feldparkplatz.py
    ("Campbell Barracks", 477100, 5470439, ("residential",), "Am Paradeplatz"),   # Straße im Gelände (campbell.py)
    ("Messplatz Kirchheim", 476572, 5471010, ("residential",)),   # Hardtstraße direkt am Platz
    ("Leimen", 477557, 5466315, MAIN),
    ("Wiesloch", 478000, 5460200, MAIN),
    # Ortsmitte an der Durchgangsstraße und ein Punkt im Wohngebiet am Hang
    ("Horrenberg", 483990, 5458803, MAIN),
    ("Horrenberg Am Eichbaum", 484058, 5458890, ("residential",), "Am Eichbaum"),
    ("Walldorf", 474062, 5461231, MAIN),
    ("Sinsheim", 491200, 5455500, MAIN),
    ("Schwetzingen", 468800, 5470100, MAIN),
    ("Eppelheim", 473041, 5472201, MAIN),
    ("Ladenburg", 471792, 5480049, MAIN),

    ("Plankstadt", 470468, 5471195, MAIN),
    ("Oftersheim", 469723, 5468624, MAIN),
    ("Pfaffengrund", 474293, 5471726, MAIN + ("residential",)),   # mit MAIN 485 m daneben (Baumschulenweg) -> Krähenweg im Kern
    ("Mannheim Innenstadt", 461500, 5481700, MAIN),
    ("Mannheim Rheinau", 465900, 5475400, MAIN),
    ("A5 bei Heidelberg", 473600, 5471500, ("motorway",)),
    ("A5 Walldorf", 474300, 5463000, ("motorway",)),
    ("A6 bei Sinsheim", 489000, 5456800, ("motorway",)),
    # Erweiterung: Straßen dort gibt es erst mit bonfeld_roads.py; Ziel nur bei config.EXTRA_ACTIVE
    ("Bonfeld", 506844, 5451243, None),
    ("A6 Bad Rappenau", 505400, 5451650, ("motorway",)),
    # Nord-Erweiterung: B 3 / A 5 Weinheim–Laudenbach; nur innerhalb config.in_map
    ("Weinheim", 475800, 5488800, MAIN),
    ("Hemsbach", 475250, 5493000, MAIN),
    ("Laudenbach", 474900, 5495500, MAIN),
    ("A5 Weinheim", 473300, 5489700, ("motorway",)),
    # Ost-Erweiterung Stufe 1: Neckartal / Eberbach; Mittelpunkte aus places.pkl
    ("Eberbach", 498951, 5478986, MAIN),
    ("Zwingenberg", 502939, 5474056, MAIN),
    ("Neckargerach", 505138, 5471961, MAIN),
    ("Waldbrunn / Katzenbuckel", 505687, 5479084, MAIN),   # Strümpfelbrunn am Fuß des Katzenbuckels
    # Ost-Erweiterung Stufe 2: Kraichgau / Neckar bei Obrigheim;
    # nur Orte innerhalb der Stufe-2-Blöcke, Mittelpunkte aus places.pkl (build/ost2/teleport_orte.log)
    ("Neckarbischofsheim", 497160, 5459968, MAIN),
    ("Helmstadt", 498313, 5463570, MAIN),
    ("Aglasterhausen", 499190, 5466981, MAIN),
    ("Binau", 504236, 5468383, MAIN),
    ("Hüffenhardt", 506017, 5459796, MAIN),
    ("Obrigheim", 506532, 5466641, MAIN),
    ("Neckarelz", 507637, 5465443, MAIN),
    ("Bad Rappenau", 507371, 5454063, MAIN),
    # Mosbach-Kern liegt östlich der Genauigkeitsgrenze -> Ortsteil Diedesheim;
    # dazu Ziele im Nordteil von Stufe 2 (Odenwald), Mittelpunkte aus places.pkl
    ("Mosbach-Diedesheim", 507890, 5466530, MAIN),
    ("Reichenbuch", 507055, 5471237, MAIN),
    ("Mülben", 507016, 5479063, MAIN),
    ("Weisbach", 507617, 5476965, MAIN),
    ("Hebstahl", 500753, 5484354, MAIN),
    ("Friedrichsdorf", 503813, 5485194, MAIN),
    ("Gammelsbach", 497430, 5485700, MAIN),
    ("A656 Mannheim–Heidelberg", 469250, 5477310, ("motorway",)),
    # Einstieg in die große Runde um die Karte (rundkurs.py), nächster Punkt zu Heidelberg
    ("Große Runde (Einstieg L 596)", 480280, 5481117, MAIN),
    # Zeitstrecke L 596 (zeitstrecke.py) – je 60 m vor der Flaggenlinie
    ("Zeitstrecke Start Ziegelhausen", 482368, 5474013, ("secondary",)),
    ("Zeitstrecke Start Wilhelmsfeld", 482108, 5479639, ("secondary",)),
    # Zeitstrecken Weißer Stein und Königstuhl (zeitstrecke.py) – je 60 m vor der Flaggenlinie; Klasse + Straßenname,
    # damit _snap auf der Bergstraße bleibt (Weißer Stein: unclassified)
    ("Zeitstrecke Weißer Stein Start unten", 477216, 5477546, ("unclassified",), "Hauptweg"),
    ("Zeitstrecke Weißer Stein Start oben", 479948, 5477791, ("unclassified",), "Am Weißen Stein"),
    ("Zeitstrecke Königstuhl Start unten", 478952, 5472607, ("tertiary",), "Klingenteichstraße"),
    ("Zeitstrecke Königstuhl Start oben", 480173, 5472017, ("tertiary",), "Chaisenweg"),
    # Rallye Königstuhl (rallye.py) – auf der Straße an den beiden Enden des Waldwegs
    ("Rallye Königstuhl oben", 480287, 5471933, ("tertiary",)),
    ("Rallye Königstuhl unten", 482899, 5469890, ("tertiary",)),
    # Schlösser & Burgen; Klassen None = nächste Straße beliebiger Klasse
    ("Schloss Heidelberg", 479330, 5473060, None),
    ("Heiligenberg / Michaelskloster", 478700, 5474760, None),
    ("Königstuhl Gipfel (Bergbahn)", 480252, 5472207, None),   # Straße „Königstuhl“ am Parkplatz (extra_wege)
    ("Landessternwarte Königstuhl", 480156, 5471936, None),    # Sternwartenweg
    ("Berufsfeuerwehr Heidelberg", 476091, 5471630, None),
    ("Steinsbergschule Sinsheim", 491262, 5456343, None),   # Parkplatzeinfahrt Alte Daisbacher Straße (steinsberg.py)   # Hofeinfahrt Baumschulenweg (feuerwache.py)
    ("Feuerwehr Handschuhsheim", 476757, 5474626, None),     # Zufahrt vor den Toren, Berliner Straße
    ("Stift Neuburg", 481079, 5474116, None),             # Stiftweg am Klostertor (stift_neuburg.py)
    ("Tiefburg Handschuhsheim", 477215, 5475120, None),
    # ein optionales 5. Feld filtert nach dem Straßennamen
    ("Schloss Schwetzingen", 468790, 5470140, None),
    ("Dilsberg", 488150, 5471760, None),
    ("Mannheimer Schloss", 461100, 5481250, None),
    ("Eremitage Waghäusel", 464241, 5455655, None),
]
GROUPS = {n: "Schlösser & Burgen" for n in ("Schloss Heidelberg", "Königstuhl Gipfel (Bergbahn)", "Landessternwarte Königstuhl", "Heiligenberg / Michaelskloster",
          "Tiefburg Handschuhsheim", "Schloss Schwetzingen", "Dilsberg", "Mannheimer Schloss", "Eremitage Waghäusel")}
GROUPS.update({d[0]: "Autobahn" for d in DESTINATIONS if d[3] == ("motorway",)})


def base_name(name):
    """„Bismarckplatz (Richtung Nord)“ -> „Bismarckplatz“."""
    i = name.find(" (Richtung ")
    return name[:i] if i > 0 and name.endswith(")") else name


def group_of(name):
    if name.startswith("Start"):
        return "Start"
    name = base_name(name)
    if name.startswith("Nordschleife"):
        return "Nordschleife"
    if name in RUNDE_NAMES or name.startswith("Große Runde"):
        return "Große Runde"
    return "Raster" if name in GRID_NAMES else GROUPS.get(name, "Orte")


RICHTUNGEN = ("Nord", "Nordost", "Ost", "Südost", "Süd", "Südwest", "West", "Nordwest")


def _richtung(h):
    return RICHTUNGEN[int(((h + 22.5) % 360) // 45)]


def _oneway(r):
    return r["oneway"] in ("yes", "1", "-1") or r["hw"].startswith("motorway")


def _both_ways(roads, r, s, name, classes=None, _fallback=False):
    """je Ziel zwei Einträge.
    Zweirichtungsstraße: Gegenspur desselben Wegs. Einbahn/Autobahn/getrennte Fahrbahnen: nächster gleichartiger Weg
    innerhalb 80 m mit Gegenrichtung, sonst die nächste Zweirichtungsstraße bis 300 m. Nur wenn es nichts davon gibt,
    bleibt ein Eintrag ohne Zusatz."""
    p, h = _pose(r, s)
    out = [(p, _road_height(r, p) + 0.5, h, r)]
    if not _oneway(r):
        q, _ = _pose(r, s, lane_side=-1.0)
        out.append((q, _road_height(r, q) + 0.5, (h + 180.0) % 360, r))
    else:
        pt = shapely.Point(*p)
        d0 = np.array([np.sin(np.radians(h)), np.cos(np.radians(h))])
        best = None
        for o in roads:
            if o is r or o["bridge"] or o["tunnel"] or not _oneway(o):
                continue
            if (classes and o["hw"] not in classes) or (not classes and o["hw"] != r["hw"]):
                continue
            d = o["line"].distance(pt)
            if d > 80.0 or (best is not None and d >= best[0]):
                continue
            so = o["line"].project(pt)
            if not (2.0 < so < o["line"].length - 2.0):
                continue
            _, ho = _pose(o, so)
            if np.dot(d0, [np.sin(np.radians(ho)), np.cos(np.radians(ho))]) < -0.7:
                best = (d, o, so)
        if best is not None:
            q, hq = _pose(best[1], best[2])
            out.append((q, _road_height(best[1], q) + 0.5, hq, best[1]))
    if len(out) == 1 and not _fallback:
        # Einbahnstraße ohne Gegenfahrbahn (Altstadt, Mannheimer Quadrate …): nächste Zweirichtungsstraße bis 300 m
        pt = shapely.Point(*p)
        cl = classes or MAIN + ("unclassified", "residential")
        best = None
        for o in roads:
            if o["bridge"] or o["tunnel"] or _oneway(o) or o["hw"] not in cl or o["line"].length < 6.0:
                continue
            d = o["line"].distance(pt)
            if d < 300.0 and (best is None or d < best[0]):
                best = (d, o)
        if best is not None:
            so = float(np.clip(best[1]["line"].project(pt), 3.0, best[1]["line"].length - 3.0))
            return _both_ways(roads, best[1], so, name, classes, _fallback=True)
    if len(out) == 1:
        return [(name, out[0][0], out[0][1], out[0][2])]
    return [(f"{name} (Richtung {_richtung(hh)})", pp, zz, hh) for pp, zz, hh, _ in out]


def _snap(roads, x, y, classes=None, name=None, maxd=1500):
    p = shapely.Point(x, y)
    best = None
    for r in roads:
        if r["bridge"] or r["tunnel"]:
            continue
        if name and r["name"] != name:
            continue
        if classes and r["hw"] not in classes:
            continue
        d = r["line"].distance(p)
        if d < maxd and (best is None or d < best[0]):
            best = (d, r)
    return None if best is None else best[1]


def _pose(r, s, lane_side=1.0):
    L = r["line"]
    s = float(np.clip(s, 1.0, L.length - 1.0))
    a = np.array(L.interpolate(s - 1).coords[0])
    b = np.array(L.interpolate(s + 1).coords[0])
    d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    right = np.array([d[1], -d[0]])
    oneway = r["oneway"] in ("yes", "1") or r["hw"].startswith("motorway")
    off = 0.0 if oneway and r["hw"].startswith("motorway") else (r["w"] / 4 if not oneway else 0.0)
    if r["hw"].startswith("motorway"):
        off = -(r["w"] / 2 - 0.75 - 3.75 * 1.5)     # mittlere/rechte Spur
    p = np.array(L.interpolate(s).coords[0]) + right * off * lane_side
    heading = float(np.degrees(np.arctan2(d[0], d[1])) % 360)
    return p, heading


def _height(p):
    f = Field(p[0] - 10, p[1] - 10, p[0] + 10, p[1] + 10, smooth=1.5)
    return float(f(p[0:1], p[1:2])[0])


# --- Teleport-Höhe von der gebauten Fahrbahn statt vom Gelände (DGM). Auf Dämmen/Brückenrampen lag
# das Ziel sonst unter der Fahrbahn und man fiel durch die Karte (A656 Mannheim–Heidelberg: 4 m zu tief).
_BLOCK_CACHE = {}


def _block_road_tris(e, n):
    from config import BUILD
    from kn5_read import read
    key = (e, n)
    if key not in _BLOCK_CACHE:
        f = HD_BLOCKS.get(f"block_{e}_{n}.kn5", BUILD / "kn5" / f"block_{e}_{n}.kn5")
        tris = []
        if f.exists():
            _, _, meshes, _ = read(f)
            for m in meshes:
                if m["name"].startswith(("1ROAD", "1PIT")):
                    V = np.asarray(m["v"])[:, :3]
                    tris.append(V[np.asarray(m["i"]).reshape(-1, 3)])
        _BLOCK_CACHE[key] = np.vstack(tris) if tris else np.zeros((0, 3, 3))
    return _BLOCK_CACHE[key]


def surface_height(p, guess):
    """Höhe (UTM/NHN) der gebauten Fahrbahn bei p; bei mehreren Ebenen die zu guess nächste. None ohne Treffer."""
    from config import ORIGIN_E, ORIGIN_N
    BASE_H = 100.0                                        # wie build.BASE_H (AC-y = NHN - 100)
    ke, kn = int(p[0] // 1000), int(p[1] // 1000)
    T = _block_road_tris(ke - (0 if ke % 2 else 1), kn - (kn % 2))
    x, z = p[0] - ORIGIN_E, -(p[1] - ORIGIN_N)
    sel = (T[:, :, 0].min(1) <= x) & (T[:, :, 0].max(1) >= x) & (T[:, :, 2].min(1) <= z) & (T[:, :, 2].max(1) >= z)
    hits = []
    for a, b, c in T[sel]:
        v0, v1 = b - a, c - a
        d = v0[0] * v1[2] - v1[0] * v0[2]
        if abs(d) < 1e-9:
            continue
        u = ((x - a[0]) * v1[2] - v1[0] * (z - a[2])) / d
        w = (v0[0] * (z - a[2]) - (x - a[0]) * v0[2]) / d
        if u >= -1e-6 and w >= -1e-6 and u + w <= 1 + 1e-6:
            hits.append(float(a[1] + u * v0[1] + w * v1[1]) + BASE_H)
    if not hits:
        return None
    return min(hits, key=lambda h: abs(h - guess))


def _road_height(r, p):
    """Teleport-Höhe: gebaute Fahrbahn, Schätzung über das Straßenprofil; sonst Gelände."""
    from roads import road_profile
    xy, zp = road_profile(r)
    st = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    guess = float(np.interp(r["line"].project(shapely.Point(*p)), st, zp))
    h = surface_height(p, guess)
    return h if h is not None else max(guess, _height(p))


EXTRA_PIT_LOT = 24975167                 # Parkplatz Neuenheimer Feld (19.400 m², OSM) für Plätze 21–100
EXTRA_PIT_EXIT = (476134, 5474420)


def spawn_lot(poly, exit_xy, n, rows_gap=7.0, cols_gap=3.4, margin=2.6, allow_fewer=False):
    """Startplätze im Raster auf einer beliebigen Fläche, Blick zur Ausfahrt; Höhe von der gebauten Fahrbahn."""
    lot = max(getattr(poly, "geoms", [poly]), key=lambda q: q.area)
    xy = np.array(lot.minimum_rotated_rectangle.exterior.coords)[:4]
    e1, e2 = xy[1] - xy[0], xy[2] - xy[1]
    ax = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
    ax = ax / np.linalg.norm(ax)
    c = np.array(lot.centroid.coords[0])
    if np.dot(np.array(exit_xy) - c, ax) < 0:
        ax = -ax
    side = np.array([ax[1], -ax[0]])
    inner = lot.buffer(-margin)
    cand = []
    for i in range(-60, 61):
        for j in range(-60, 61):
            p = c + ax * i * rows_gap + side * j * cols_gap
            corners = [p + ax * a + side * b for a in (-2.4, 2.4) for b in (-1.1, 1.1)]
            if all(inner.contains(shapely.Point(*q)) for q in corners):
                cand.append(p)
    cand.sort(key=lambda p: np.hypot(*(p - np.array(exit_xy))))
    if len(cand) < n and not allow_fewer:
        raise RuntimeError(f"Fläche bietet nur {len(cand)} Startplätze, gebraucht {n}")
    heading = float(np.degrees(np.arctan2(ax[0], ax[1])) % 360)
    out = []
    for p in cand[:n]:
        g = _height(p)
        h = surface_height(p, g)
        out.append((p, (h if h is not None else g) + 0.3, heading))
    return out


_ANY = {}


def surface_any(p, guess):
    """Höhe irgendeiner befahrbaren Physikfläche (Straße, Gras, Weg) bei p; nächste zu guess. None ohne Treffer."""
    from config import BUILD, ORIGIN_E, ORIGIN_N
    from kn5_read import read
    ke, kn = int(p[0] // 1000), int(p[1] // 1000)
    key = (ke - (0 if ke % 2 else 1), kn - (kn % 2))
    if key not in _ANY:
        f = HD_BLOCKS.get(f"block_{key[0]}_{key[1]}.kn5", BUILD / "kn5" / f"block_{key[0]}_{key[1]}.kn5")
        T = []
        if f.exists():
            _, _, meshes, _ = read(f)
            T = [np.asarray(m["v"])[:, :3][np.asarray(m["i"]).reshape(-1, 3)] for m in meshes
                 if m["name"][:1].isdigit() and "WALL" not in m["name"].upper()]
        _ANY[key] = np.vstack(T) if T else np.zeros((0, 3, 3))
    T = _ANY[key]
    x, z = p[0] - ORIGIN_E, -(p[1] - ORIGIN_N)
    sel = (T[:, :, 0].min(1) <= x) & (T[:, :, 0].max(1) >= x) & (T[:, :, 2].min(1) <= z) & (T[:, :, 2].max(1) >= z)
    hits = []
    for a, b, c in T[sel]:
        v0, v1 = b - a, c - a
        d = v0[0] * v1[2] - v1[0] * v0[2]
        if abs(d) < 1e-9:
            continue
        u = ((x - a[0]) * v1[2] - v1[0] * (z - a[2])) / d
        w = (v0[0] * (z - a[2]) - (x - a[0]) * v0[2]) / d
        if u >= -1e-6 and w >= -1e-6 and u + w <= 1 + 1e-6:
            hits.append(float(a[1] + u * v0[1] + w * v1[1]) + 100.0)
    return min(hits, key=lambda h: abs(h - guess)) if hits else None


def home_spawn(roads):
    """Startplatz 1 am rechten Fahrbahnrand der nächsten Hauptstraße bei SPAWN_ADDR."""
    r = _snap(roads, *SPAWN_ADDR, classes=MAIN, maxd=200)
    if r is None:
        raise RuntimeError("Keine Hauptstraße bei SPAWN_ADDR gefunden")
    p, h = _pose(r, r["line"].project(shapely.Point(*SPAWN_ADDR)))
    g = _height(p)
    z = surface_any(p, g)
    return (p, (z if z is not None else g) + 0.3, h)


def map_pits(n, blocks, start_xy, min_sep=900.0):
    """Ein Startplatz je öffentlichem Parkplatz, über die Karte gestreut (Mindestabstand min_sep, wird bei Bedarf
    halbiert), nur in Detailblöcken des Layouts; sortiert nach Entfernung zu start_xy."""
    import pickle
    from config import OSM_DIR
    A = pickle.load(open(OSM_DIR / "areas.pkl", "rb"))
    lots = []
    for r in A["parking"]:
        if r.get("access") in ("private", "no") or r.get("covered") == "yes" or r.get("layer", "").startswith("-"):
            continue
        g = shapely.from_wkb(r["wkb"])
        if g.area < 700:
            continue
        c = g.representative_point()
        ke, kn = int(c.x // 1000), int(c.y // 1000)
        if (ke - (0 if ke % 2 else 1), kn - (kn % 2)) not in blocks:
            continue
        lots.append((g, np.array([c.x, c.y])))
    rng = np.random.default_rng(7)
    rng.shuffle(lots)
    out, chosen, sep = [], [], min_sep
    while len(out) < n and sep > 50:
        for g, c in lots:
            if len(out) >= n:
                break
            if any(np.hypot(*(c - q)) < sep for q in chosen):
                continue
            try:
                ex = np.array(g.exterior.coords[0]) if g.geom_type == "Polygon" else c
                cand = spawn_lot(g, ex, 1, allow_fewer=True)
            except Exception:
                continue
            if not cand:
                continue
            p, _, hd = cand[0]
            gz = _height(p)
            z = surface_any(p, gz)
            if z is None:
                continue
            chosen.append(c)
            out.append((p, z + 0.3, hd))
        sep /= 2
    out.sort(key=lambda t: np.hypot(*(t[0] - np.array(start_xy))))
    if len(out) < n:
        raise RuntimeError(f"nur {len(out)} Parkplatz-Startplätze im Layout")
    return out[:n]


def extra_pits(n, per_lot=12):
    """Plätze auf echte öffentliche
    Parkplätze (OSM, asphaltiert = in paved_extra) verteilen, nach Entfernung zum Startplatz, höchstens per_lot je Platz."""
    import pickle
    from config import DATA, OSM_DIR
    A = pickle.load(open(OSM_DIR / "areas.pkl", "rb"))
    pe = shapely.from_wkb((DATA / "osm" / "paved_extra.wkb").read_bytes())
    startplatz = shapely.from_wkb((DATA / "osm" / "paved_spawn.wkb").read_bytes())
    lots = []
    for r in A["parking"]:
        if r.get("access") in ("private", "no") or r.get("covered") == "yes" or r.get("layer", "").startswith("-"):
            continue
        g = shapely.from_wkb(r["wkb"])
        if g.area < 600 or g.intersects(startplatz.buffer(2)) or g.intersection(pe).area < 0.95 * g.area:
            continue
        lots.append((g.distance(startplatz), g))
    lots.sort(key=lambda t: t[0])
    out = []
    for _, g in lots:
        if len(out) >= n:
            break
        try:
            ex = np.array(g.exterior.coords[0]) if g.geom_type == "Polygon" else np.array(g.centroid.coords[0])
            out += spawn_lot(g, ex, min(per_lot, n - len(out)), allow_fewer=True)
        except Exception:
            continue
    if len(out) < n:
        raise RuntimeError(f"nur {len(out)} Zusatzplätze gefunden")
    return out[:n]


def spawn_on_road(roads, x, y, classes, n_pits, spacing=12.0):
    """Startplätze hintereinander auf der nächstgelegenen Straße der Klassen (in Fahrtrichtung)."""
    r = _snap(roads, x, y, classes=classes)
    s0 = r["line"].project(shapely.Point(x, y))
    s0 = float(np.clip(s0, n_pits * spacing + 5, r["line"].length - 5)) if r["line"].length > n_pits * spacing + 10 else s0
    out = []
    for i in range(n_pits):
        p, h = _pose(r, s0 - i * spacing)
        out.append((p, _height(p) + 0.3, h))
    return out


GRID_M = 4000.0          # Rasterweite der zusätzlichen Teleports
GRID_MIN_DIST = 1500.0   # Mindestabstand zu benannten Zielen und untereinander
GRID_NAMES = set()


def _place_name(places, x, y, used):
    """Name aus nächstem Ort + Himmelsrichtung (z. B. 'Wiesloch Süd')."""
    if not places:
        return f"E{x / 1000:.0f} N{y / 1000:.0f}"
    rank = {"city": 3500, "town": 2500, "village": 1500, "suburb": 1200, "quarter": 900, "hamlet": 800,
            "neighbourhood": 500}
    best = min(places, key=lambda q: np.hypot(q[2] - x, q[3] - y) - rank.get(q[1], 500))
    dx, dy = x - best[2], y - best[3]
    name = best[0]
    if np.hypot(dx, dy) > 700:
        a = (np.degrees(np.arctan2(dx, dy)) + 360) % 360
        name += " " + ["Nord", "Nordost", "Ost", "Südost", "Süd", "Südwest", "West", "Nordwest"][int((a + 22.5) // 45) % 8]
    base, i = name, 2
    while name in used:
        name = f"{base} {i}"
        i += 1
    return name


def grid_destinations(roads, taken):
    """Zusätzliche Ziele im 4-km-Raster, jeweils auf die nächste Hauptstraße gerückt."""
    import pickle
    from config import E_MIN, E_MAX, N_MIN, N_MAX, OSM_DIR
    p = OSM_DIR / "places.pkl"
    places = pickle.load(open(p, "rb")) if p.exists() else []
    classes = MAIN + ("unclassified", "residential")
    pos = [np.asarray(q, float) for q in taken]
    used = set()
    out = []
    for x in np.arange(E_MIN * 1000 + GRID_M / 2, E_MAX * 1000, GRID_M):
        for y in np.arange(N_MIN * 1000 + GRID_M / 2, N_MAX * 1000, GRID_M):
            r = _snap(roads, x, y, classes=classes, maxd=GRID_M * 0.45)
            if r is None:
                continue
            sp = r["line"].project(shapely.Point(x, y))
            pt, h = _pose(r, sp)
            if any(np.hypot(*(pt - q)) < GRID_MIN_DIST for q in pos):
                continue
            name = _place_name(places, pt[0], pt[1], used)
            used.add(name)
            pos.append(pt)
            out += _both_ways(roads, r, sp, name, classes)          # beide Fahrtrichtungen
    out.sort(key=lambda t: t[0])
    GRID_NAMES.update(base_name(n) for n, *_ in out)
    return out


RUNDE_M = 8000.0


def runde_destinations(roads, taken, rr=None):
    """Teleports alle RUNDE_M entlang der großen Runde (runde.json), je beide Fahrtrichtungen, Gruppe „Große Runde“.
    Punkt liegt auf einem Wegstück der Runde (nicht Brücke/Tunnel), Name: „Runde km N · nächster Ort“."""
    import json
    import pickle
    from config import OSM_DIR
    from runde_linie import linie
    if rr is None:                            # alle aktiven Runden (runden.py)
        import runden
        out = []
        for rr in runden.aktive():
            out += runde_destinations(roads, list(taken) + [q[1] for q in out], rr)
        return out
    f, vor = rr["datei"], "Ostrunde" if rr["kennung"] == "ost" else "Runde"
    if not f.exists():
        return []
    rk = json.loads(f.read_text(encoding="utf-8"))
    ids = {int(k[0]) for k in rk["kanten"]}
    cand = [r for r in roads if r["id"] in ids and not r["bridge"] and not r["tunnel"]]
    tree = shapely.STRtree([r["line"] for r in cand])
    xy = linie(roads, datei=f)
    if xy is None or not cand:
        return []
    ring = shapely.LineString(xy)
    p = OSM_DIR / "places.pkl"
    places = pickle.load(open(p, "rb")) if p.exists() else []
    pos = [np.asarray(q, float) for q in taken]
    out, used = [], set()
    for st in np.arange(RUNDE_M / 2, ring.length, RUNDE_M):
        for shift in (0.0, 150.0, -150.0, 300.0, -300.0):          # Brücken, Tunnel, Kreuzungen überspringen
            pt = ring.interpolate(float(st + shift))
            j = tree.query(pt, predicate="dwithin", distance=25.0)
            if len(j) == 0:
                continue
            r = min((cand[i] for i in j), key=lambda r: r["line"].distance(pt))
            sp = r["line"].project(pt)
            if 4.0 < sp < r["line"].length - 4.0:
                break
        else:
            continue
        q, _ = _pose(r, sp)
        if any(np.hypot(*(q - o)) < 600.0 for o in pos):
            continue
        name = f"{vor} km {st / 1000:.0f} · " + _place_name(places, q[0], q[1], used)
        used.add(name)
        pos.append(q)
        RUNDE_NAMES.add(name)
        out += _both_ways(roads, r, sp, name, None)
    return out


RUNDE_NAMES = set()


def destinations(roads):
    res = []
    from config import in_map
    for name, x, y, cls, *street in DESTINATIONS:
        if not in_map(x, y):                       # Erweiterung (Bonfeld/A 6) noch nicht aktiv
            continue
        r = _snap(roads, x, y, classes=cls, name=street[0] if street else None, maxd=1500 if cls else 400)
        if r is None:
            print(f"Teleport-Ziel ohne Straße: {name}")
            continue
        res += _both_ways(roads, r, r["line"].project(shapely.Point(x, y)), name, cls)   # Hockenheim: der geprüfte Boxenplatz liegt auf der separaten GP-Geometrie.
    from config import BUILD, ORIGIN_E, ORIGIN_N
    logic = BUILD / 'hockenheim' / 'package' / 'hockenheim_logic.kn5'
    if logic.exists():
        from kn5_read import read
        matrix = dict(read(logic)[3]).get('AC_PIT_0')
        if matrix is not None:
            x, y, z = matrix[3, :3]
            h = np.degrees(np.arctan2(matrix[2, 0], -matrix[2, 2])) % 360
            res.append(('Hockenheimring Boxengasse', np.array([x + ORIGIN_E, ORIGIN_N - z]), y + 100, h))
    try:                                     # Drift-Gelände am Hockenheimring (drift.py)
        import drift
        if (BUILD / "drift.kn5").exists():
            res.append(drift.teleport())
    except Exception as ex:                  # noqa: BLE001
        print("Drift-Teleport nicht gesetzt:", ex)
    # Ziel der Zusatzstufe Reichartshausen. load_roads() kennt deren Straßen nicht, die Höhe kommt aus dem fertigen Belag.
    # Ohne diesen Eintrag ginge es beim Vollbau verloren (make_track.py schreibt die Teleportdatei nach hd_abschluss neu).
    import json
    from pathlib import Path
    for q in json.loads((Path(__file__).with_name("reichartshausen") / "teleports.json").read_text(encoding="utf-8")):
        x, y, z = q["pos"]
        if in_map(x + ORIGIN_E, ORIGIN_N - z):
            res.append((q["name"], np.array([x + ORIGIN_E, ORIGIN_N - z]), y + 100, -q["heading"] % 360))
    import nordschleife                      # Nordschleife, Tunnel ab L 535
    res += nordschleife.ziele()
    res += runde_destinations(roads, [q[1] for q in res])          # Punkte entlang der großen Runde
    names = {base_name(n) for n, *_ in res}
    grid = [g for g in grid_destinations(roads, [q[1] for q in res]) if base_name(g[0]) not in names]
    return res + grid


LUA = r'''-- Heidelberg Teleport – automatisch erzeugt
local TRACK = '%TRACK%'
local DEST = {
%DEST%
}
local okL, LAYOUT = pcall(ac.getTrackLayout)
if not okL or LAYOUT == nil then LAYOUT = '' end
local function inLayout(d)
  if LAYOUT == '' or d[4] == nil then return true end
  for _, l in ipairs(d[4]) do if l == LAYOUT then return true end end
  return false
end
local store = ac.storage({ custom = '' })
local custom = {}
if store.custom ~= '' then
  local ok, t = pcall(stringify.parse, store.custom)
  if ok and type(t) == 'table' then custom = t end
end
local function saveCustom() store.custom = stringify(custom, true) end
local flip = false

local function teleport(pos, dir)
  local d = flip and -dir or dir
  physics.setCarVelocity(0, vec3())
  physics.setCarPosition(0, pos, d)
end

function script.windowMain(dt)
  if ac.getTrackID() ~= TRACK then
    ui.text('Nur für die Strecke "Heidelberg – Rhein-Neckar".')
    return
  end
  if not physics.allowed() then
    ui.textColored('Teleport geht nur offline (Practice).', rgbm(1, 0.6, 0.2, 1))
  end
  local w = ui.availableSpaceX()
  ui.childWindow('ziele', vec2(w, 430), function()
    local w2 = ui.availableSpaceX()
    local grp = nil
    for _, d in ipairs(DEST) do
      if inLayout(d) then
        if d[5] ~= grp then
          grp = d[5]
          ui.textColored(grp, rgbm(1, 0.85, 0.4, 1))
        end
        if ui.button(d[1], vec2(w2, 0)) then teleport(d[2], d[3]) end
      end
    end
  end)
  if #custom > 0 then
    ui.separator()
    ui.text('Eigene Punkte')
  end
  for i, c in ipairs(custom) do
    if ui.button(c.n .. '##c' .. i, vec2(w - 32, 0)) then
      teleport(vec3(c.x, c.y, c.z), vec3(c.dx, 0, c.dz))
    end
    ui.sameLine()
    if ui.button('X##d' .. i, vec2(26, 0)) then
      table.remove(custom, i)
      saveCustom()
      break
    end
  end
  ui.separator()
  if ui.button('Position speichern', vec2(w, 0)) then
    local car = ac.getCar(0)
    table.insert(custom, { n = 'Punkt ' .. (#custom + 1), x = car.position.x, y = car.position.y + 0.5,
      z = car.position.z, dx = car.look.x, dz = car.look.z })
    saveCustom()
  end
  if ui.checkbox('Ankunft 180° gedreht', flip) then flip = not flip end
end
'''

MANIFEST = """[ABOUT]
NAME = Heidelberg Teleport
AUTHOR = heidelberg-rhein-neckar
VERSION = 1.0
DESCRIPTION = Teleport-Ziele für die Strecke Heidelberg – Rhein-Neckar

[CORE]
LAZY = FULL

[WINDOW_...]
ID = main
NAME = Heidelberg Teleport
ICON = icon.png
FUNCTION_MAIN = windowMain
SIZE = 300, 640
"""


def _dir(h):
    a = np.radians(h)
    return np.sin(a), -np.cos(a)        # AC: x = Ost, z = -Nord


def write_app(dests, spawn, to_ac, layout_of=None, all_layouts=()):
    app = AC_ROOT / "apps" / "lua" / "heidelberg_teleport"
    app.mkdir(parents=True, exist_ok=True)
    lines = []
    start = f"Start: {SPAWN_NAME}"
    allp = [(start, spawn[0][0], spawn[0][1], spawn[0][2])] + [(n, p, z, h) for n, p, z, h in dests]
    layout_of = dict(layout_of or {})
    layout_of[start] = [l for l in all_layouts if l != "autobahn"] or None
    for name, p, z, h in allp:
        a = to_ac(np.array([p[0]]), np.array([p[1]]), np.array([z]))[0]
        dx, dz = _dir(h)
        ls = layout_of.get(name)
        lay = "{" + ", ".join(f"'{x}'" for x in ls) + "}" if ls else "nil"
        lines.append(f"  {{ '{name}', vec3({a[0]:.2f}, {a[1]:.2f}, {a[2]:.2f}), vec3({dx:.4f}, 0, {dz:.4f}), {lay}, "
                     f"'{group_of(name)}' }},")
    (app / "heidelberg_teleport.lua").write_text(
        LUA.replace("%TRACK%", TRACK_NAME).replace("%DEST%", "\n".join(lines)), encoding="utf-8")
    (app / "manifest.ini").write_text(MANIFEST, encoding="utf-8")
    ic = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(ic)
    d.ellipse([8, 8, 56, 56], outline=(255, 255, 255, 255), width=5)
    d.polygon([(32, 14), (44, 40), (32, 34), (20, 40)], fill=(255, 255, 255, 255))
    ic.save(app / "icon.png")
    return app, allp


def server_snippet(allp, to_ac):
    """[TELEPORT_DESTINATIONS] für AssettoServer/CSP extra options (ComfyMap).

    CSP-Heading = -Kompasskurs (vgl. ComfyMap headingFromDir3), Bereich -180..180.
    """
    out = ["[TELEPORT_DESTINATIONS]"]
    for i, (name, p, z, h) in enumerate(allp):
        a = to_ac(np.array([p[0]]), np.array([p[1]]), np.array([z]))[0]
        out += [f"POINT_{i} = {name}", f"POINT_{i}_POS = {a[0]:.2f}, {a[1]:.2f}, {a[2]:.2f}",
                f"POINT_{i}_HEADING = {(180 - h) % 360 - 180:.0f}", f"POINT_{i}_GROUP = {group_of(name)}", ""]
    return "\n".join(out) + "\n"
