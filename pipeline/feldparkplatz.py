"""Parkplatz im Handschuhsheimer Feld mit Durchstich Wiesenweg – L 531.

dann Foto der Karte (Ende des Wiesenwegs zwischen Dossenheim und Handschuhsheim) und „Wiesenweg + Durchstich“.

  Durchstich   Der asphaltierte Feldweg „Wiesenweg“ (OSM track 133673797, 344 m) wird als 6 m breite Straße gebaut und am
               Nordende 10 m weiter auf den vorhandenen Knoten der L 531 (Weg 322133297) geführt. In echt endet er kurz
               vor der Landstraße – der Anschluss ist erfunden.
  Parkplatz    96 x 42 m westlich des Wegs, 3 m Grünstreifen, zwei 8 m breite Zufahrten (+ Rampe zur Feldseite, 8.12.); vier Reihen zu 25 Buchten
               (6,0 x 3,2 m), zwei Fahrgassen 8 m. Fläche als geneigte Ebene (flat_areas), Asphalt mit Fahrbahnphysik
               (build._paved_extra_for), Schuppen des Gebäudemodells darauf entfallen (lod2_mask), baumfrei (build_trees).
  Startplätze  99 Buchten = Plätze 2–100 (make_track.layout_spawns), Wagen mit der Front zur Fahrgasse.
  Laternen 12 Masten wie lamps.py (Rohrmast, Ausleger, Leuchtenkopf, Glas; nur sichtbar, keine
               Kollision): 4 Doppelausleger auf der Kopflinie der Mittelreihen (v = 27), je 4 Einzelausleger an den
               Außenkanten (v = 6,5 / 47,5), alle auf Buchten-Trennlinien u = 18 + 3,2·k (k = 3, 9, 16, 22), Lichtpunkt
               ~8 m. Eigene Materialien fp_lamp_*; ext_config() liefert [LIGHT_SERIES_...] mit POSITION_n aus
               build/feldparkplatz_lichter.json (von bau geschrieben) + Leuchtenglas nachts, Einhängung in
               make_track.write_ext_config.

    python feldparkplatz.py plan     Ebene aus dem Geländemodell, Gebäude auf der Fläche, Lageplan build/perf/parkplatz/plan.jpg
    python feldparkplatz.py bau      nach dem Blockbau (475_5476): Buchtenlinien + Laternen -> build/feldparkplatz.kn5
Daten: © OpenStreetMap-Mitwirkende (ODbL).
"""
import sys

import numpy as np
import shapely

from config import BUILD

WEG_ID = 133673797
WEG_W = 5.5                  # 6 m ginge nicht: Garage und Halle bei E476303 N5476355 stehen 3,0 m neben der Achse
# Feldweg (tracks.pkl) + letzter Punkt = Knoten der L 531
WEG_NODES = [35487071, 269185726, 1286563719, 269185724, 269185722, 269185720, 269185717, 1471291484, -1000000000138810]
WEG_XY = [(476385.7, 5476209.6), (476338.9, 5476285.8), (476316.0, 5476329.5), (476312.6, 5476334.7), (476285.9, 5476366.7),
          (476265.5, 5476393.2), (476239.6, 5476442.5), (476209.5, 5476504.2), (476205.5, 5476513.4)]
BLOCK = (475, 5476)
TILE = (476, 5476)

A, B = np.array(WEG_XY[0]), np.array(WEG_XY[1])
T = (B - A) / np.linalg.norm(B - A)          # Wegrichtung (Nordwest)
NL = np.array([-T[1], T[0]])                 # links davon (Südwest, ins Feld)
U0, U1 = 10.0, 106.0                         # längs des Wegs ab dem Wegende
V0, V1 = 6.0, 48.0                           # quer ab Wegachse
GASSE = 8.0
BUCHT_L, BUCHT_B = 6.0, 3.2
N_BUCHT = 25
REIHEN = ((10.0, +1), (24.0, -1), (30.0, +1), (44.0, -1))      # (Mitte quer, Front zeigt nach +v / -v)
# Ebene z = z0 + gx·(E − e0) + gy·(N − n0), aus dem Geländemodell (python feldparkplatz.py plan)
PLANE = (476385.7, 5476209.6, 109.50, 0.021303, 0.013084)   # am Weg 109,5 m (Weghöhe), 2,5 % Quergefälle ins Feld

# Laternen. Masten nur auf Buchten-Trennlinien (u = 18 + 3,2·k) – Mitte auf der gemeinsamen Kopflinie der
# Reihen 2/3, außen auf dem 1-m-Streifen zwischen Plattenrand und Buchtende (Buchten reichen von v = 7 bis 47).
LAMP_K = (3, 9, 16, 22)                       # Trennlinien -> u = 27,6 / 46,8 / 69,2 / 88,4 (Abstand 19,2–22,4 m)
LAMP_ROWS = ((27.0, (+1, -1)), (6.5, (+1,)), (47.5, (-1,)))   # (v, Ausleger quer: +v ins Feld / -v zum Weg)
LAMP_H, LAMP_ARM, LAMP_L = 7.85, 1.4, 0.80    # Mast, Ausleger, Leuchte -> Glas auf ~8,0 m über der Fläche
MAT_POLE, MAT_HEAD, MAT_GLOW = "fp_lamp_pole", "fp_lamp_head", "fp_lamp_glow"
LICHTER = BUILD / "feldparkplatz_lichter.json"
_LIGHT_PARAMS = """DIRECTION = 0, -1, 0
SPOT = 150
SPOT_SHARPNESS = 0.35
RANGE = 26
RANGE_GRADIENT_OFFSET = 0.2
FADE_AT = 250
FADE_SMOOTH = 40
COLOR = 1, 0.84, 0.64, 9
COLOR_OFF = 0
CONDITION = NIGHT_SMOOTH
"""


def uv(u, v):
    return A + T * u + NL * v


def _box(u0, u1, v0, v1):
    return shapely.Polygon([uv(u0, v0), uv(u1, v0), uv(u1, v1), uv(u0, v1)])


def platz():
    """Nur die Stellfläche (ohne Zufahrten)."""
    return _box(U0, U1, V0, V1)


def flaeche():
    """Stellfläche + beide Zufahrten bis über die Wegachse."""
    return shapely.union_all([platz(), _box(U0, U0 + GASSE, -1.0, V0 + 0.5), _box(U1 - GASSE, U1, -2.5, V0 + 0.5)])


# dritte Zufahrt von der Feldseite in die Endgasse (u = U0…U0+GASSE, dort stehen keine
# Buchten). Der Feldweg (v = 60) liegt 1,35 m über der Plattenkante -> Rampe von v = 46 bis zur Wegachse, Anfang und
# Ende auf 3 m ausgerundet, dazwischen 11,8 %. Eigene Fläche in flat_areas (nach der Platte, überschreibt sie).
RAMPE_V = (46.0, 60.0)
RAMPE_R = 3.0
RAMPE_OBEN = (109.68, -0.00875)               # Höhe des Feldwegs bei u = U0 und Quergefälle je m in u (gebaut gemessen)


def rampe():
    return _box(U0, U0 + GASSE, RAMPE_V[0], RAMPE_V[1])


def rampe_z(x, y):
    d = np.column_stack([np.asarray(x, float), np.asarray(y, float)]) - A
    u, v = d @ T, d @ NL
    L, r = RAMPE_V[1] - RAMPE_V[0], RAMPE_R
    s = np.clip(v - RAMPE_V[0], 0.0, L)
    f = np.where(s < r, s * s / (2 * r * (L - r)),
                 np.where(s <= L - r, (s - r / 2) / (L - r), 1 - (L - s) ** 2 / (2 * r * (L - r))))
    unten = plane_z(*(A[:, None] + np.outer(T, u) + np.outer(NL, np.full(len(u), RAMPE_V[0]))))
    oben = RAMPE_OBEN[0] + RAMPE_OBEN[1] * (u - U0)
    return unten + (oben - unten) * f


def plane_z(x, y):
    e0, n0, z0, gx, gy = PLANE
    return z0 + gx * (np.asarray(x, float) - e0) + gy * (np.asarray(y, float) - n0)


def flat_area():
    """Eintrag für flat_areas.AREAS (None, solange die Ebene nicht festgelegt ist)."""
    if PLANE is None:
        return None
    g = flaeche()
    return dict(name="feldparkplatz", plane=PLANE, polys=[list(g.exterior.coords)])


def extra_roads(roads):
    if any(r["id"] == WEG_ID for r in roads):
        return []
    return [dict(id=WEG_ID, hw="service", xy=np.array(WEG_XY, float), nodes=list(WEG_NODES), name="Wiesenweg", ref="",
                 lanes="2", width=WEG_W, oneway="no", bridge=False, tunnel=False, layer=0, surface="asphalt", junction="",
                 brf=None, fsz=None)]


def lod2_mask(ke, kn, c):
    """Gebäude des amtlichen Modells auf der Fläche (Schuppen, Folienhäuser) – Aufruf aus build.add_buildings."""
    if (ke, kn) != TILE or len(c) == 0:
        return np.zeros(len(c), bool)
    return shapely.contains_xy(flaeche().buffer(5.0), c[:, 0], c[:, 1])


def frei_flaeche():
    """Fläche, die build_trees baumfrei hält."""
    return shapely.union_all([flaeche(), rampe()]).buffer(4.0)


def buchten():
    """[(Mitte xy, Frontrichtung als Einheitsvektor)] – 100 Buchten, Reihe für Reihe."""
    out = []
    for vm, sg in REIHEN:
        for i in range(N_BUCHT):
            out.append((uv(U0 + GASSE + BUCHT_B * (i + 0.5), vm), NL * sg))
    return out


def laternen():
    """[(Fußpunkt xy, [Auslegerrichtungen als Einheitsvektoren xy])] – 12 Masten."""
    out = []
    for v, sides in LAMP_ROWS:
        for k in LAMP_K:
            out.append((uv(U0 + GASSE + BUCHT_B * k, v), [NL * s for s in sides]))
    return out


BORD_B, BORD_H = 0.15, 0.12                   # Bordstein der Einfassung
HECKE_B, HECKE_H, HECKE_AB = 0.8, 1.1, 0.9    # Hecke: Breite, Höhe, Achse so weit außerhalb der Plattenkante


def einfassung():
    """-> (Bordstein-Strecken, Hecken-Strecken) als [(p, q)] in xy. Zufahrten (u = U0…U0+GASSE, U1−GASSE…U1) bleiben offen;
    der Bordstein läuft dort an beiden Seiten bis zum Fahrbahnrand des Wegs.
    Feldseite (v = V1) bei u = U0…U0+GASSE offen – Rampe zum Feldweg (rampe())."""
    b, h, rand = BORD_B / 2, HECKE_AB, WEG_W / 2 + 0.3
    bord = [(uv(U0 - b, rand), uv(U0 - b, V1 + b)), (uv(U0 + GASSE + b, V1 + b), uv(U1 + b, V1 + b)), (uv(U1 + b, V1 + b), uv(U1 + b, rand)),
            (uv(U0 + GASSE + b, rand), uv(U0 + GASSE + b, V0 - b)), (uv(U0 + GASSE + b, V0 - b), uv(U1 - GASSE - b, V0 - b)),
            (uv(U1 - GASSE - b, V0 - b), uv(U1 - GASSE - b, rand))]
    hecke = [(uv(U0 - h, V0), uv(U0 - h, V1 + h)), (uv(U0 + GASSE + 0.8, V1 + h), uv(U1 + h, V1 + h)), (uv(U1 + h, V1 + h), uv(U1 + h, V0)),
             (uv(U0 + GASSE + 2.0, V0 - h), uv(U1 - GASSE - 2.0, V0 - h))]
    return bord, hecke


def _tex_laub(S=256):
    """kachelbares Laub – dunkles Grün mit hellen und dunklen Blattflecken."""
    from PIL import Image
    r = np.random.default_rng(7)
    yy, xx = np.mgrid[0:S, 0:S]
    img = np.empty((S, S, 3), np.float32)
    img[:] = (38, 64, 30)
    for _ in range(2600):
        cx, cy, a = r.uniform(0, S), r.uniform(0, S), r.uniform(0, np.pi)
        la, lb = r.uniform(2.5, 5.0), r.uniform(1.2, 2.2)
        dx = (xx - cx + S / 2) % S - S / 2
        dy = (yy - cy + S / 2) % S - S / 2
        m = ((dx * np.cos(a) + dy * np.sin(a)) / la) ** 2 + ((-dx * np.sin(a) + dy * np.cos(a)) / lb) ** 2 < 1
        f = r.uniform(0.55, 1.75)
        img[m] = np.array((40, 72, 30)) * f + r.normal(0, 3, 3)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def _hecke_netz(p, q, boden, seed=0):
    """Hecke von p nach q: Querschnitt mit abgerundeten Schultern, je Meter leicht andere Höhe/Breite (geschnittene,
    aber nicht schnurgerade Hecke). -> Punkte (n·3, 3) in UTM je Dreieck, Normalen (UTM), UV."""
    r = np.random.default_rng(100 + seed)
    L = float(np.linalg.norm(q - p))
    t = (q - p) / L
    s = np.array([-t[1], t[0]])
    n = max(2, int(round(L / 1.0)))
    prof = [(-0.5, -0.8), (-0.5, 0.0), (-0.53, 0.55), (-0.42, 0.9), (-0.2, 1.0), (0.2, 1.0), (0.42, 0.9), (0.53, 0.55), (0.5, 0.0), (0.5, -0.8)]
    um = np.cumsum([0] + [np.hypot((a[0] - b[0]) * HECKE_B, (a[1] - b[1]) * HECKE_H) for a, b in zip(prof[:-1], prof[1:])])
    ringe = []
    for i in range(n + 1):
        c = p + t * L * i / n
        z = float(boden(c[0], c[1]))
        fh, fb = 1 + r.uniform(-0.07, 0.07), 1 + r.uniform(-0.06, 0.06)
        ringe.append([(*(c + s * a * HECKE_B * fb + t * r.uniform(-0.04, 0.04)), z + b * HECKE_H * (fh if b > 0 else 1)) for a, b in prof])
    R = np.array(ringe)
    P, U = [], []
    for i in range(n):
        for j in range(len(prof) - 1):
            a, b, c, d = R[i, j], R[i, j + 1], R[i + 1, j + 1], R[i + 1, j]
            ua, ub = L * i / n / 1.6, L * (i + 1) / n / 1.6
            P += [a, b, c, a, c, d]
            U += [(ua, um[j] / 1.6), (ua, um[j + 1] / 1.6), (ub, um[j + 1] / 1.6), (ua, um[j] / 1.6), (ub, um[j + 1] / 1.6), (ub, um[j] / 1.6)]
    for ring in (R[0], R[-1]):                                         # Stirnflächen als Fächer
        m = ring.mean(0)
        for j in range(len(prof) - 1):
            P += [m, ring[j], ring[j + 1]]
            U += [(0.5, 0.5), (ring[j][2] % 1, 0.2), (ring[j + 1][2] % 1, 0.8)]
    P = np.array(P).reshape(-1, 3, 3)
    N = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    mid = P.mean(1)
    achse = p + np.outer(np.clip((mid[:, :2] - p) @ t, 0, L), t)
    aus = np.column_stack([mid[:, :2] - achse, mid[:, 2] - (np.array([boden(x, y) for x, y in achse]) + 0.4)])
    flip = (N * aus).sum(1) < 0
    P[flip] = P[flip][:, ::-1]
    N[flip] *= -1
    U = np.array(U, np.float32).reshape(-1, 3, 2)
    U[flip] = U[flip][:, ::-1]
    return P.reshape(-1, 3), np.repeat(N, 3, axis=0), U.reshape(-1, 2)


def _lamp_geometry(base, dirs):
    """Mast wie lamps.lamp_geometry (gleiche Teile, Radien, Proportionen), aber mit 1–2 Auslegern.
    base: AC-Fußpunkt (x, y, z); dirs: Auslegerrichtungen in AC (x, z). -> {Material: [(V, N, T)]}, Glasmitten."""
    from lamps import _box, _cyl
    base = np.asarray(base, float)
    foot, top = base - [0, 1.0, 0], base + [0, LAMP_H, 0]
    rp = 0.09
    parts = {MAT_POLE: [_cyl(foot, top - [0, 0.05, 0], rp)], MAT_HEAD: [], MAT_GLOW: []}
    glas = []
    for fwd in dirs:
        f3 = np.array([fwd[0], 0.0, fwd[1]])
        tip = top + f3 * LAMP_ARM + [0, 0.15 * LAMP_ARM, 0]
        parts[MAT_POLE].append(_cyl(top - [0, 0.25, 0], tip, rp * 0.6, sides=6))
        hc = tip + f3 * (LAMP_L / 2 - 0.05)
        th = 0.12
        parts[MAT_HEAD].append(_box(hc, LAMP_L / 2, th / 2, 0.16, fwd))
        gc = hc - [0, th / 2 + 0.012, 0]
        parts[MAT_GLOW].append(_box(gc, LAMP_L / 2 - 0.06, 0.012, 0.11, fwd))
        glas.append(gc)
    return parts, glas


def ext_config():
    """CSP-Abschnitte für make_track.write_ext_config: Lichtkegel der Parkplatzlaternen + Leuchtenglas nachts.
    Gleiche Lichtparameter wie lamps.py (RANGE etwas größer, Lichtpunkt ~8 m über großer Fläche)."""
    if not LICHTER.exists():
        return ""
    import json
    pos = json.loads(LICHTER.read_text(encoding="utf-8"))
    rows = "\n".join(f"POSITION_{i} = {x:.2f}, {y - 0.05:.2f}, {z:.2f}" for i, (x, y, z) in enumerate(pos))
    return f"""
[LIGHT_SERIES_...]
; Parkplatz Handschuhsheimer Feld (feldparkplatz.py); Abschnitt MUSS auf _... oder eine Zahl enden
ACTIVE = 1
DESCRIPTION = Parkplatzlaternen Handschuhsheimer Feld, {len(pos)} Lichter
{_LIGHT_PARAMS}{rows}

[MATERIAL_ADJUSTMENT_...]
ACTIVE = 1
DESCRIPTION = Leuchtenglas Parkplatz nachts
MATERIALS = {MAT_GLOW}
KEY_0 = ksEmissive
VALUE_0 = 255, 222, 180, 0.06
VALUE_0_OFF = 0, 0, 0
CONDITION = NIGHT_SMOOTH
"""


def plaetze(n=99):
    """[(xy, z, Kurs °)] wie bismarck_spawns.plaetze(); leer, solange der Block die Fläche nicht enthält."""
    if PLANE is None:
        return []
    import teleports
    out = []
    for p, f in buchten()[:n]:
        g = float(plane_z(p[0], p[1]))
        h = teleports.surface_height(p, g)
        if h is None or abs(h - g) > 0.6:
            return []
        out.append((p, h + 0.3, float(np.degrees(np.arctan2(f[0], f[1])) % 360)))
    return out


def plan():
    import geo
    import lod2
    from PIL import Image, ImageDraw
    g = flaeche()
    x0, y0, x1, y1 = g.bounds
    gx, gy = np.meshgrid(np.arange(x0, x1, 2.0), np.arange(y0, y1, 2.0))
    m = shapely.contains_xy(g, gx.ravel(), gy.ravel())
    X, Y = gx.ravel()[m], gy.ravel()[m]
    Z = geo.sample(X, Y)
    c = np.array(g.centroid.coords[0])
    M = np.column_stack([np.ones(len(X)), X - c[0], Y - c[1]])
    k, *_ = np.linalg.lstsq(M, Z, rcond=None)
    res = Z - M @ k
    print(f"Fläche {g.area:.0f} m², Gelände {Z.min():.2f}…{Z.max():.2f} m")
    print(f"PLANE = ({c[0]:.1f}, {c[1]:.1f}, {k[0]:.3f}, {k[1]:.6f}, {k[2]:.6f})   Gefälle {np.hypot(k[1], k[2]) * 100:.2f} %, "
          f"Rest p95 {np.percentile(np.abs(res), 95):.2f} m, max {np.abs(res).max():.2f} m")
    w = np.array(WEG_XY)
    zw = geo.sample(w[:, 0], w[:, 1])
    print("Weg-Höhen:", np.round(zw, 2).tolist())
    b = lod2.parse(*TILE)
    cc = np.asarray(b["centers"])
    mk = lod2_mask(*TILE, cc)
    print(f"Gebäude auf der Fläche: {int(mk.sum())}", np.round(cc[mk][:, :2]).astype(int).tolist())
    R = 160
    mid = uv(58, 20)
    ke, kn = int((mid[0] - R) // 1000), int((mid[1] - R) // 1000)
    im = Image.new("RGB", (2 * R * 4, 2 * R * 4))
    for a in range(ke, int((mid[0] + R) // 1000) + 1):
        for bb in range(kn, int((mid[1] + R) // 1000) + 1):
            t = geo.dop_tile(a, bb, 1000)
            if t is not None:
                t = t.crop((max(0, int(mid[0] - R - a * 1000)), max(0, int((bb + 1) * 1000 - (mid[1] + R))),
                            min(1000, int(mid[0] + R - a * 1000)), min(1000, int((bb + 1) * 1000 - (mid[1] - R)))))
                ox = max(0, int(a * 1000 - (mid[0] - R)))
                oy = max(0, int((mid[1] + R) - (bb + 1) * 1000))
                im.paste(t.resize((t.width * 4, t.height * 4)), (ox * 4, oy * 4))
    d = ImageDraw.Draw(im)
    f = lambda p: ((p[0] - (mid[0] - R)) * 4, ((mid[1] + R) - p[1]) * 4)
    d.line([f(p) for p in WEG_XY], fill=(255, 255, 255), width=int(WEG_W * 4))
    d.polygon([f(p) for p in g.exterior.coords], outline=(255, 60, 60), fill=(70, 70, 74))
    for p, fr in buchten():
        s = np.array([fr[1], -fr[0]])
        q = [p + fr * a * BUCHT_L / 2 + s * bq * BUCHT_B / 2 for a, bq in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        d.polygon([f(v) for v in q], outline=(255, 255, 255))
        d.line([f(p), f(p + fr * 2.0)], fill=(255, 220, 0), width=2)
    out = BUILD / "perf" / "parkplatz" / "plan.jpg"
    im.save(out, quality=88)
    print("->", out)


def bau():
    """Buchtenlinien auf der gebauten Fläche -> build/feldparkplatz.kn5"""
    import teleports
    import textures
    from build import to_ac
    from kn5 import KN5
    k = KN5("feldparkplatz")
    k.add_texture("fp_weiss.dds", textures.flat_dds((232, 232, 226)))
    k.add_material("fp_weiss", "ksPerPixel", {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.05, "ksSpecularEXP": 20.0,
                                              "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": "fp_weiss.dds"})

    def z_at(p):
        g = float(plane_z(p[0], p[1]))
        h = teleports.surface_height(p, g)
        if h is None or abs(h - g) > 0.6:
            raise SystemExit(f"keine Fahrbahn unter {np.round(p, 1)} – Block {BLOCK} mit der Fläche gebaut?")
        return h

    V, Tr = [], []

    def strich(p, q, breite=0.12):
        r = (q - p) / np.linalg.norm(q - p)
        s = np.array([-r[1], r[0]]) * breite / 2
        n = max(1, int(np.ceil(np.linalg.norm(q - p) / 3.0)))
        for i in range(n):
            a, b = p + (q - p) * i / n, p + (q - p) * (i + 1) / n
            base = len(V)
            for c in (a - s, a + s, b + s, b - s):
                V.append((c[0], c[1], z_at(c) + 0.015))
            Tr.extend([(base, base + 2, base + 1), (base, base + 3, base + 2)])

    ua, ub = U0 + GASSE, U0 + GASSE + BUCHT_B * N_BUCHT
    for vm, sg in REIHEN:
        for i in range(N_BUCHT + 1):
            u = ua + BUCHT_B * i
            strich(uv(u, vm - BUCHT_L / 2), uv(u, vm + BUCHT_L / 2))
    for v in (REIHEN[0][0] - BUCHT_L / 2, (REIHEN[1][0] + REIHEN[2][0]) / 2, REIHEN[3][0] + BUCHT_L / 2):
        strich(uv(ua, v), uv(ub, v))                                # Kopflinien (außen, Mittelreihe, außen)
    V, Tr = np.array(V), np.array(Tr)
    fn = np.cross(V[Tr[:, 1]] - V[Tr[:, 0]], V[Tr[:, 2]] - V[Tr[:, 0]])
    Tr[fn[:, 2] < 0] = Tr[fn[:, 2] < 0][:, ::-1]
    k.add_mesh("feldparkplatz_linien", to_ac(V[:, 0], V[:, 1], V[:, 2]), Tr, "fp_weiss", cast_shadows=False,
               group="feldparkplatz_linien")
    # Bordstein rund um die Platte und an den Zufahrten, dahinter
    # eine 1,1 m hohe Hecke (mit Kollision) an den drei Feldseiten und auf dem Grünstreifen zum Weg; Zufahrten offen.
    from dds import dds_bc1
    for name, col in (("fp_bord", (168, 166, 160)), ("fp_hecke", None)):
        k.add_texture(f"{name}.dds", textures.flat_dds(col) if col else dds_bc1(_tex_laub()))
        k.add_material(name, "ksPerPixel", {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.02, "ksSpecularEXP": 10.0,
                                            "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": f"{name}.dds"})

    # Die Hecke steht 0,9 m außerhalb der Platte im Übergang zum Feld (dort weicht das Gelände bis 0,6 m von der Ebene ab)
    # -> Höhe aus dem gebauten Block lesen.
    from kn5_read import read
    from scipy.interpolate import LinearNDInterpolator
    from config import ORIGIN_E as _OE, ORIGIN_N as _ON
    G = np.vstack([np.asarray(m["v"])[:, :3] for m in read(BUILD / "kn5" / f"block_{BLOCK[0]}_{BLOCK[1]}.kn5")[2]
                   if m["name"].startswith(("1GRASS", "1ROAD"))])
    G = np.column_stack([G[:, 0] + _OE, _ON - G[:, 2], G[:, 1] + 100.0])
    G = G[shapely.contains_xy(flaeche().buffer(10.0), G[:, 0], G[:, 1])]
    _boden = LinearNDInterpolator(G[:, :2], G[:, 2])

    def boden(x, y):
        z = _boden(x, y)
        return np.where(np.isfinite(z), z, plane_z(x, y))

    def riegel(mesh, mat, p, q, breite, hoch, tief, schatten, zf=plane_z):
        """Quader-Band von p nach q (uv-Punkte als xy), alle 3 m dem Gefälle der Platte folgend."""
        r = (q - p) / np.linalg.norm(q - p)
        s = np.array([-r[1], r[0]]) * breite / 2
        n = max(1, int(np.ceil(np.linalg.norm(q - p) / 3.0)))
        P, I = [], []
        for i in range(n + 1):
            c = p + (q - p) * i / n
            z = float(zf(c[0], c[1]))
            P += [(*(c - s), z - tief), (*(c + s), z - tief), (*(c + s), z + hoch), (*(c - s), z + hoch)]
        for i in range(n):
            o = 4 * i
            for a_, b_ in ((0, 1), (1, 2), (2, 3), (3, 0)):
                I += [(o + a_, o + b_, o + 4 + b_), (o + a_, o + 4 + b_, o + 4 + a_),
                      (o + a_, o + 4 + b_, o + b_), (o + a_, o + 4 + a_, o + 4 + b_)]      # beidseitig
        e = 4 * n
        I += [(0, 1, 2), (0, 2, 3), (0, 2, 1), (0, 3, 2), (e, e + 1, e + 2), (e, e + 2, e + 3), (e, e + 2, e + 1), (e, e + 3, e + 2)]
        P = np.array(P)
        k.add_mesh(mesh, to_ac(P[:, 0], P[:, 1], P[:, 2]), np.array(I), mat, cast_shadows=schatten, lod_out=600.0, group=mesh)

    bord, hecke = einfassung()
    for p, q in bord:
        riegel("feldparkplatz_bord", "fp_bord", p, q, BORD_B, BORD_H, 0.3, False)
    import collide
    runs = []
    for p, q in hecke:
        Ph, Nh, Uh = _hecke_netz(p, q, boden, len(runs))
        k.add_mesh("feldparkplatz_hecke", to_ac(Ph[:, 0], Ph[:, 1], Ph[:, 2]), np.arange(len(Ph)).reshape(-1, 3), "fp_hecke",
                   normals=np.column_stack([Nh[:, 0], Nh[:, 2], -Nh[:, 1]]).astype(np.float32), uv=Uh, cast_shadows=True,
                   lod_out=600.0, group="feldparkplatz_hecke")
        n = max(1, int(np.ceil(np.linalg.norm(q - p) / 3.0)))
        L = np.array([p + (q - p) * i / n for i in range(n + 1)])
        runs.append(to_ac(L[:, 0], L[:, 1], boden(L[:, 0], L[:, 1])))
    nw = collide.add_walls(k, "1WALL_feldparkplatz", runs, "fp_hecke", thick=HECKE_B, lo=-0.3, hi=HECKE_H)
    print(f"Einfassung: {len(bord)} Bordstein-Stücke {sum(np.linalg.norm(q - p) for p, q in bord):.0f} m, "
          f"{len(hecke)} Hecken {sum(np.linalg.norm(q - p) for p, q in hecke):.0f} m, {nw} Kollisionskörper")
    # Laternen – Materialien und Farben wie lamps.py, nur sichtbar (lamps.py baut auch keine Kollision)
    for name, col in ((MAT_POLE, (78, 82, 86)), (MAT_HEAD, (60, 63, 66)), (MAT_GLOW, (250, 238, 214))):
        k.add_texture(f"{name}.dds", textures.flat_dds(col))
        k.add_material(name, "ksPerPixel",
                       {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.3 if name != MAT_GLOW else 0.05,
                        "ksSpecularEXP": 30.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                       {"txDiffuse": f"{name}.dds"})
    from config import ORIGIN_E, ORIGIN_N
    glas_all = []
    for p, dirs in laternen():
        base = (p[0] - ORIGIN_E, z_at(p) - 100.0, -(p[1] - ORIGIN_N))      # BASE_H = 100 wie build/lamps
        parts, glas = _lamp_geometry(base, [(d[0], -d[1]) for d in dirs])  # UTM (Ost, Nord) -> AC (x, z)
        for mat, objs in parts.items():
            for Vm, Nm, Tm in objs:
                k.add_mesh("feldparkplatz_laternen", Vm, Tm, mat, normals=Nm, cast_shadows=False, lod_out=600.0,
                           group=f"feldparkplatz_{mat}")
        glas_all += [[round(float(c), 3) for c in g] for g in glas]
    out = BUILD / "feldparkplatz.kn5"
    k.write(out)
    import json
    LICHTER.write_text(json.dumps(glas_all), encoding="utf-8")
    print(f"Laternen: {len(laternen())} Masten, {len(glas_all)} Lichter -> {LICHTER}")
    pl = plaetze()
    print(f"Feldparkplatz: {len(Tr)} Dreiecke Linien, {len(pl)} Startplätze, "
          f"Höhe {min(z for _, z, _ in pl) - 0.3:.2f}…{max(z for _, z, _ in pl) - 0.3:.2f} m -> {out}" if pl else "KEINE Startplätze")


if __name__ == "__main__":
    {"plan": plan, "bau": bau}.get((sys.argv[1:] or [""])[0], lambda: print(__doc__))()
