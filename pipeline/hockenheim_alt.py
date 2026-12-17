"""Alter langer Hockenheimring.

Langer Kurs in zwei Varianten:
  hockenheim_alt        1966–1969: Motodrom + Waldgeraden + Ostkurve, ohne Schikanen
  hockenheim_alt_schik  1970–2001: dieselbe Strecke mit Jim-Clark-, Ostkurven- und Senna-Schikane

Mittellinie:
  * Motodrom (Südkurve – Start/Ziel – Nordkurve – Agip/Mobil 1 – Sachs) aus den heutigen GP-Wegen (build/hockenheim/ways.json)
  * Ausfahrt nach Nordosten: GP-Weg 117568831 + Forstweg „Ameisenweg“ (OSM 1528963985, asphaltiert = alte Strecke)
  * Waldgerade hinaus und Ostkurve: Schneise im Vegetationshöhenmodell (nDOM; seit 2002 aufgeforstet, junge Bäume
    niedriger) – Startlinie von Hand, dann quer zur Linie auf das Minimum der Vegetationshöhe gezogen; OSM-Reste
    abandoned:highway=raceway 34401655/38223715/38223729 liegen darauf
  * Rückgerade: „Speyerer Weg“ (OSM 7941429, abandoned:highway=raceway) + 34400487 + heutige Gerade 117570507

    python hockenheim_alt.py linie        # Mittellinie(n) -> build/hockenheim/alt/linie_*.json + Vorschau auf Luftbild
    python hockenheim_alt.py bau          # beide Layouts -> build/hockenheim/package (+ hockenheim_venue_alt.kn5, Baumfrei-Fläche)
    python hockenheim_alt.py install      # Paket in den Streckenordner kopieren (nur bei geschlossenem Spiel)

Ausführung wie der GP-Kurs (hockenheim_gp.py): Rennasphalt + Gummispur, weiße Randlinie, rot-weiße Curbs in Kurven,
Schultern, Kiesbetten (Motodrom aus Luftbild, Wald: Ostkurve außen + Schikanen beidseitig), Leitplanken (W-Profil,
Kollisionskörper) im Wald, kartierte Mauern/Leitplanken am Motodrom, Startaufstellung, Boxengasse, drei Zeitmesslinien,
Bremstafeln, KI-Linien. Die Bäume auf der Trasse werden über data/osm/hockenheim_baumfrei.wkb entfernt (build_trees.py),
Tribünen/Zäune als hockenheim_venue_alt.kn5 ohne die Teile auf der alten Trasse.
"""
import json
import pickle
import sys

import numpy as np
import shapely
from scipy import ndimage
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from shapely.geometry import LineString, Point

from config import BUILD, DATA, DOP_DIR

OUT = BUILD / "hockenheim"
ALT = OUT / "alt"

MOTO_A = [117568833, 117568830, 1386056979, 117568831]          # Südkurve-Ende -> Start/Ziel -> Nordkurve -> Ausfahrt NO
MOTO_B = [15444543, 117570511, 117570513, 117570496, 117570499, 117568832]   # Ende Rückgerade -> Agip -> Sachs -> Südkurve
RETURN_GP = 117570507                                           # heutige lange Gerade (= alte Rückgerade, SW-Teil)
AMEISENWEG = [(468772, 5464776), (468782, 5464782), (468816, 5464818), (468918, 5464932), (469018, 5465023)]
# Waldgerade hinaus + Ostkurve: Handlinie entlang der nDOM-Schneise (wird verfeinert)
WALD = [(469150, 5465120), (469300, 5465210), (469450, 5465270), (469550, 5465300), (469700, 5465332),
        (469825, 5465362), (470025, 5465356), (470255, 5465338), (470425, 5465290), (470575, 5465235),
        (470705, 5465160), (470785, 5465080), (470825, 5465000), (470815, 5464930), (470765, 5464875)]
SPEYERER = [(470663, 5464811), (470635, 5464800), (470579, 5464779), (470532, 5464760), (470384, 5464704),
            (470280, 5464664), (470215, 5464639), (470017, 5464563), (469935, 5464527)]
REST_34400487 = [(469916, 5464519), (469755, 5464452), (469723, 5464403), (469656, 5464386), (469615, 5464371),
                 (469593, 5464356)]
# Alte Rückgerade lief geradlinig (Steigung 0,65) von 117570507 direkt in 15444543 – ohne die Mercedes-Arena-Schleife
MERC_FROM, MERC_TO = (469470, 5464277), (469141, 5464058)
REFINE_FROM, REFINE_TO = (469018, 5465023), (470663, 5464811)   # nur dazwischen auf die Schneise ziehen


def _ways():
    return json.loads((OUT / "ways.json").read_text(encoding="utf-8"))


def _xy(w, i):
    return np.asarray(w[str(i)]["xy"], float)


_ND = None


def _ndom(x, y):
    """Vegetationshöhe (m) bilinear, leicht geglättet (7 m)."""
    global _ND
    if _ND is None:
        tiles = {}
        for ke in range(468, 471):
            for kn in range(5464, 5466):
                a = np.load(DATA / "ndom" / f"{ke}_{kn}.npy").astype(np.float32)
                tiles[(ke, kn)] = ndimage.uniform_filter(np.nan_to_num(a, nan=0.0), 7)
        _ND = tiles
    out = np.zeros(len(x))
    ke, kn = (x // 1000).astype(int), (y // 1000).astype(int)
    for k in set(zip(ke, kn)):
        a = _ND.get(k)
        if a is None:
            continue
        m = (ke == k[0]) & (kn == k[1])
        c = np.clip(x[m] - k[0] * 1000, 0, 998.999)
        r = np.clip(k[1] * 1000 + 999 - y[m], 0, 998.999)
        out[m] = ndimage.map_coordinates(a, [r, c], order=1)
    return out


def _resample(xy, step):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    t = np.arange(0, s[-1], step)
    return np.column_stack([np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1])])


def _normals(xy):
    t = np.gradient(xy, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return np.column_stack([-t[:, 1], t[:, 0]])


def refine(xy, rounds=4, search=14.0, step=4.0):
    """Linie quer auf die Schneise (kleinste Vegetationshöhe) ziehen, Enden fest."""
    xy = _resample(np.asarray(xy, float), step)
    for _ in range(rounds):
        nr = _normals(xy)
        offs = np.arange(-search, search + 0.1, 1.0)
        cost = np.stack([_ndom(*(xy + nr * o).T) for o in offs], 1)
        cost += 0.004 * offs[None, :] ** 2                       # leicht bei der Startlinie bleiben
        o = offs[np.argmin(cost, 1)]
        o = gaussian_filter1d(o, 12, mode="nearest")
        w = np.clip(np.minimum(np.arange(len(xy)), np.arange(len(xy))[::-1]) / 10.0, 0, 1)   # Enden festhalten
        xy = xy + nr * (o * w)[:, None]
        xy = np.column_stack([gaussian_filter1d(xy[:, 0], 3, mode="nearest"), gaussian_filter1d(xy[:, 1], 3, mode="nearest")])
        xy = _resample(xy, step)
    # Ausgleichsspline (Waldgeraden waren lange, ruhige Bögen – keine Schlangenlinie); Enden fest gewichtet
    from scipy.interpolate import splev, splprep
    wt = np.ones(len(xy))
    wt[:3] = wt[-3:] = 50.0
    tck, _ = splprep(xy.T, w=wt, s=len(xy) * 2.5 ** 2, k=3)
    xy = np.column_stack(splev(np.linspace(0, 1, len(xy) * 2), tck))
    return _resample(xy, step)


def centerline(schikanen=False):
    w = _ways()
    a = np.vstack([_xy(w, i)[:-1] for i in MOTO_A] + [_xy(w, MOTO_A[-1])[-1:]])
    wald = refine(np.vstack([[REFINE_FROM], WALD, [REFINE_TO]]))
    ret = _xy(w, RETURN_GP)
    j = int(np.argmin(np.linalg.norm(ret - REST_34400487[-1], axis=1)))
    j2 = int(np.argmin(np.linalg.norm(ret - MERC_FROM, axis=1)))           # bis vor die Mercedes-Arena (seit 2002)
    b = np.vstack([_xy(w, i)[:-1] for i in MOTO_B] + [_xy(w, MOTO_B[-1])[-1:]])
    k2 = int(np.argmin(np.linalg.norm(b - MERC_TO, axis=1)))              # alte Gerade direkt weiter zur Agip-Kurve
    pts = np.vstack([a, AMEISENWEG[1:-1], wald, SPEYERER[1:], REST_34400487[:-1], ret[j:j2 + 1], b[k2:]])
    keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 0.5]
    pts = pts[keep]
    if np.linalg.norm(pts[0] - pts[-1]) < 0.5:
        pts = pts[:-1]
    # Nahtstellen glätten: dicht abtasten, nur im Wald-/Rückgeradenteil leicht filtern (Motodrom bleibt OSM-genau)
    d = _resample(np.vstack([pts, pts[:1]]), 2.0)
    moto = shapely.Polygon([(468150, 5463700), (469000, 5463700), (469300, 5464200), (468700, 5464680),
                            (468300, 5464500)])
    inside = shapely.contains_xy(moto, d[:, 0], d[:, 1])
    sig = np.where(inside, 0.0, 1.0)
    sig = gaussian_filter1d(sig, 15, mode="wrap")
    sm = np.column_stack([gaussian_filter1d(d[:, 0], 25, mode="wrap"), gaussian_filter1d(d[:, 1], 25, mode="wrap")])
    d = d * (1 - sig)[:, None] + sm * sig[:, None]
    if schikanen:
        d = add_chicanes(d)
    return d


# Schikanen 1970–2001 (Lage nach Kursplänen: Jim-Clark ~1,1 km nach der Nordkurve auf der Waldgerade hinaus,
# Ostkurven-Schikane ~250 m vor der Ostkurve, Senna-Schikane in der Mitte der Rückgerade). Form: seitlicher Versatz
# hin und zurück (rechts-links-rechts), Länge/Höhe so, dass ~60–70 km/h im Scheitel.
CHICANES = [  # (Mittelpunkt UTM, Versatz m (+ = links), Länge m)
    ((469300, 5465205), 11.0, 80.0),      # Jim-Clark-Schikane
    ((470500, 5465267), 11.0, 80.0),      # Ostkurven-Schikane (seit 1982)
    ((470120, 5464600), -11.0, 80.0),     # Senna-Schikane auf der Rückgerade
]


def add_chicanes(d):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(d, axis=0), axis=1))]
    nr = _normals(d)
    off = np.zeros(len(d))
    for (cx, cy), amp, L in CHICANES:
        i = int(np.argmin(np.linalg.norm(d - [cx, cy], axis=1)))
        u = (s - s[i]) / L + 0.5                                   # 0..1 über die Schikane
        k = (u > 0) & (u < 1)
        # Plateau in der Mitte (gerades Stück versetzt), weiche Übergänge
        prof = np.clip(np.minimum(u, 1 - u) / 0.32, 0, 1)
        prof = 0.5 - 0.5 * np.cos(np.pi * prof)
        off[k] += amp * prof[k]
    return d + nr * off[:, None]


# ---------------------------------------------------------------- Layouts
MOTO = shapely.Polygon([(468150, 5463700), (469000, 5463700), (469300, 5464200), (468700, 5464680), (468300, 5464500)])
NORD_WALL = (468745, 5464735)
HALF_WALD = 5.4          # m halbe Breite im Wald (alte Strecke ~10–11 m breit)
RAIL_OFF = 5.0           # m Leitplanke hinter dem Fahrbahnrand
ANBREMS = 130.0          # m Kies-Auslauf vor schnellen Kurven (Anbremszone)
LUECKE = 600.0           # m: kürzere Stücke zwischen zwei Auslaufzonen bekommen beidseitig Kies
VARIANTS = {
    "hockenheim_alt": dict(
        linie="alt", name="Hockenheimring 1966 · alter Kurs",
        desc="Alter langer Kurs (1966–1969): Motodrom, Waldgeraden und Ostkurve ohne Schikanen. Trasse aus "
             "OpenStreetMap-Resten (abandoned raceway) und der Schneise im Vegetationshöhenmodell rekonstruiert."),
    "hockenheim_alt_schik": dict(
        linie="alt_schik", name="Hockenheimring 1982–2001 · alter Kurs mit Schikanen",
        desc="Alter langer Kurs mit Jim-Clark-, Ostkurven- und Senna-Schikane (Stand 1982–2001). Trasse aus "
             "OpenStreetMap-Resten (abandoned raceway) und der Schneise im Vegetationshöhenmodell rekonstruiert."),
}
CREDITS = (" Strecke, Leitplanken: © OpenStreetMap-Mitwirkende (ODbL). Gelände, Luftbild, Vegetationshöhen: LGL BW "
           "(dl-de/by-2-0).")


def _half(xy, station):
    step = station[1] - station[0]
    L = station[-1] + step
    gp_half = 6.5 + 1.4 * np.exp(-(np.minimum(station, L - station) / 165) ** 2)
    inside = shapely.contains_xy(MOTO, xy[:, 0], xy[:, 1]).astype(float)
    w = np.clip(gaussian_filter1d(inside, 40.0 / step, mode="wrap") * 1.6 - 0.3, 0, 1)
    return HALF_WALD + (gp_half - HALF_WALD) * w


def _grass_texture():
    import hockenheim_venue as V
    from dds import dds_bc1
    from PIL import Image
    S = 512
    v = V._noise((S, S), [(0.8, 9.0), (3.0, 7.0), (30, 9.0)], 91)
    rgb = np.stack([92 + v * 0.8, 116 + v, 62 + v * 0.6], -1)
    return dds_bc1(Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)))


def _gravel_widths(gp, forest, schik):
    """Kiesbreite je Station und Seite (m, ab Fahrbahnrand + 4 m): Ostkurve außen, Schikanen beidseitig."""
    n = len(gp.xy)
    ks = gaussian_filter1d(gp.k, 12.0 / gp.step, mode="wrap")
    gw = {}
    for sign in (-1, 1):
        g = np.zeros(n)
        out = (ks * sign < -1 / 320.0) & forest
        out = ndimage.binary_dilation(out, iterations=int(35 / gp.step))
        g[out] = 20.0
        # Anbremszone –
        # der Auslauf beginnt ANBREMS m vor der Kurve (in Fahrtrichtung = steigende Station), dort 12 m breit.
        mm = int(ANBREMS / gp.step)
        vor = out.copy()
        for j in range(1, mm + 1):
            vor |= np.roll(out, -j)
        g[vor & ~out] = 12.0
        if schik:
            for (cx, cy), amp, L in CHICANES:
                i = int(np.argmin(np.linalg.norm(gp.xy - [cx, cy], axis=1)))
                m = int((L / 2 + 30) / gp.step)
                g[(i + np.arange(-m, m + 1)) % n] = np.maximum(g[(i + np.arange(-m, m + 1)) % n], 12.0)
        gw[sign] = g
    # kurze Stücke zwischen zwei Auslaufzonen (< LUECKE m, z. B. zwischen dem Rechtsknick und der Ostkurve,
    # Engstelle an der rechten Planke) beidseitig mit 8 m Kies schließen.
    zone = (gw[-1] > 0) | (gw[1] > 0)
    lab, nl = ndimage.label(~zone)
    if nl and lab[0] and lab[-1] and lab[0] != lab[-1]:
        lab[lab == lab[-1]] = lab[0]                       # Ringschluss
    for j in np.unique(lab[lab > 0]):
        m = lab == j
        if m.sum() * gp.step < LUECKE and zone.any():
            for sign in (-1, 1):
                gw[sign][m] = 8.0
    for sign in (-1, 1):
        g = gaussian_filter1d(gw[sign], 8.0 / gp.step, mode="wrap")
        g[g < 3.0] = 0.0
        gw[sign] = g
    return gw


def _gravel_mesh(k, poly, terrain, ac):
    import hockenheim_venue as V
    k.add_texture("hhr_gravel.dds", V.gravel_texture())
    k.add_material("hhr_gravel", "ksPerPixel", {"ksAmbient": 0.5, "ksDiffuse": 0.5, "ksSpecular": 0.02, "ksSpecularEXP": 6.0,
                                                "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": "hhr_gravel.dds"})
    area, part = 0.0, 0
    for piece in shapely.get_parts(poly):
        if piece.geom_type != "Polygon" or piece.area < 60:
            continue
        cut = shapely.intersection(shapely.polygons(terrain.xy[terrain.tree.query(piece)]), piece)
        tris = shapely.get_parts(shapely.constrained_delaunay_triangles(cut))
        v = np.array([np.asarray(t.exterior.coords)[:3] for t in tris if t.area > 0.008])
        if not len(v):
            continue
        a, b = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
        rev = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] < 0
        v[rev] = v[rev][:, ::-1]
        xy = v.reshape(-1, 2)
        near = terrain.tree.nearest(shapely.points(xy))
        t, h = terrain.xy[near], terrain.z[near]
        uvw = np.linalg.solve(np.swapaxes(t[:, 1:] - t[:, :1], 1, 2), (xy - t[:, 0])[:, :, None])[:, :, 0]
        z = h[:, 0] + np.sum(uvw * (h[:, 1:] - h[:, :1]), axis=1) + 0.036
        k.add_mesh(f"1SAND_hhr_kies_{part}", ac(xy, z), np.arange(len(xy)).reshape(-1, 3), "hhr_gravel",
                   uv=((xy - [468000, 5463000]) / 3.0).astype(np.float32), lod_out=2500, cast_shadows=False)
        area += piece.area
        part += 1
    return area


def _rails(k, runs, terrain, ac):
    """Leitplanken (W-Profil wie guardrails_rural) + geschlossene Kollisionskörper. runs: Liste (n,2) UTM."""
    import collide
    import textures
    imp = DATA / "import_assets" / "de2"
    if (imp / "guardrail_w.dds").exists():
        k.add_texture("hhr_rail.dds", (imp / "guardrail_w.dds").read_bytes())
        k.add_texture("hhr_rail_nm.dds", (imp / "guardrail_w_nm.dds").read_bytes())
        k.add_material("hhr_rail", "ksPerPixelNM", {"ksAmbient": 0.45, "ksDiffuse": 0.5, "ksSpecular": 0.45,
                                                    "ksSpecularEXP": 40.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                       {"txDiffuse": "hhr_rail.dds", "txNormal": "hhr_rail_nm.dds"})
    else:
        k.add_texture("hhr_rail.dds", textures.flat_dds((176, 180, 182)))
        k.add_material("hhr_rail", "ksPerPixel", {"ksAmbient": 0.45, "ksDiffuse": 0.5, "ksSpecular": 0.45,
                                                  "ksSpecularEXP": 35.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                       {"txDiffuse": "hhr_rail.dds"})
    walls, total = [], 0.0
    for P in runs:
        if len(P) < 3:
            continue
        z = terrain.heights(P)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        t = np.gradient(P, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        n = len(P)
        for beam in ((0.30, 0.58), (0.62, 0.90)):                 # Doppelplanke wie an Rennstrecken
            V = np.vstack([ac(P, z + beam[0]), ac(P, z + beam[1])])
            T = np.array([(i, i + 1, n + i + 1) for i in range(n - 1)] + [(i, n + i + 1, n + i) for i in range(n - 1)])
            T = np.vstack([T, T[:, ::-1]])
            uv = np.column_stack([np.r_[s, s] / 4.0, np.r_[np.zeros(n), np.ones(n)]]).astype(np.float32)
            k.add_mesh("hhr_rail_beam", V, T, "hhr_rail", uv=uv, lod_out=700.0, cast_shadows=False, group="hhr_rail_beam")
        posts = []
        for sp in np.arange(0, s[-1] + 0.01, 4.0):
            c = np.array([np.interp(sp, s, P[:, 0]), np.interp(sp, s, P[:, 1])])
            zc = float(np.interp(sp, s, z))
            tt = np.array([np.interp(sp, s, t[:, 0]), np.interp(sp, s, t[:, 1])])
            tt /= max(np.linalg.norm(tt), 1e-9)
            nn = np.array([-tt[1], tt[0]])
            for hz in (zc - 0.4, zc + 0.92):
                for (u, v) in ((-0.05, 0.05), (0.05, 0.05), (0.05, 0.15), (-0.05, 0.15)):
                    posts.append((*(c + tt * u - nn * v), hz))
        if posts:
            Q = np.array(posts).reshape(-1, 8, 3)
            faces = np.array([[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
            TT = (np.arange(len(Q))[:, None, None] * 8 + faces[None]).reshape(-1, 3)
            TT = np.vstack([TT, TT[:, ::-1]])
            QQ = Q.reshape(-1, 3)
            k.add_mesh("hhr_rail_posts", ac(QQ[:, :2], QQ[:, 2]), TT, "hhr_rail", lod_out=400.0, cast_shadows=False,
                       group="hhr_rail_posts")
        walls.append(ac(P, z))
        total += s[-1]
    k.add_material("hhr_rail_col", "ksPerPixel", {"ksAmbient": 0.45, "ksDiffuse": 0.45}, {"txDiffuse": "hhr_rail.dds"})
    collide.add_walls(k, "1WALL_hhr_rail", walls, "hhr_rail_col")
    return total


SCHMUCK_BANDE = 320.0     # m Abstand der Werbebanden
SCHMUCK_POSTEN = 480.0    # m Abstand der Streckenposten


def _banden_textur():
    """Neutrale Bande ohne Schrift/Logos: Farbfelder mit Streifen (4 Varianten übereinander)."""
    from dds import dds_bc1
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (1024, 256), (240, 240, 235))
    d = ImageDraw.Draw(img)
    sets = [((200, 30, 35), (245, 245, 240)), ((20, 70, 150), (250, 205, 40)), ((250, 205, 40), (25, 25, 28)), ((20, 120, 70), (245, 245, 240))]
    for r, (c1, c2) in enumerate(sets):
        y0 = r * 64
        d.rectangle([0, y0, 1023, y0 + 63], fill=c1)
        d.rectangle([0, y0 + 24, 1023, y0 + 39], fill=c2)
        for x in range(0, 1024, 128):
            d.polygon([(x + 40, y0 + 8), (x + 88, y0 + 8), (x + 72, y0 + 55), (x + 24, y0 + 55)], fill=c2)
        d.rectangle([0, y0, 1023, y0 + 2], fill=(60, 60, 60))
        d.rectangle([0, y0 + 61, 1023, y0 + 63], fill=(60, 60, 60))
    return dds_bc1(img)


def _schmuck(k, gp, forest, gw, offs, oks, terrain, ac, steel):
    """Fangzäune hinter der Planke an den
    Auslaufzonen (Kies), neutrale Werbebanden und Streckenposten-Häuschen entlang der Waldgeraden. Rein optisch,
    alles steht hinter der Leitplanke. offs/oks: je Seite Plankenabstand und Maske (wie _rails)."""
    import hockenheim_venue as V
    import hockenheim_gp as G
    import textures
    n = len(gp.xy)
    step = gp.step
    # ---------------- Fangzaun
    k.add_texture("hhr_fence.dds", V.fence_texture())
    k.add_material("hhr_fence", "ksPerPixelAT", {"ksAmbient": 0.5, "ksDiffuse": 0.45, "ksSpecular": 0.1, "ksSpecularEXP": 20.0,
                                                 "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.5},
                   {"txDiffuse": "hhr_fence.dds"}, alpha_tested=True)
    fence_m = 0.0
    for sign in (-1, 1):
        zone = ndimage.maximum_filter1d((gw[sign] > 0).astype(float), int(30 / step), mode="wrap") > 0
        P = gp.xy + gp.r * (sign * (offs[sign] + 1.2))[:, None]
        for run in V._runs(zone & oks[sign]):
            if len(run) * step < 20:
                continue
            Q = _resample(P[run], 3.0)
            z = terrain.heights(Q)
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
            m = len(Q)
            Vv = np.vstack([ac(Q, z + 0.05), ac(Q, z + 3.0)])
            T = np.array([(i, i + 1, m + i + 1) for i in range(m - 1)] + [(i, m + i + 1, m + i) for i in range(m - 1)])
            T = np.vstack([T, T[:, ::-1]])
            uv = np.column_stack([np.r_[s, s] / 3.0, np.r_[np.ones(m), np.zeros(m)]]).astype(np.float32)
            k.add_mesh("hhr_fence", Vv, T, "hhr_fence", uv=uv, lod_out=600.0, cast_shadows=False, group="hhr_fence")
            fence_m += s[-1]
    # ---------------- Banden und Posten: nur auf geraden Stücken ohne Kies, abwechselnd links/rechts
    k.add_texture("hhr_bande.dds", _banden_textur())
    k.add_material("hhr_bande", "ksPerPixel", {"ksAmbient": 0.55, "ksDiffuse": 0.5, "ksSpecular": 0.05, "ksSpecularEXP": 10.0,
                                               "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": "hhr_bande.dds"})
    orange = G.material(k, "posten", (226, 110, 30))
    dach = G.material(k, "posten_dach", (70, 72, 76))
    kr = np.abs(gaussian_filter1d(gp.k, 8, mode="wrap"))
    nb = npo = 0

    def frei(sign, i, half_len):
        w = int(half_len / step) + 2
        idx = np.arange(i - w, i + w + 1) % n
        return bool((forest[idx] & oks[sign][idx] & (gw[sign][idx] <= 0) & (kr[idx] < 0.004)).all())

    def kasten(name, mat, c, t, nn, hl, hw, z0, z1):
        cs = [c + t * a * hl + nn * b * hw for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        Vb = np.vstack([ac(np.array(cs), np.full(4, z0)), ac(np.array(cs), np.full(4, z1))])
        F = [(0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7), (4, 5, 6), (4, 6, 7)]
        F = np.array(F + [f[::-1] for f in F])
        k.add_mesh(name, Vb, F, mat, lod_out=500.0, cast_shadows=True, group=name)

    for num, s0 in enumerate(np.arange(60.0, gp.length - 30.0, SCHMUCK_BANDE)):
        i = gp.index(s0)
        sign = -1 if num % 2 else 1
        if not frei(sign, i, 12.0):
            sign = -sign
            if not frei(sign, i, 12.0):
                continue
        idx = np.arange(i - int(10 / step), i + int(10 / step) + 1) % n
        Q = gp.xy[idx] + gp.r[idx] * (sign * (offs[sign][idx] + 0.6))[:, None]
        z = terrain.heights(Q)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
        m = len(Q)
        Vv = np.vstack([ac(Q, z + 0.95), ac(Q, z + 1.85)])
        T = np.array([(a, a + 1, m + a + 1) for a in range(m - 1)] + [(a, m + a + 1, m + a) for a in range(m - 1)])
        T = np.vstack([T, T[:, ::-1]])
        row = num % 4
        u = (s / s[-1] * 2.5) if sign > 0 else (2.5 - s / s[-1] * 2.5)
        uv = np.column_stack([np.r_[u, u], np.r_[np.full(m, (row + 1) / 4 - 0.004), np.full(m, row / 4 + 0.004)]]).astype(np.float32)
        k.add_mesh("hhr_bande", Vv, T, "hhr_bande", uv=uv, lod_out=700.0, cast_shadows=False, group="hhr_bande")
        for a in range(0, m, max(1, int(4 / step))):
            t = gp.f[idx[a]]
            kasten("hhr_bande_posts", steel, Q[a] + gp.r[idx[a]] * sign * 0.08, t, gp.r[idx[a]], 0.04, 0.04, float(z[a]) - 0.2, float(z[a]) + 1.85)
        nb += 1
    for num, s0 in enumerate(np.arange(220.0, gp.length - 30.0, SCHMUCK_POSTEN)):
        i = gp.index(s0)
        sign = 1 if num % 2 else -1
        if not frei(sign, i, 6.0):
            sign = -sign
            if not frei(sign, i, 6.0):
                continue
        c = gp.xy[i] + gp.r[i] * sign * (offs[sign][i] + 2.2)
        z0 = float(terrain.heights(c[None])[0])
        kasten("hhr_posten", orange, c, gp.f[i], gp.r[i], 1.1, 0.8, z0 - 0.1, z0 + 2.2)
        kasten("hhr_posten_dach", dach, c - gp.r[i] * sign * 0.25, gp.f[i], gp.r[i], 1.35, 1.2, z0 + 2.2, z0 + 2.3)
        npo += 1
    print(f"Schmuck: Fangzaun {fence_m:.0f} m, {nb} Banden, {npo} Streckenposten")


def build_layout(lid, kx=None):
    """Ein Layout des alten Kurses (Ablauf wie hockenheim_gp.build). -> (Trassenfläche, Kiesfläche) für Baumfrei/Venue."""
    import hockenheim_gp as G
    import hockenheim_venue as V
    import textures
    from PIL import Image, ImageDraw
    from scipy.spatial import cKDTree
    from geo import sample
    from kn5 import KN5
    from make_track import SURFACES
    from hockenheim_furniture import guide_signs, paddock, underpass
    ac, ribbon, dummy, unit = G.ac, G.ribbon, G.dummy, G.unit
    var = VARIANTS[lid]
    schik = var["linie"] == "alt_schik"
    w = _ways()
    xy0 = np.asarray(json.loads((ALT / f"linie_{var['linie']}.json").read_text()), float)
    coords = np.vstack([xy0, xy0[:1]])
    terrain = G.Terrain(False, bounds=(-7950, -4900, 3500, 5750), block_dir=BUILD / "kn5")   # gradierte Blöcke
    gp = G.Lane(coords, True, terrain, half=_half)
    pit = G.Lane(w["15446020"]["xy"], False, terrain)
    forest = ~shapely.contains_xy(MOTO, gp.xy[:, 0], gp.xy[:, 1])
    tree = cKDTree(gp.xy)
    d, j = tree.query(pit.xy)
    blend = np.clip((gp.half[j] + pit.half + 1 - d) / 2, 0, 1)
    pit.z = (1 - blend) * pit.z + blend * (gp.z[j] + .012)
    access = LineString(json.loads((OUT / "access_trace.json").read_text())[0])
    tunnel = LineString(w["26336602"]["xy"])
    crossing = int(np.argmin(shapely.distance(tunnel, shapely.points(gp.xy))))
    anchor = np.array([crossing - 18, crossing + 18])
    idx = np.arange(anchor[0], anchor[1] + 1)
    gp.z[idx % len(gp.z)] = np.interp(idx, anchor, gp.z[anchor % len(gp.z)])
    junction = np.asarray(access.coords[-1])
    dist = np.linalg.norm(pit.xy - junction, axis=1)
    weight = np.clip((20 - dist) / 14, 0, 1)
    pit.z = (1 - weight) * pit.z + weight * (terrain.heights(pit.xy) + .02)
    if kx is not None:                     # Komplett-Layout (hockenheim_komplett.py), Höhen an GP/Waldschleife
        kx.adjust(lid, gp)

    root = OUT / "package"
    layout = root / lid
    ui = root / "ui" / lid
    for folder in (layout / "ai", layout / "data", ui):
        folder.mkdir(parents=True, exist_ok=True)
    k = KN5(f"{lid}_course")
    if kx is not None:
        kx.wrap(k, lid)
    k.add_texture("hhr_asphalt.dds", textures.asphalt_dds())
    k.add_material("hhr_asphalt", "ksPerPixel", {"ksAmbient": .48, "ksDiffuse": .52, "ksSpecular": .06}, {"txDiffuse": "hhr_asphalt.dds"})
    white = G.material(k, "white", (226, 225, 218))
    red = G.material(k, "red", (196, 32, 30))
    steel = G.material(k, "steel", (135, 143, 146))
    concrete = G.material(k, "wall", (169, 166, 154))
    k.add_texture("hhr_verge.dds", _grass_texture())
    k.add_material("hhr_verge", "ksPerPixel", {"ksAmbient": .46, "ksDiffuse": .5, "ksSpecular": .02}, {"txDiffuse": "hhr_verge.dds"})
    V.race_surface(k, gp)
    if kx is None:
        ribbon(k, "1ROAD_hhr_service", pit.pos(-pit.half), pit.pos(pit.half), pit.z, pit.z, "hhr_asphalt", False)
    gw = _gravel_widths(gp, forest, schik)
    pit_tree = cKDTree(pit.xy)
    for ln in ((gp,) if kx is not None else (gp, pit)):
        for sign in (-1, 1):
            mask = None if ln.closed else d > gp.half[j] + pit.half
            ribbon(k, "hhr_boundary", ln.pos(sign * (ln.half - .18)), ln.pos(sign * ln.half), ln.z + .008, ln.z + .008,
                   white, ln.closed, mask)
            inner, outer = ln.pos(sign * ln.half), ln.pos(sign * (ln.half + 3.8))
            other = gp if ln is pit else pit
            gap, near = cKDTree(other.xy).query(outer)
            join = gap > other.half[near] + 2
            zo = terrain.heights(outer) + .012
            if ln is gp:
                join &= shapely.distance(tunnel, shapely.points(outer)) > 7
                ribbon(k, "1DIRT_hhr_shoulder", inner, outer, ln.z - .012, zo, "hhr_asphalt", True, join & ~forest)
                # Wald: 1 m Asphaltkante, dann Grasstreifen bis zum Gelände; dahinter Rasen-Optik bis hinter die Planke
                edge = ln.pos(sign * (ln.half + 1.0))
                ze = ln.z - .012 + (zo - ln.z + .012) / 3.8
                ribbon(k, "1DIRT_hhr_shoulder", inner, edge, ln.z - .012, ze, "hhr_asphalt", True, join & forest)
                ribbon(k, "1GRASS_hhr_verge", edge, outer, ze, zo, "hhr_verge", True, join & forest)
                rows = [3.8, 6.0, 8.5, 11.0]
                vis = forest & (gw[sign] <= 0)
                for a, b in zip(rows[:-1], rows[1:]):
                    pa, pb = ln.pos(sign * (ln.half + a)), ln.pos(sign * (ln.half + b))
                    ribbon(k, "hhr_verge_vis", pa, pb, terrain.heights(pa) + .03, terrain.heights(pb) + .03, "hhr_verge",
                           True, vis)
            else:
                join &= shapely.distance(access, shapely.points(outer)) > 4.8
                ribbon(k, "1DIRT_hhr_shoulder", inner, outer, ln.z - .012, zo, "hhr_asphalt", False, join)
    # rot-weiße Curbs (wie früher am alten Kurs), Maske wie beim GP
    for sign in (-1, 1):
        turn = gaussian_filter1d(gp.k, 4, mode="wrap") * sign > .006
        for parity, mat in enumerate((white, red)):
            mask = turn & ((np.arange(len(turn)) // 2) % 2 == parity)
            ribbon(k, "1ROAD_hhr_rumble_" + str(parity), gp.pos(sign * gp.half), gp.pos(sign * (gp.half + 1.1)),
                   gp.z + .012, gp.z + .055, mat, True, mask)
    # Kies: Motodrom wie GP (Kurvengeometrie + Luftbild), Wald geometrisch
    kies = V.gravel_polygons(gp, w)
    zones = []
    for sign in (-1, 1):
        g = gw[sign]
        a_ = gp.pos(sign * (gp.half + 4.0))
        b_ = gp.pos(sign * (gp.half + 4.0 + g))
        for i in range(len(g)):
            i2 = (i + 1) % len(g)
            if g[i] > 0 and g[i2] > 0:
                q = shapely.Polygon([a_[i], a_[i2], b_[i2], b_[i]])
                if q.is_valid and q.area > 0.5:
                    zones.append(q)
    gline = LineString(np.vstack([gp.xy, gp.xy[:1]]))
    if zones:
        kies = shapely.union_all([kies] + zones).buffer(0.3).buffer(-0.3)
    kies = kies.difference(gline.buffer(HALF_WALD + 3.9)).difference(LineString(pit.xy).buffer(9))
    kies_m2 = _gravel_mesh(k, kies, terrain, ac)
    # Leitplanken im Wald (hinter Kies weiter außen)
    runs = []
    offs, oks = {}, {}
    avoid = shapely.union_all([LineString(pit.xy).buffer(10), access.buffer(8), MOTO.buffer(-5)])
    for sign in (-1, 1):
        off = gp.half + np.where(gw[sign] > 0, 4.0 + gw[sign] + 1.5, RAIL_OFF)
        off = gaussian_filter1d(ndimage.maximum_filter1d(off, int(20 / gp.step), mode="wrap"), 6.0 / gp.step, mode="wrap")
        P = gp.xy + gp.r * (sign * off)[:, None]
        ok = forest & ~shapely.contains_xy(avoid, P[:, 0], P[:, 1])
        offs[sign], oks[sign] = off, ok
        for run in V._runs(ok):
            if len(run) * gp.step > 30:
                runs.append(_resample(P[run], 2.0))
    rails_m = _rails(k, runs, terrain, ac)
    _schmuck(k, gp, forest, gw, offs, oks, terrain, ac, steel)
    # kartierte Mauern/Leitplanken am Motodrom (wie GP), außerhalb des Korridors der alten Strecke
    corridors = shapely.union_all([gline.buffer(9), LineString(pit.xy).buffer(5.3), access.buffer(4.8)])
    rails = 0
    for rec in (w.values() if kx is None else ()):     # Komplett: Motodrom kommt vom GP-Kurs
        barrier = rec["tags"].get("barrier")
        if barrier not in ("guard_rail", "wall"):
            continue
        geom = LineString(rec["xy"])
        if geom.distance(gline) > 36 or geom.length < 5 or not geom.intersects(MOTO):
            continue
        mat = concrete if barrier == "wall" else steel
        for line in shapely.get_parts(geom.intersection(gline.buffer(48)).intersection(MOTO).difference(corridors)):
            if line.geom_type != "LineString" or line.length < 4:
                continue
            xy = np.array(shapely.segmentize(line, 4).coords)
            if np.min(np.linalg.norm(np.diff(xy, axis=0), axis=1)) < .001:
                continue
            r = unit(np.gradient(xy, axis=0))[:, [1, 0]] * [1, -1]
            z = sample(*xy.T)
            for side in (-1, 1):
                e = xy + side * .12 * r
                bottom = z - .12 if barrier == "wall" else z + .12
                lo, hi = (bottom, z + .82) if side == 1 else (z + .82, bottom)
                ribbon(k, "1WALL_hhr_" + barrier, e, e, lo, hi, mat)
            ribbon(k, "1WALL_hhr_" + barrier, xy - .12 * r, xy + .12 * r, z + .82, z + .82, mat)
            rails += 1

    if kx is not None:                     # Komplett: nur Strecke, keine Rennlogik/Boxengasse/Fahrerlager
        apex = kx.apexes(lid, gp)
        if apex:
            G.brake_boards(k, gp, pit, apexes=apex)
        k.write(kx.out(lid))
        return gp

    logic = KN5(f"{lid}_race")

    def marking(station, offset, width, depth, mat, name):
        i = gp.index(station)
        center = gp.xy[i] + gp.r[i] * offset
        mid = np.array([center - depth / 2 * gp.f[i], center + depth / 2 * gp.f[i]])
        z = np.full(2, gp.z[i] + .014)
        ribbon(k, name, mid - width / 2 * gp.r[i], mid + width / 2 * gp.r[i], z, z, mat)
    marking(0, 0, 2 * gp.half[0], .45, white, "hhr_finish")
    for i in range(20):
        s_ = -12 - i * 8
        off = (-1 if i % 2 else 1) * 3
        dummy(logic, f"AC_START_{i}", gp, s_, off)
        marking(s_ + 2.5, off, 2.6, .15, white, "hhr_grid")
        for side in (-1, 1):
            marking(s_ + 1.8, off + 1.24 * side, .12, 1.5, white, "hhr_grid")
        dummy(logic, f"AC_PIT_{i}", pit, 265 + i * 9, 2.3)
    for i, s_ in enumerate((0, gp.length * .33, gp.length * .68)):
        for side, off in [("L", -11), ("R", 11)]:
            dummy(logic, f"AC_TIME_{i}_{side}", gp, s_, off, 0)
    dummy(logic, "AC_HOTLAP_START_0", gp, -200)
    # Bremstafeln: Agip (Einfahrt Motodrom), Ostkurve bzw. Schikanen-Einfahrten
    apex = [(468930, 5463920)]
    if schik:
        for (cx, cy), amp, L in CHICANES:
            i = int(np.argmin(np.linalg.norm(gp.xy - [cx, cy], axis=1)))
            apex.append(tuple(gp.xy[(i - int(L / 2 / gp.step)) % len(gp.xy)]))
    else:
        apex.append((470700, 5465140))
    G.brake_boards(k, gp, pit, apexes=apex)
    paddock(k, gp, pit, white, steel)
    guide_signs(k, access, white)
    portal_xy = np.asarray([tunnel.interpolate(s_).coords[0] for s_ in np.linspace(0, tunnel.length, 28)])
    underpass(k, tunnel, terrain.heights(portal_xy), concrete)
    k.write(root / f"{lid}_course.kn5")
    logic.write(root / f"{lid}_logic.kn5")
    G.ai_file(layout / "ai/fast_lane.ai", gp)
    G.ai_file(layout / "ai/pit_lane.ai", pit)
    surf = SURFACES.strip().split("[SURFACE_")
    for i, s_ in enumerate(surf):
        if "KEY=GRASS" in s_ or "KEY=DIRT" in s_ or "KEY=SAND" in s_:
            surf[i] = s_.replace("IS_VALID_TRACK=1", "IS_VALID_TRACK=0")
    (layout / "data/surfaces.ini").write_text("[SURFACE_".join(surf) + "\n")
    details = G.BLOCKS + [(465, 5462)]
    names = [f"{lid}_logic.kn5", f"{lid}_course.kn5"] + [f"block_{e}_{n}.kn5" for e, n in details]
    names += [f"far_{e}_{n}.kn5" for e in range(461, 476, 2) for n in range(5456, 5472, 2) if (e, n) not in details]
    names += ["trees.kn5", "hockenheim_venue_alt.kn5"]
    (root / f"models_{lid}.ini").write_text("".join(f"[MODEL_{i}]\nFILE={v}\nPOSITION=0,0,0\nROTATION=0,0,0\n\n"
                                                    for i, v in enumerate(names)))
    low = gp.xy.min(0) - 65
    high = gp.xy.max(0) + 65
    scale = (high[0] - low[0]) / 1024
    H = int(np.ceil((high[1] - low[1]) / scale))
    img = Image.new("RGBA", (1024, H))
    draw = ImageDraw.Draw(img)
    for ln, width in [(pit, 2), (gp, 5)]:
        q = np.column_stack(((ln.xy[:, 0] - low[0]) / scale, (high[1] - ln.xy[:, 1]) / scale))
        draw.line([tuple(p) for p in q] + ([tuple(q[0])] if ln.closed else []), fill="white", width=width)
    img.save(layout / "map.png")
    img.thumbnail((512, 512))
    img.save(ui / "outline.png")
    (layout / "data/map.ini").write_text(f"[PARAMETERS]\nWIDTH=1024\nHEIGHT={H}\nMARGIN=0\nSCALE_FACTOR={scale}\n"
                                         f"X_OFFSET={G.ORIGIN_E - low[0]}\nZ_OFFSET={high[1] - G.ORIGIN_N}\n"
                                         f"DRAWING_SIZE=10\nMAX_SIZE=1024\n")
    _ui_preview(ui, low, high)
    (ui / "ui_track.json").write_text(json.dumps(dict(
        name=var["name"], description=var["desc"] + CREDITS, length=f"{gp.length:.0f} m", width="11–16 m",
        pitboxes="20", run="clockwise", country="Germany", city="Hockenheim", year=1966 if not schik else 1982,
        tags=["circuit", "race", "Germany", "historic"], author="heidelberg-rhein-neckar", version="1.0"),
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{lid}: {gp.length:.1f} m, Kies {kies_m2:.0f} m², Leitplanken {rails_m:.0f} m, {rails} Motodrom-Schutzwände, "
          f"max. Längsneigung {max(abs(np.roll(gp.z, 1) - gp.z)) / gp.step:.1%}")
    # Wald 7,5 m (vorher 9) ab Fahrbahnrand – Planke steht bei 5 m; hinter Kies/Zaun 4,5 m frei
    return shapely.union_all([_corridor(gp, 7.5), kies.buffer(4.5)]), (_corridor(gp, 4.5), _corridor(gp, 1.5))


def _ui_preview(ui, low, high):
    """Luftbild über den ganzen Kurs (Kacheln 468–470 × 5463–5465, 2 m/px) als ui/preview.png."""
    from PIL import Image
    can = Image.new("RGB", (1500, 1500))
    for e in (468, 469, 470):
        for n in (5463, 5464, 5465):
            f = DOP_DIR / f"{e}_{n}.jpg"
            if f.exists():
                with Image.open(f) as src:
                    can.paste(src.convert("RGB").resize((500, 500)), ((e - 468) * 500, (5465 - n) * 500))
    x0, y0 = (low[0] - 468000) / 2, (5466000 - high[1]) / 2
    x1, y1 = (high[0] - 468000) / 2, (5466000 - low[1]) / 2
    can.crop((int(x0), int(y0), int(x1), int(y1))).resize((1000, int(1000 * (y1 - y0) / (x1 - x0)))).save(ui / "preview.png")


def _corridor(gp, extra):
    """Fläche Fahrbahn + extra m je Seite (variable Breite)."""
    L = gp.xy + gp.r * (gp.half + extra)[:, None]
    R = gp.xy - gp.r * (gp.half + extra)[:, None]
    polys = []
    n = len(gp.xy)
    for a in range(0, n, 20):
        b = min(a + 21, n)
        idx = np.r_[np.arange(a, b), [0] if b == n else []].astype(int)
        q = shapely.Polygon(np.vstack([L[idx], R[idx][::-1]]))
        polys.append(q.buffer(0))
    return shapely.union_all(polys)


def profil():
    """Soll-Längsprofil der Waldschleife -> alt/profil.npz (für hhr_trasse.apply beim Blockbau).
    Daten: Wald = Median DGM quer über die Fahrbahn, Motodrom = heutige Kurshöhe (fest). Robuste Glättung (σ 35 m,
    Dünen/Erdwall werden herausgewichtet)."""
    import hockenheim_gp as G
    from geo import sample
    terrain = G.Terrain(False, bounds=(-7950, -4900, 3500, 5750))
    out = {}
    lanes = {}
    for key, name in (("a", "alt"), ("b", "alt_schik")):
        xy0 = np.asarray(json.loads((ALT / f"linie_{name}.json").read_text()), float)
        lanes[key] = G.Lane(np.vstack([xy0, xy0[:1]]), True, terrain, half=_half)
    a = lanes["a"]
    n = len(a.xy)
    forest = ~shapely.contains_xy(MOTO, a.xy[:, 0], a.xy[:, 1])
    cols = [sample(*(a.xy + a.r * (a.half * f)[:, None]).T) for f in np.linspace(-0.8, 0.8, 9)]
    dgm = np.median(np.stack(cols), 0)
    data = np.where(forest, dgm, a.z - 0.035)
    sig = 35.0 / a.step
    # Erdwall an der Nordkurven-Ausfahrt (seit 2002 aufgeschüttet, bis 107,7 m): nicht als Datenpunkt, durchstechen
    wall = np.linalg.norm(a.xy - NORD_WALL, axis=1) < 60.0
    w0 = np.where(forest, 1.0, 50.0) * ~wall
    w = w0.copy()
    for _ in range(6):
        fit = gaussian_filter1d(w * data, sig, mode="wrap") / gaussian_filter1d(w, sig, mode="wrap")
        r = data - fit
        w = np.where(forest, 1.0 / (1.0 + (r / 0.5) ** 2), 50.0) * ~wall
    # durch den Wall gleichmäßig fallen (Rampe zwischen den Rändern), Übergänge leicht runden
    wi = np.flatnonzero(wall)
    i0, i1 = wi.min() - 1, wi.max() + 1
    fit[i0:i1 + 1] = np.interp(np.arange(i0, i1 + 1), [i0, i1], [fit[i0], fit[i1]])
    k = np.arange(i0 - 40, i1 + 41) % n
    fit[k] = gaussian_filter1d(fit[k], 10.0 / a.step, mode="nearest")
    g = np.clip(gaussian_filter1d(forest.astype(float), 15.0 / a.step, mode="wrap") * 2 - 0.5, 0, 1)
    out.update(xy_a=a.xy, z_a=fit, half_a=a.half, g_a=g)
    b = lanes["b"]
    from scipy.spatial import cKDTree
    _, j = cKDTree(a.xy).query(b.xy)
    out.update(xy_b=b.xy, z_b=fit[j], half_b=b.half, g_b=g[j])
    np.savez(ALT / "profil.npz", **out)
    sl = np.abs(np.diff(np.r_[fit, fit[:1]])) / a.step
    dz = fit - dgm
    print(f"Profil: {n} Stationen, Wald {forest.sum() * a.step:.0f} m, max Steigung Wald {sl[forest].max():.1%}, "
          f"Auftrag max {dz[forest].max():.2f} m, Abtrag max {-dz[forest].min():.2f} m, "
          f"|dz| Mittel {np.abs(dz[forest]).mean():.2f} m")
    for i in np.argsort(-np.abs(dz) * forest)[:8]:
        print(f"   s={i * a.step:5.0f} {np.round(a.xy[i]).astype(int)}  Soll {fit[i]:.2f}  DGM {dgm[i]:.2f}")


def bau():
    import shapely as _s
    corr_trees, corr_venue = [], []
    for lid in VARIANTS:
        ct, cv = build_layout(lid)
        corr_trees.append(ct)
        corr_venue.append(cv)
    # Baumfreie Fläche (Basis: Stand vor dem alten Kurs) + Trasse
    base = _s.from_wkb((BUILD / "hockenheim_baumfrei_vor_alt.wkb").read_bytes())
    alt = _s.union_all(corr_trees)
    (ALT / "baumfrei_alt.wkb").write_bytes(_s.to_wkb(alt))
    (DATA / "osm" / "hockenheim_baumfrei.wkb").write_bytes(_s.to_wkb(_s.union_all([base, alt])))
    print(f"Baumfrei: +{alt.area / 1e4:.1f} ha")
    # Tribünen/Zäune ohne die Teile auf der alten Trasse (nur wo sie vom GP abweicht)
    import hockenheim_venue as V
    gpl, _ = V._gp_line()
    # Fahrbahn der alten Strecke + 1,5 m überall frei; bis 4,5 m nur wo sie vom GP abweicht (Boxenmauer am Start bleibt)
    excl = _s.union_all([c[0] for c in corr_venue]).difference(gpl.buffer(12.0))
    excl = _s.union_all([excl] + [c[1] for c in corr_venue])
    V.build(out=OUT / "package" / "hockenheim_venue_alt.kn5", exclude=excl)


def install():
    import shutil
    from hockenheim_gp import TRACK
    root = OUT / "package"
    for lid in VARIANTS:
        for f in (f"{lid}_course.kn5", f"{lid}_logic.kn5", f"models_{lid}.ini"):
            shutil.copy2(root / f, TRACK / f)
        for sub in (lid, f"ui/{lid}"):
            if (TRACK / sub).exists():
                shutil.rmtree(TRACK / sub)
            shutil.copytree(root / sub, TRACK / sub)
    shutil.copy2(root / "hockenheim_venue_alt.kn5", TRACK / "hockenheim_venue_alt.kn5")
    print("installiert ->", TRACK)


def preview(lines, path):
    from PIL import Image, ImageDraw
    X0, X1, Y0, Y1 = 468100, 471000, 5463600, 5465500
    S = 2.0
    can = Image.new("RGB", (int((X1 - X0) / S), int((Y1 - Y0) / S)))
    for e in range(X0 // 1000, X1 // 1000 + 1):
        for n in range(Y0 // 1000, Y1 // 1000 + 1):
            p = DOP_DIR / f"{e}_{n}.jpg"
            if p.exists():
                t = Image.open(p).convert("RGB").resize((int(1000 / S), int(1000 / S)))
                can.paste(t, (int((e * 1000 - X0) / S), int((Y1 - (n + 1) * 1000) / S)))
    dr = ImageDraw.Draw(can)
    for xy, col in lines:
        dr.line([((x - X0) / S, (Y1 - y) / S) for x, y in np.vstack([xy, xy[:1]])], fill=col, width=2)
    can.save(path)


def main():
    ALT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:2] == ["linie"]:
        a, b = centerline(False), centerline(True)
        for name, xy in (("alt", a), ("alt_schik", b)):
            L = np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1).sum()
            (ALT / f"linie_{name}.json").write_text(json.dumps(np.round(xy, 2).tolist()))
            print(f"{name}: {L:.0f} m, {len(xy)} Punkte")
        preview([(a, (255, 230, 0)), (b, (255, 40, 40))], ALT / "linie_vorschau.png")
    elif sys.argv[1:2] == ["profil"]:
        profil()
    elif sys.argv[1:2] == ["bau"]:
        bau()
    elif sys.argv[1:2] == ["install"]:
        install()


if __name__ == "__main__":
    main()
