"""Tiefgarage unter dem Bismarckgarten, Heidelberg -> build/parkhaus.kn5

Vorbild ist die Zufahrt der Tiefgarage P4 „Sofienquartier“: Rampe abwärts an der Sofienstraße (OSM-Weg 27619483),
Tunnel unter dem Park (131478148, hier in roads.DROP_WAYS), Rampe aufwärts zur Bismarckstraße (131478146).
Vom Inneren gibt es keine Daten -> frei entworfen: 3 Ebenen (-1/-2/-3) je 40 x 32,7 m, zwei Fahrgassen,
3 Stellplatzreihen (33 Plätze je Ebene), gerade Zweirichtungsrampen übereinander im Weststreifen.

Lokales Achsensystem: Ursprung = Einfahrtsportal, x = Fahrtrichtung der Sofienstraße (NNW), y = links (WSW), z = m ü. NN.

    Einbindung (wie tunnels.py):
      roads.load_roads      -> road_changes(roads)   Rampe neben die Sofienstraße legen, zwei kurze Tunnelstücke ergänzen
      tunnels.init (Ende)   -> register(roads)       Längsprofile, bedeckte Stücke, Portalzonen
      make_track            -> kopiert parkhaus.kn5, ext_config()
    python parkhaus.py          baut build/parkhaus.kn5
    python parkhaus.py pruefen  Überdeckung und Maße prüfen
"""
import sys
from collections import defaultdict

import numpy as np
import shapely

W_SOFIEN = 132613359          # Sofienstraße (Richtungsfahrbahn Nord), Knoten 1 = Abzweig der Rampe
W_IN = 27619483               # Einfahrtsrampe
W_OUT = 131478146             # Ausfahrtsrampe (Portal -> Bismarckstraße)
W_OUT2 = 1493876019           # Anschluss an die Bismarckstraße (bleibt, liefert die Endhöhe)
ID_IN_T = 990000000101        # bedecktes Stück Portal -> Halle
ID_OUT_T = 990000000102       # bedecktes Stück Halle -> Portal
N_JUNCTION, N_PORTAL_IN, N_PORTAL_OUT = 1446890324, 1446890353, 1446890391

OFFSET = 8.3                  # m Rampenachse westlich der Sofienstraßen-Achse (4,75 Fahrbahn + Wand + halbe Rampe)
MERGE_LEN = 30.0              # m bis die Rampe ganz ausgeschert ist; erst danach geht es abwärts
PORTAL_N = 5473153.5          # Hochwert des Einfahrtsportals
RAMP_W = 4.0
ZPAD = 0.3                    # Reichweite des Rampenprofils über den Fahrbahnrand hinaus (roads.make_road_z)
SHOULDER = 0.9                # wie tunnels.SHOULDER -> halbe Röhrenbreite 2,9 m
Z_PORTAL_IN, Z_PORTAL_OUT = 109.0, 108.9
Z1, DZ, CLEAR, SLAB = 108.6, 2.6, 2.3, 0.3
LEVELS = 3
# Halle (lokal)
X0, X1, Y0, Y1 = 6.0, 46.0, -3.0, 29.7
ROW_A, ROW_B, AISLE2, ROW_C = (3.0, 7.8), (7.8, 12.6), (12.6, 18.6), (18.6, 23.4)
YS0 = 23.7                    # Rampenstreifen YS0..Y1, Trennwand ROW_C[1]..YS0
BAY_X0, BAY_X1, BAYS = 12.0, 40.0, 11
XR0, XR1 = 15.0, 37.0         # Rampe zwischen den Ebenen
Y_OUT = 15.6                  # Achse der Ausfahrt in der Nordwand
HALF = RAMP_W / 2 + SHOULDER
LOD_OUT = 300.0

_F = {}                       # Achsensystem: P0, a, b, Linien


def zlev(k):
    """Fußbodenhöhe der Ebene k = 1..3."""
    return Z1 - DZ * (k - 1)


def _ramp_drop(u):
    """Höhenverlust der Zwischenrampe nach u m (3 m mit 6 %, 16 m mit 14 %, 3 m mit 6 % = 2,60 m)."""
    u = np.asarray(u, float)
    return np.interp(u, [0.0, 3.0, 19.0, 22.0], [0.0, 0.18, 2.42, 2.60])


def _frame(raw):
    """Achsensystem aus der Rohgeometrie der Sofienstraße (vor dem Kurvenrunden) – einmal je Prozess."""
    if _F:
        return _F
    sof = np.asarray(raw[W_SOFIEN]["xy"], float)[:, :2]
    out = np.asarray(raw[W_OUT]["xy"], float)[:, :2]
    s1, s2, s3 = sof[1], sof[2], sof[3]
    a = (s3 - s2) / np.linalg.norm(s3 - s2)
    b = np.array([-a[1], a[0]])
    base = s2 + OFFSET * b
    s0 = (PORTAL_N - base[1]) / a[1]
    P0 = base + s0 * a
    # Einfahrtsrampe: von der Abzweigung weich auf den Versatz, dann parallel zur Sofienstraße bis zum Portal
    L = shapely.LineString([s1, s2, s3])
    d_end = float(np.linalg.norm(s2 - s1) + s0)
    ds = np.append(np.arange(0.0, d_end - 1.0, 2.0), d_end)
    pts = []
    for d in ds:
        p = np.array(L.interpolate(d).coords[0])
        q = np.array(L.interpolate(min(d + 0.5, L.length)).coords[0]) - np.array(L.interpolate(max(d - 0.5, 0)).coords[0])
        q /= np.linalg.norm(q)
        t = min(d / MERGE_LEN, 1.0)
        pts.append(p + OFFSET * t * t * (3 - 2 * t) * np.array([-q[1], q[0]]))
    pts[0], pts[-1] = s1, P0
    _F.update(P0=P0, a=a, b=b, ramp_in=np.array(pts), d_ramp=ds, p_out=out[0], out_xy=out)
    return _F


def to_utm(x, y):
    """lokal -> UTM (Ost, Nord)"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return (_F["P0"][0] + x * _F["a"][0] + y * _F["b"][0], _F["P0"][1] + x * _F["a"][1] + y * _F["b"][1])


def to_local(e, n):
    d = np.stack([np.asarray(e, float) - _F["P0"][0], np.asarray(n, float) - _F["P0"][1]], -1)
    return d @ _F["a"], d @ _F["b"]


def _exit_curve(n=9):
    """Achse des Ausfahrtsstücks lokal: aus der Nordwand (Richtung +x) weich zum Portal (Richtung des Einschnitts)."""
    px, py = to_local(*_F["p_out"])
    q = _F["out_xy"][1] - _F["out_xy"][0]
    q /= np.linalg.norm(q)
    hx, hy = float(q @ _F["a"]), float(q @ _F["b"])
    p0, p3 = np.array([X1, Y_OUT]), np.array([float(px), float(py)])
    L = np.linalg.norm(p3 - p0)
    p1, p2 = p0 + [L * 0.35, 0.0], p3 - np.array([hx, hy]) * L * 0.35
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


# ---------------------------------------------------------------- Straßennetz
def road_changes(roads):
    """Aus roads.load_roads: Einfahrtsrampe verlegen, Rampenbreiten setzen, zwei bedeckte Stücke ergänzen."""
    raw = {r["id"]: r for r in roads if r["id"] in (W_SOFIEN, W_IN, W_OUT)}
    if len(raw) < 3 or any(r["id"] == ID_IN_T for r in roads):
        return roads
    F = _frame(raw)
    r = raw[W_IN]
    line = F["ramp_in"]
    r["xy"] = line
    r["nodes"] = [N_JUNCTION] + [-(ID_IN_T * 100 + i) for i in range(1, len(line) - 1)] + [N_PORTAL_IN]
    for i in (W_IN, W_OUT):
        raw[i].update(width=RAMP_W, brf=None, zpad=ZPAD)
    tin = np.column_stack(to_utm(np.linspace(0, X0, 4), np.zeros(4)))
    tin[0] = F["P0"]
    c = _exit_curve()
    tout = np.column_stack(to_utm(c[:, 0], c[:, 1]))
    tout[-1] = F["p_out"]
    base = dict(hw="service", name="", ref="", lanes=None, width=RAMP_W, oneway="yes", bridge=False, tunnel=True,
                layer=-1, surface="asphalt", junction="", brf=None, fsz=None, zpad=ZPAD)
    roads.append(dict(base, id=ID_IN_T, xy=tin,
                      nodes=[N_PORTAL_IN] + [-(ID_IN_T * 1000 + i) for i in range(1, len(tin))]))
    roads.append(dict(base, id=ID_OUT_T, xy=tout,
                      nodes=[-(ID_OUT_T * 1000 + i) for i in range(len(tout) - 1)] + [N_PORTAL_OUT]))
    return roads


def _stations(r):
    L = r["line"]
    n = max(2, int(np.ceil(L.length / 2.0)) + 1)
    s = np.linspace(0, L.length, n)
    return s, np.array([L.interpolate(v).coords[0] for v in s])


def profiles(roads):
    """Längsprofile der vier Garagenwege -> {Weg-ID: (s, xy, z, bedeckt)}"""
    import roads as R
    by = {r["id"]: r for r in roads if r["id"] in (W_SOFIEN, W_IN, W_OUT, W_OUT2, ID_IN_T, ID_OUT_T)}
    out = {}
    # Einfahrt: solange sie ausschert, liegt sie auf der Höhe der Sofienstraße; danach mit weichem Beginn abwärts
    r = by[W_IN]
    s, xy = _stations(r)
    sxy, sz = R.road_profile(by[W_SOFIEN])
    st = np.r_[0, np.cumsum(np.linalg.norm(np.diff(sxy, axis=0), axis=1))]
    z_street = np.interp(shapely.line_locate_point(by[W_SOFIEN]["line"], shapely.points(xy)), st, sz)
    s_top = float(shapely.line_locate_point(r["line"], shapely.Point(_F["ramp_in"][np.searchsorted(_F["d_ramp"], MERGE_LEN)])))
    z_top = float(np.interp(s_top, s, z_street))
    Lr, Lc = s[-1] - s_top, 8.0
    g = (z_top - Z_PORTAL_IN) / (Lr - Lc / 2)
    u = np.clip(s - s_top, 0, None)
    z = np.where(s <= s_top, z_street, z_top - np.where(u < Lc, g * u * u / (2 * Lc), g * (u - Lc / 2)))
    out[W_IN] = (s, xy, z, False)
    r = by[ID_IN_T]
    s, xy = _stations(r)
    out[ID_IN_T] = (s, xy, Z_PORTAL_IN + (Z1 - Z_PORTAL_IN) * s / s[-1], True)
    r = by[ID_OUT_T]
    s, xy = _stations(r)
    out[ID_OUT_T] = (s, xy, Z1 + (Z_PORTAL_OUT - Z1) * s / s[-1], True)
    r = by[W_OUT]
    s, xy = _stations(r)
    z_end = float(R.road_profile(by[W_OUT2])[1][0]) if W_OUT2 in by else float(R.node_z(r["nodes"][-1], r["xy"][-1], r["w"]))
    out[W_OUT] = (s, xy, Z_PORTAL_OUT + (z_end - Z_PORTAL_OUT) * s / s[-1], False)
    return out, by


def register(roads):
    """Am Ende von tunnels.init: Profile, Portal-/Einschnittszonen und bedeckte Stücke eintragen."""
    import roads as R
    import tunnels as T
    from geo import sample
    if not _F or ID_IN_T in T._INFO:
        return
    prof, by = profiles(roads)
    for wid, (s, xy, z, covered) in prof.items():
        r = by[wid]
        R._PROFILES[wid] = (xy, z)
        R._NODEZ[r["nodes"][0]] = float(z[0]) if wid != W_IN else R._NODEZ.get(r["nodes"][0], float(z[0]))
        if wid != W_OUT:
            R._NODEZ[r["nodes"][-1]] = float(z[-1])
        T._INFO[wid] = dict(xy=xy, z=z, s=s, runs=[(0.0, float(s[-1]))] if covered else [], r=r,
                            clear=sample(xy[:, 0], xy[:, 1]) - z)
        T.ROOF_FIX[wid] = CLEAR + 0.5
        if covered:
            R.TUNNEL_COVER[wid] = shapely.MultiLineString([r["line"]])


def stellplaetze():
    """alle 99 Stellplätze als Startplätze [(p[E,N], z, Kurs °)], Wagen mit der Front zur Fahrgasse.
    Reihenfolge: Ebene -1 zuerst, je Ebene Reihe B/C (Gasse zur Ausfahrt) vor Reihe A, vom Ausfahrtsende her.
    Braucht das Achsensystem (roads.load_roads -> road_changes)."""
    if not _F:
        raise RuntimeError("parkhaus: Achsensystem fehlt (erst roads.load_roads aufrufen)")
    bay = (BAY_X1 - BAY_X0) / BAYS
    kurs = lambda dy: float(np.degrees(np.arctan2(dy * _F["b"][0], dy * _F["b"][1])) % 360)     # Blick +y oder -y
    out = []
    for k in range(1, LEVELS + 1):
        for (ya, yb), dy in ((ROW_B, 1.0), (ROW_C, -1.0), (ROW_A, -1.0)):
            for i in reversed(range(BAYS)):
                e, n = to_utm(BAY_X0 + (i + 0.5) * bay, (ya + yb) / 2 + 0.35 * dy)   # 35 cm zur Gasse: Heck frei von Rückwand/Stützen
                out.append((np.array([float(e), float(n)]), zlev(k) + 0.3, kurs(dy)))
    return out


def trench(extra=0.6):
    """Die Straßenbahngleise am
    Westrand der Sofienstraße liegen dort, wo die Rampe eingeschnitten ist -> Gleise und Schotterbett folgten der
    Rampe nach unten und standen am Portal als senkrechter Block in der Einfahrt. Liefert den Grundriss der offenen,
    abgesenkten Rampenstücke (plus Portalbereich), in dem rails.py nichts baut."""
    import tunnels as T
    polys = []
    for wid, cov in ((W_IN, ID_IN_T), (W_OUT, ID_OUT_T)):
        inf = T._INFO.get(wid)
        if not inf:
            continue
        z = inf["z"]
        low = z < max(z[0], z[-1]) - 0.25             # unter Straßenhöhe (das DGM hat dort selbst eine Senke)
        if not low.any():
            continue
        i0, i1 = int(np.argmax(low)), len(low) - int(np.argmax(low[::-1]))
        xy = inf["xy"][max(0, i0 - 1):i1]
        if len(xy) >= 2:
            polys.append(shapely.LineString(xy).buffer(HALF + extra, cap_style="flat"))
        c = T._INFO.get(cov)                          # Portal: einige Meter in die Röhre hinein mit abdecken
        if c is not None:
            end = c["xy"][0] if wid == W_IN else c["xy"][-1]
            polys.append(shapely.Point(end).buffer(HALF + extra + 1.0))
    return shapely.union_all(polys) if polys else shapely.Polygon()


# ---------------------------------------------------------------- Geometrie
WALL_UV = 3.0                 # m je Texturkachel an Wänden und Stützen (v = 0 am Wandfuß)


def _tex_boden():
    """beschichteter Estrich, Kachel
    4 m – feine Körnung, Wolken, Reifenabrieb in Fahrtrichtung, dunkle Fuge am Kachelrand. Selbst gezeichnet."""
    import textures
    from PIL import Image, ImageDraw, ImageFilter
    S = 1024
    n = textures._noise(S, [(0.7, 5.0), (3.0, 3.0), (22, 6.0), (90, 7.0)], 41)
    v = 104 + n
    rng = np.random.default_rng(42)
    spr = (rng.random((S, S)) > 0.992) * rng.uniform(-30, 38, (S, S))               # Einstreu-Chips der Beschichtung
    v += spr
    marks = Image.new("L", (S, S), 0)                                               # Reifenspuren (weiche dunkle Bögen)
    d = ImageDraw.Draw(marks)
    for _ in range(26):
        x0, y0 = rng.integers(-200, S, 2)
        r = int(rng.integers(260, 900))
        a0 = float(rng.uniform(0, 360))
        d.arc([x0, y0, x0 + r, y0 + r], a0, a0 + float(rng.uniform(25, 70)), fill=int(rng.integers(60, 150)), width=int(rng.integers(5, 11)))
    m = np.asarray(marks.filter(ImageFilter.GaussianBlur(2.2)), np.float32) / 255.0
    v -= 34 * m
    fug = np.zeros((S, S), np.float32)
    fug[:3], fug[-3:], fug[:, :3], fug[:, -3:] = 1, 1, 1, 1                         # Dehnfuge alle 4 m
    v -= 30 * fug
    v = np.clip(v, 30, 190)
    return np.stack([v * 0.98, v, v * 1.04], -1).astype(np.uint8)


def _tex_wand():
    """Gestrichene Betonwand, Kachel 3 x 3 m, Zeile 0 = Wandfuß: dunkler Sockel mit Schrammen, Schalungsfugen alle
    1,5 m, Ankerlöcher, Laufspuren von oben."""
    import textures
    from PIL import Image, ImageDraw, ImageFilter
    S = 1024
    px = S / WALL_UV                                                                 # Pixel je Meter
    n = textures._noise(S, [(0.8, 3.0), (5, 3.0), (40, 5.0)], 43)
    v = 205 + n
    h = np.arange(S, dtype=np.float32)[:, None] / px                                # Höhe über dem Wandfuß (m)
    v -= 62 * np.clip(1 - h / 0.14, 0, 1)                                           # Sockelstreifen
    v -= 26 * np.clip(1 - h / 0.75, 0, 1) ** 2                                      # Spritzschmutz bis 0,75 m
    rng = np.random.default_rng(44)
    im = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(im)
    for _ in range(40):                                                             # Stoßstangen-Schrammen 0,3–0,7 m
        x = int(rng.integers(0, S)); y = int(rng.uniform(0.28, 0.72) * px)
        d.line([x, y, x + int(rng.integers(20, 130)), y + int(rng.integers(-6, 7))], fill=int(rng.integers(50, 140)), width=int(rng.integers(1, 4)))
    for _ in range(14):                                                             # Laufspuren von der Decke
        x = int(rng.integers(0, S)); y1 = int(rng.uniform(1.4, 2.4) * px)
        d.line([x, y1, x + int(rng.integers(-4, 5)), S], fill=int(rng.integers(25, 70)), width=int(rng.integers(3, 9)))
    v -= 0.5 * np.asarray(im.filter(ImageFilter.GaussianBlur(1.6)), np.float32)
    for xm in (0.0, 1.5):                                                           # Schalungsfugen senkrecht
        x = int(xm * px); v[:, max(x - 1, 0):x + 2] -= 28
    y = int(1.5 * px); v[y - 1:y + 2] -= 20                                         # waagrecht auf 1,5 m
    yy, xx = np.mgrid[0:S, 0:S]
    for xm in (0.3, 1.2, 1.8, 2.7):                                                 # Ankerlöcher
        for ym in (0.5, 2.0):
            v -= 45 * np.exp(-(((xx - xm * px) ** 2 + (yy - ym * px) ** 2) / (0.022 * px) ** 2))
    v = np.clip(v, 40, 235)
    return np.stack([v, v * 0.99, v * 0.955], -1).astype(np.uint8)


def _tex_decke():
    """Sichtbeton mit Brettschalung, Kachel 4 m."""
    import textures
    S = 512
    n = textures._noise(S, [(0.8, 3.5), (8, 4.0), (50, 5.0)], 45)
    rng = np.random.default_rng(46)
    v = 150 + n + np.repeat(rng.uniform(-7, 7, 32), S // 32)[None, :]                # Bretter 12,5 cm
    v[:, ::S // 32] -= 10
    v[::S // 2] -= 12
    return np.stack([np.clip(v, 60, 215)] * 3, -1).astype(np.uint8)


def _tex_stuetze():
    """Betonstütze, unten 1,2 m gelb-schwarz schraffierter Anfahrschutz (Kachel 3 m, Zeile 0 = Fuß)."""
    import textures
    S = 512
    px = S / WALL_UV
    n = textures._noise(S, [(0.8, 3.0), (6, 4.0)], 47)
    yy, xx = np.mgrid[0:S, 0:S]
    g = 176 + n
    rgb = np.stack([g, g, g * 0.97], -1)
    st = ((xx + yy) // int(0.14 * px)) % 2 == 0
    warn = yy < 1.2 * px
    gelb = np.stack([226 + n, 178 + n, 30 + 0 * n], -1)
    schw = np.stack([34 + n, 34 + n, 36 + n], -1)
    rgb = np.where(warn[..., None], np.where(st[..., None], gelb, schw), rgb)
    rgb -= (38 * np.clip(1 - yy / (0.5 * px), 0, 1))[..., None]                     # unten abgestoßen/verschmutzt
    return np.clip(rgb, 0, 255).astype(np.uint8)


class Mesh:
    """Sammelt Vierecke in lokalen Koordinaten; Sichtseite = Seite, auf die `normal` zeigt."""

    def __init__(self):
        self.parts = defaultdict(lambda: [[], [], [], 0])

    def quad(self, name, mat, p, normal, uv=2.0):
        p = np.asarray(p, float)
        e1, e2 = np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[3] - p[0])
        uvq = np.array([[0, 0], [e1, 0], [e1, e2], [0, e2]]) / uv
        fn = np.cross(p[1] - p[0], p[2] - p[0])
        if np.dot(fn, normal) < 0:           # UV mitdrehen – v = 0 bleibt am ersten Punkt (Wandfuß)
            p, uvq = p[::-1], uvq[::-1]
        g = self.parts[(name, mat)]
        k = g[3]
        g[0].append(p)
        g[1].append([[k, k + 1, k + 2], [k, k + 2, k + 3]])
        g[2].append(uvq)
        g[3] += 4

    def rect_h(self, name, mat, xa, xb, ya, yb, z, up=True, cell=8.0, zfun=None):
        """waagrechte (oder mit zfun(x) längs geneigte) Fläche, in Felder zerlegt"""
        xs = np.linspace(xa, xb, max(2, int(np.ceil((xb - xa) / cell)) + 1))
        ys = np.linspace(ya, yb, max(2, int(np.ceil((yb - ya) / cell)) + 1))
        for i in range(len(xs) - 1):
            za, zb = (z, z) if zfun is None else (zfun(xs[i]), zfun(xs[i + 1]))
            for j in range(len(ys) - 1):
                self.quad(name, mat, [(xs[i], ys[j], za), (xs[i + 1], ys[j], zb), (xs[i + 1], ys[j + 1], zb),
                                      (xs[i], ys[j + 1], za)], (0, 0, 1 if up else -1), uv=4.0)

    def wall(self, name, mat, pa, pb, z0, z1, normal, both=False):
        """senkrechte Wand von pa nach pb (lokal x, y)"""
        q = [(pa[0], pa[1], z0), (pb[0], pb[1], z0), (pb[0], pb[1], z1), (pa[0], pa[1], z1)]
        self.quad(name, mat, q, (normal[0], normal[1], 0), uv=WALL_UV)
        if both:
            self.quad(name, mat, q, (-normal[0], -normal[1], 0), uv=WALL_UV)

    def box(self, name, mat, xa, xb, ya, yb, z0, z1):
        for pa, pb, n in (((xa, ya), (xb, ya), (0, -1)), ((xb, ya), (xb, yb), (1, 0)), ((xb, yb), (xa, yb), (0, 1)),
                          ((xa, yb), (xa, ya), (-1, 0))):
            self.wall(name, mat, pa, pb, z0, z1, n)


def hall(m):
    bay = (BAY_X1 - BAY_X0) / BAYS
    for k in range(1, LEVELS + 1):
        z = zlev(k)
        top = z + CLEAR + (SLAB if k > 1 else 0.0)        # Außenwände laufen durch die Decke der unteren Ebenen
        # Böden
        m.rect_h("1ROAD_ph_boden", "ph_floor", X0, X1, Y0, YS0, z)
        m.rect_h("1ROAD_ph_boden", "ph_floor", X0, XR0, YS0, Y1, z)
        m.rect_h("1ROAD_ph_boden", "ph_floor", XR1, X1, YS0, Y1, z)
        if k == LEVELS:
            m.rect_h("1ROAD_ph_boden", "ph_floor", XR0, XR1, YS0, Y1, z)
        # Decken
        m.rect_h("ph_decke", "ph_ceiling", X0, X1, Y0, YS0, z + CLEAR, up=False)
        m.rect_h("ph_decke", "ph_ceiling", X0, XR0, YS0, Y1, z + CLEAR, up=False)
        m.rect_h("ph_decke", "ph_ceiling", XR1, X1, YS0, Y1, z + CLEAR, up=False)
        if k == 1:
            m.rect_h("ph_decke", "ph_ceiling", XR0, XR1, YS0, Y1, z + CLEAR, up=False)
        # Außenwände (Ebene -1 mit Einfahrt in der Süd- und Ausfahrt in der Nordwand)
        south = [(Y0, -HALF), (HALF, Y1)] if k == 1 else [(Y0, Y1)]
        north = [(Y0, Y_OUT - HALF), (Y_OUT + HALF, Y1)] if k == 1 else [(Y0, Y1)]
        segs = [((X0, ya), (X0, yb), (1, 0)) for ya, yb in south] + [((X1, ya), (X1, yb), (-1, 0)) for ya, yb in north]
        segs += [((X0, Y0), (X1, Y0), (0, 1)), ((X0, Y1), (X1, Y1), (0, -1))]
        for pa, pb, n in segs:
            m.wall("1WALL_ph_wand", "ph_wall", pa, pb, z, top, n)
            off = np.array(n) * 0.012                      # Farbband der Ebene
            m.wall(f"ph_band{k}", f"ph_band{k}", np.add(pa, off), np.add(pb, off), z + 0.9, z + 1.25, n)
        # Trennwand zwischen Stellplatzreihe C und Rampenstreifen
        m.box("1WALL_ph_wand", "ph_wall", BAY_X0, BAY_X1, ROW_C[1], YS0, z, top)
        if k == 1:                                         # Absturzsicherung über der Rampe zur -2
            m.wall("1WALL_ph_wand", "ph_wall", (XR1, YS0), (XR1, Y1), z - SLAB, z + CLEAR, (1, 0), both=True)
        else:                                              # Stirnseite der Decke, unter der die Rampe von oben ankommt
            m.wall("ph_decke", "ph_ceiling", (XR1, YS0), (XR1, Y1), z + CLEAR, z + CLEAR + SLAB, (-1, 0))
        if k == LEVELS:                                    # Keil unter der letzten Rampe schließen
            m.wall("1WALL_ph_wand", "ph_wall", (XR0, YS0), (XR0, Y1), z, z + CLEAR, (-1, 0))
        # Stützen zwischen den Reihen A und B
        for cx in np.linspace(BAY_X0, BAY_X1, 5):
            m.box("1WALL_ph_stuetze", "ph_column", cx - 0.25, cx + 0.25, ROW_A[1] - 0.2, ROW_A[1] + 0.2, z, z + CLEAR)
        # Stellplatzlinien
        for ya, yb in (ROW_A, ROW_B, ROW_C):
            for i in range(BAYS + 1):
                x = BAY_X0 + i * bay
                m.rect_h("ph_linien", "ph_paint", x - 0.06, x + 0.06, ya + 0.05, yb - 0.05, z + 0.012)
        m.rect_h("ph_linien", "ph_paint", BAY_X0, BAY_X1, ROW_A[1] - 0.06, ROW_A[1] + 0.06, z + 0.012, cell=40.0)
        # Leuchten: je Gasse alle 8 m, dazu die Rampenköpfe
        lights = [(x, 0.0) for x in (10, 18, 26, 34, 42)] + [(x, sum(AISLE2) / 2) for x in (10, 18, 26, 34, 42)]
        lights += [(10.5, (YS0 + Y1) / 2), (41.5, (YS0 + Y1) / 2)]
        if k == 1:
            lights += [(21.0, (YS0 + Y1) / 2), (31.0, (YS0 + Y1) / 2)]
        for lx, ly in lights:
            m.rect_h("ph_leuchten", "ph_light", lx - 0.75, lx + 0.75, ly - 0.14, ly + 0.14, z + CLEAR - 0.03, up=False)
    # lichtdichte Außenhülle. Innenwände und Decken stoßen stumpf
    # aneinander und sind nur von innen sichtbar – an den Kanten fiel Sonnenlicht durch (helle Fugen). Die Hülle sitzt
    # 0,25 m außerhalb, überlappt nach oben und unten und wirft nur Schatten (von innen nie zu sehen).
    o, zu, zo_ = 0.25, zlev(LEVELS) - 0.6, zlev(1) + CLEAR + 0.45   # Gelände darüber: mind. 111,76
    for pa, pb, n in (((X0 - o, Y0 - o), (X1 + o, Y0 - o), (0, -1)), ((X1 + o, Y0 - o), (X1 + o, Y1 + o), (1, 0)),
                      ((X1 + o, Y1 + o), (X0 - o, Y1 + o), (0, 1)), ((X0 - o, Y1 + o), (X0 - o, Y0 - o), (-1, 0))):
        ya, yb = sorted((pa[1], pb[1]))
        if pa[0] == pb[0] and pa[0] < X0:                  # Südwand: Einfahrt freilassen
            for a, b in ((ya, -HALF - o), (HALF + o, yb)):
                m.wall("ph_huelle", "ph_ceiling", (pa[0], a), (pa[0], b), zu, zo_, n, both=True)
            m.wall("ph_huelle", "ph_ceiling", (pa[0], -HALF - o), (pa[0], HALF + o), zu, zlev(1) - 0.3, n, both=True)
        elif pa[0] == pb[0]:                               # Nordwand: Ausfahrt freilassen
            for a, b in ((ya, Y_OUT - HALF - o), (Y_OUT + HALF + o, yb)):
                m.wall("ph_huelle", "ph_ceiling", (pa[0], a), (pa[0], b), zu, zo_, n, both=True)
            m.wall("ph_huelle", "ph_ceiling", (pa[0], Y_OUT - HALF - o), (pa[0], Y_OUT + HALF + o), zu, zlev(1) - 0.3, n, both=True)
        else:
            m.wall("ph_huelle", "ph_ceiling", pa, pb, zu, zo_, n, both=True)
    for zz, up in ((zlev(1) + CLEAR + 0.3, True), (zlev(LEVELS) - 0.3, False)):
        m.rect_h("ph_huelle", "ph_ceiling", X0 - 1.5, X1 + 1.5, Y0 - 1.5, Y1 + 1.5, zz, up=up, cell=60.0)
        m.rect_h("ph_huelle", "ph_ceiling", X0 - 1.5, X1 + 1.5, Y0 - 1.5, Y1 + 1.5, zz, up=not up, cell=60.0)
    # Rampen zwischen den Ebenen (Zweirichtung, 6 m breit)
    for k in range(1, LEVELS):
        zf = lambda x, k=k: zlev(k) - float(_ramp_drop(x - XR0))          # noqa: E731
        for xa, xb in ((XR0, XR0 + 3), (XR0 + 3, XR1 - 3), (XR1 - 3, XR1)):
            m.rect_h("1ROAD_ph_rampe", "ph_floor", xa, xb, YS0, Y1, 0, zfun=zf, cell=4.0)
            if k == 1:                                     # Unterseite = Decke über der Rampe zur -3
                m.rect_h("ph_decke", "ph_ceiling", xa, xb, YS0, Y1, 0, up=False, cell=4.0,
                         zfun=lambda x: zf(x) - SLAB)
        if k == 1:
            for lx in (21.0, 31.0):
                m.rect_h("ph_leuchten", "ph_light", lx - 0.75, lx + 0.75, 26.56, 26.84, zf(lx) - SLAB - 0.03, up=False)


PORTAL_HALF = RAMP_W / 2 + 0.05   # halbe Öffnung am Portal = Fahrbahnkante der offenen Rampe (dort steht die Stützmauer)
TAPER = 6.0                       # m, über die sich die Röhre zum Portal hin von HALF auf PORTAL_HALF verjüngt


def tube(m, axis, z, name, t_hall=None, hall_end=0, t_portal=None):
    """Rechteckröhre entlang einer lokalen Achse (n x 2) mit Höhen z: Boden, Wände, Decke.

      * t_hall = Tangente am Hallenende (Index hall_end): der Querschnitt liegt dort genau in der Hallenwand – vorher war
        er an der Ausfahrt leicht verdreht (Bogen), beidseits blieb ein 0,4 m breiter senkrechter Schlitz.
      * zum Portal hin verjüngt sich die Röhre auf die Fahrbahnbreite: vorher war sie dort 0,9 m je Seite breiter als die
        offene Rampe mit ihren Stützmauern, durch den Streifen sah man hinter die Mauer ins Leere."""
    t = np.gradient(axis, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    if t_hall is not None:
        t[hall_end] = np.asarray(t_hall, float) / np.linalg.norm(t_hall)
    if t_portal is not None:                               # Portalquerschnitt rechtwinklig zur offenen Rampe (Fotos
        t[-1 - hall_end if hall_end == 0 else 0] = np.asarray(t_portal, float) / np.linalg.norm(t_portal)   # 6.12.: Keil 12°)
    nrm = np.column_stack([-t[:, 1], t[:, 0]])
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(axis, axis=0), axis=1))]
    d_portal = s if hall_end != 0 else s[-1] - s          # Abstand vom Portalende
    hw = (PORTAL_HALF + (HALF - PORTAL_HALF) * np.clip(d_portal / TAPER, 0.0, 1.0))[:, None]
    L, Rr = axis + nrm * hw, axis - nrm * hw
    for i in range(len(axis) - 1):
        za, zb = z[i], z[i + 1]
        m.quad(f"1ROAD_ph_{name}", "ph_floor", [(*Rr[i], za), (*Rr[i + 1], zb), (*L[i + 1], zb), (*L[i], za)], (0, 0, 1), uv=4.0)
        m.quad("ph_decke", "ph_ceiling", [(*Rr[i], za + CLEAR), (*Rr[i + 1], zb + CLEAR), (*L[i + 1], zb + CLEAR),
                                          (*L[i], za + CLEAR)], (0, 0, -1), uv=4.0)
        for side, sg in ((L, -1), (Rr, 1)):
            n2 = nrm[i] * sg
            m.quad("1WALL_ph_wand", "ph_wall", [(*side[i], za), (*side[i + 1], zb), (*side[i + 1], zb + CLEAR),
                                                (*side[i], za + CLEAR)], (n2[0], n2[1], 0))
    mid = len(axis) // 2
    c, zc = axis[mid], z[mid]
    m.quad("ph_leuchten", "ph_light", [(c[0] - 0.75, c[1] - 0.14, zc + CLEAR - 0.03), (c[0] + 0.75, c[1] - 0.14, zc + CLEAR - 0.03),
                                       (c[0] + 0.75, c[1] + 0.14, zc + CLEAR - 0.03), (c[0] - 0.75, c[1] + 0.14, zc + CLEAR - 0.03)], (0, 0, -1))


def portal(m, c, t, z0, terr):
    """Portalwand quer zur Achse (Punkt c, Richtung t lokal): Flügel + Sturz, von beiden Seiten sichtbar."""
    n = np.array([-t[1], t[0]])
    top = max(terr + 0.9, z0 + CLEAR + 0.8)
    wing = HALF + 3.0
    ph = PORTAL_HALF                                   # Öffnung = Fahrbahnbreite (kein Spalt neben den Stützmauern)
    for oa, ob, za, zb in ((-wing, -ph, z0 - 1.0, top), (ph, wing, z0 - 1.0, top), (-ph, ph, z0 + CLEAR, top)):
        pa, pb = c + n * oa, c + n * ob
        m.wall("1WALL_ph_portal", "ph_portal", pa, pb, za, zb, t, both=True)


def build():
    import build as B
    import textures
    import tunnels as T
    from config import BUILD
    from geo import sample
    from kn5 import KN5
    B._init_worker()
    roads = B._W["roads"]
    if ID_IN_T not in T._INFO:
        raise SystemExit("Parkhaus-Wege sind nicht eingetragen (roads.load_roads / tunnels.init binden parkhaus.py ein?)")
    m = Mesh()
    hall(m)
    # bedeckte Stücke: Einfahrt gerade, Ausfahrt im Bogen
    zin = T._INFO[ID_IN_T]
    ax = np.column_stack(to_local(zin["xy"][:, 0], zin["xy"][:, 1]))
    def _ramp_dir(wid, am_ende):
        """Fahrtrichtung der offenen Rampe an ihrem Portalende (lokal) – danach richten sich Röhrenende und Portal."""
        rx = np.column_stack(to_local(T._INFO[wid]["xy"][:, 0], T._INFO[wid]["xy"][:, 1]))
        d = rx[-1] - rx[-2] if am_ende else rx[1] - rx[0]
        return d / np.linalg.norm(d)
    d_in, d_out = _ramp_dir(W_IN, True), _ramp_dir(W_OUT, False)
    tube(m, ax, zin["z"], "einfahrt", t_hall=(1.0, 0.0), hall_end=-1, t_portal=d_in)
    zo = T._INFO[ID_OUT_T]
    ax2 = np.column_stack(to_local(zo["xy"][:, 0], zo["xy"][:, 1]))
    tube(m, ax2, zo["z"], "ausfahrt", t_hall=(1.0, 0.0), hall_end=0, t_portal=d_out)
    for axis, zz, i, sign in ((ax, zin["z"], 0, 1), (ax2, zo["z"], -1, 1)):
        t = d_in if i == 0 else d_out                      # Portal rechtwinklig zur offenen Rampe
        e, n = to_utm(axis[i][0], axis[i][1])
        nn = np.array([-t[1], t[0]])
        pe, pn = to_utm(*(axis[i][None] + nn[None] * np.array([[-HALF], [0], [HALF]]) + t * (2.0 if i == 0 else -2.0)).T)
        terr = float(np.nanmax(sample(pe, pn)))
        portal(m, axis[i], t if i == 0 else -t, float(zz[i]), terr)
        # Füllwand je Seite vom Röhrenende bis 1,5 m an der Stützmauer der Rampe entlang (hinter der Mauer, 5 cm weiter
        # außen): schließt jeden Restspalt zwischen Portal und Mauerbeginn, auch wenn die Mauer niedriger anfängt.
        aus = -t if i == 0 else t                          # von der Röhre weg, die Rampe hinauf
        top = max(terr + 0.9, float(zz[i]) + CLEAR + 0.8)
        for sg in (-1.0, 1.0):
            pa = axis[i] + nn * sg * (PORTAL_HALF + 0.02)
            m.wall("1WALL_ph_portal", "ph_portal", pa, pa + aus * 1.5, float(zz[i]) - 1.0, top, -nn * sg, both=True)
    k = KN5("parkhaus")
    mats = {  # Name: (Farbe, ambient, diffus, Glanz)
        "ph_floor": ((92, 94, 98), 0.20, 0.52, 0.30), "ph_wall": ((196, 196, 190), 0.20, 0.55, 0.05),
        "ph_ceiling": ((150, 150, 148), 0.12, 0.50, 0.0), "ph_column": ((214, 176, 40), 0.18, 0.55, 0.05),
        "ph_paint": ((235, 235, 228), 0.25, 0.60, 0.05), "ph_light": ((255, 248, 232), 0.30, 0.30, 0.0),
        "ph_portal": ((150, 148, 140), 0.40, 0.45, 0.0),
        "ph_band1": ((40, 96, 190), 0.2, 0.55, 0.05), "ph_band2": ((48, 150, 70), 0.2, 0.55, 0.05),
        "ph_band3": ((220, 120, 30), 0.2, 0.55, 0.05),
    }
    from dds import dds_bc1
    from PIL import Image
    bilder = {"ph_floor": _tex_boden, "ph_wall": _tex_wand, "ph_ceiling": _tex_decke, "ph_column": _tex_stuetze}
    for name, (col, amb, dif, spec) in mats.items():
        k.add_texture(f"{name}.dds", dds_bc1(Image.fromarray(bilder[name]())) if name in bilder else textures.flat_dds(col))
        k.add_material(name, "ksPerPixel", {"ksAmbient": amb, "ksDiffuse": dif, "ksSpecular": spec, "ksSpecularEXP": 30.0,
                                            "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": f"{name}.dds"})
    ntri = 0
    for (name, mat), (P, Tq, UV, _) in sorted(m.parts.items()):
        P = np.vstack(P)
        e, n = to_utm(P[:, 0], P[:, 1])
        Pa = B.to_ac(e, n, P[:, 2])
        tri = np.vstack([np.asarray(t) for t in Tq])
        k.add_mesh(name, Pa, tri, mat, uv=np.vstack(UV).astype(np.float32), lod_out=LOD_OUT,
                   cast_shadows=name in ("ph_decke", "1WALL_ph_wand", "1WALL_ph_portal", "ph_huelle"))
        ntri += len(tri)
    # Stützmauern der beiden offenen Rampen (Gelände über dem Fahrbahnrand)
    nw = 0
    for wid in (W_IN, W_OUT):
        r = T._INFO[wid]["r"]
        for V, Tw in T.retaining_walls(r):
            uv = np.column_stack([np.r_[np.arange(len(V) // 2), np.arange(len(V) // 2)] * 0.5, V[:, 2] * 0.25])
            k.add_mesh(f"1WALL_ph_cut_{wid}", B.to_ac(V[:, 0], V[:, 1], V[:, 2]), Tw, "ph_portal",
                       uv=uv.astype(np.float32), lod_out=LOD_OUT, cast_shadows=True, group="1WALL_ph_cut")
            nw += 1
    out = BUILD / "parkhaus.kn5"
    k.write(out)
    print(f"Parkhaus: {LEVELS} Ebenen, {3 * BAYS * LEVELS} Stellplätze, {ntri} Dreiecke, {nw} Stützmauern -> {out} "
          f"({out.stat().st_size / 1e3:.0f} kB)")


def check():
    """Überdeckung: Gelände über Halle und Röhren muss über der Deckenoberkante liegen."""
    import build as B
    import tunnels as T
    from geo import sample
    B._init_worker()
    gx, gy = np.meshgrid(np.arange(X0 - 1, X1 + 1.01, 1.0), np.arange(Y0 - 1, Y1 + 1.01, 1.0))
    e, n = to_utm(gx.ravel(), gy.ravel())
    z = sample(e, n)
    top = Z1 + CLEAR + SLAB
    print(f"Portal Einfahrt E{_F['P0'][0]:.1f} N{_F['P0'][1]:.1f}; Ausfahrt lokal x={to_local(*_F['p_out'])[0]:.1f} y={to_local(*_F['p_out'])[1]:.1f}")
    print(f"Hallenecken (UTM): {[tuple(round(float(v), 1) for v in to_utm(x, y)) for x, y in ((X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1))]}")
    print(f"Deckenoberkante {top:.2f}; Gelände über der Halle: min {z.min():.2f}, 1 % {np.percentile(z, 1):.2f}, Median {np.median(z):.2f}")
    low = z < top + 0.15
    print(f"Punkte mit weniger als 15 cm Überdeckung: {int(low.sum())} von {len(z)}")
    for x, y, v in list(zip(gx.ravel()[low], gy.ravel()[low], z[low]))[:12]:
        print(f"   lokal x={x:.0f} y={y:.0f}: Gelände {v:.2f}")
    for wid in (W_IN, ID_IN_T, ID_OUT_T, W_OUT):
        d = T._INFO[wid]
        g = np.gradient(d["z"], d["s"]) * 100
        print(f"Weg {wid}: {d['s'][-1]:.1f} m, Höhe {d['z'][0]:.2f} -> {d['z'][-1]:.2f}, Gefälle {g.min():+.1f} .. {g.max():+.1f} %, "
              f"Gelände über Fahrbahn {d['clear'].min():+.2f} .. {d['clear'].max():+.2f} m")


def paved_fix(apply=True):
    """Rampen und Röhrenmündungen aus data/osm/paved_extra.wkb freischneiden.

    Der Platz-Umriss „Bismarckplatz“ asphaltiert den ganzen Streifen zwischen Park und Sofienstraße. Liegt die Rampe
    IN dieser Fläche, hat sie keinen eigenen Rand: die Nachbarpunkte bleiben auf Straßenhöhe und der Asphalt ragt
    schräg in die Rampe und in die Mündung (Probe 30.11.). Mit 0,7 m Abstand ringsum wird der Rampenrand eine echte
    Kante – das Gelände bleibt oben, tunnels.retaining_walls schließt die Lücke mit Stützmauern. Dazu fällt der alte
    4,4-m-Zufahrtsstreifen in OSM-Lage weg. Wiederholbar: geht immer von der Sicherung aus."""
    import pickle
    from shapely.ops import substring
    from config import OSM_DIR
    from roads import load_roads
    by = {r["id"]: r for r in load_roads() if r["id"] in (W_IN, W_OUT, ID_IN_T, ID_OUT_T)}
    p = OSM_DIR / "roads_dlm.pkl"
    if not p.exists():
        p = OSM_DIR / "roads.pkl"
    raw = next(r for r in pickle.load(open(p, "rb")) if r["id"] == W_IN)
    old_line = shapely.LineString(np.asarray(raw["xy"], float)[:, :2])
    lin, lout = by[W_IN]["line"], by[W_OUT]["line"]
    s_top = float(shapely.line_locate_point(lin, shapely.Point(_F["ramp_in"][np.searchsorted(_F["d_ramp"], MERGE_LEN)])))
    gap = RAMP_W / 2 + 0.7
    cut = shapely.union_all([
        substring(old_line, 8.0, old_line.length).buffer(2.6, cap_style="flat"),
        substring(lin, s_top - 4.0, lin.length).buffer(gap, cap_style="flat"),
        substring(lout, 0.0, lout.length - 6.0).buffer(gap, cap_style="flat"),
        by[ID_IN_T]["line"].buffer(HALF + 1.0, cap_style="flat"), by[ID_OUT_T]["line"].buffer(HALF + 1.0, cap_style="flat"),
        shapely.Point(lin.coords[-1]).buffer(HALF + 1.0), shapely.Point(lout.coords[0]).buffer(HALF + 1.0)])
    f, b = OSM_DIR / "paved_extra.wkb", OSM_DIR / "paved_extra_vor_parkhaus.wkb"
    if apply and not b.exists():
        b.write_bytes(f.read_bytes())
    old = shapely.from_wkb((b if b.exists() else f).read_bytes())
    new = shapely.make_valid(shapely.set_precision(shapely.difference(old, cut), 0.01))
    print(f"paved_extra.wkb: {old.area:.0f} -> {new.area:.0f} m² (Rampen und Mündungen freigeschnitten)")
    if apply:
        f.write_bytes(shapely.to_wkb(new))


def ext_config():
    return """
[LIGHT_SERIES_...]
ACTIVE = 1
DESCRIPTION = Tiefgarage Bismarckgarten (parkhaus.py), immer an
MATERIALS = ph_light
OFFSET = 0, -0.1, 0
DIRECTION = 0, -1, 0
SPOT = 170
SPOT_SHARPNESS = 0.15
RANGE = 11
RANGE_GRADIENT_OFFSET = 0.2
CLUSTER_THRESHOLD = 2
FADE_AT = 120
FADE_SMOOTH = 20
COLOR = 1, 0.96, 0.88, 5

[MATERIAL_ADJUSTMENT_...]
ACTIVE = 1
DESCRIPTION = Leuchten der Tiefgarage leuchten immer
MATERIALS = ph_light
KEY_0 = ksEmissive
VALUE_0 = 255, 245, 225, 0.08
"""


if __name__ == "__main__":
    import shapely.ops  # noqa: F401
    import parkhaus as P                 # dieselbe Modulinstanz, die roads/tunnels einbinden (Achsensystem _F)
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    {"pruefen": P.check, "paved": P.paved_fix}.get(arg, P.build)()
