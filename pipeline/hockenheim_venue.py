"""Hockenheimring: Rennasphalt, Gummispur, Tribünen, Dächer, Fangzäune.

Ergänzt `hockenheim_gp.py` (Kurs, Boxengasse, Logik), ohne dessen Geometrie zu ändern:

- race_surface(k, gp): GP-Fahrbahn `1ROAD_hhr` mit 7 Querpunkten und Streifen-UV (quer 0..1, längs 16 m) auf eigenem
  dunklem Rennasphalt mit Normal-Map (`hhr_race`), dazu transparente Gummispur `hhr_groove` auf einer angenäherten
  Ideallinie (Krümmungs-Differenzfilter: außen anbremsen, innen am Scheitel). Aufruf aus hockenheim_gp.build.
- build(): `build/hockenheim_venue.kn5` – die sieben OSM-Tribünen (building=grandstand / leisure=bleachers,
  `build/hockenheim/osm_venue.json`) als gestufte Ränge mit Sitzreihen-Textur, Rück-/Seitenwänden, Dächern
  (Süd-, Haupt-, Nordtribüne) und Fangzäunen auf den kartierten Streckenmauern vor den Tribünen.
  Die LoD2-Kästen derselben Grundrisse werden über data/landmarks/hockenheim_ids.json ausgeblendet (Kollision bleibt).

python hockenheim_venue.py          -> hockenheim_venue.kn5
python hockenheim_venue.py ids      -> data/landmarks/hockenheim_ids.json (danach die vier Ring-Blöcke neu bauen)
"""
import json
import sys

import numpy as np
import shapely
from PIL import Image
from scipy import ndimage
from scipy.ndimage import gaussian_filter1d
from shapely.geometry import LineString, Point
from shapely.ops import substring

from config import BUILD, DATA, ORIGIN_E, ORIGIN_N

OUT = BUILD / "hockenheim"
ROW = 1.7             # Stufentiefe (zwei Sitzreihen)
FRONT_H = 2.2         # Höhe der ersten Reihe über Gelände
SLOPE = 0.5           # Steigung der Ränge
TILE_U = 12.0         # m je Sitzblock inkl. Aufgang
# Name-Teil -> (Dach, Sitzfarben A/B)
# Sitzfarben nach den Fotos: cremeweiße Schalen, Betonstufen
CREAM, CREAM2 = (232, 226, 200), (216, 210, 186)
STYLE = {
    "Südtribüne": (False, CREAM, CREAM2),
    "Südtribüne C+D": (True, CREAM, CREAM2),                       # überdachter Oberrang
    "LBBW-Haupttribüne": (True, CREAM, CREAM2),
    "Nordtribüne": (True, CREAM2, CREAM),
    "Innentribüne": (False, CREAM, CREAM2),
    "Osttribüne": (False, CREAM2, CREAM),
}
DEFAULT_STYLE = (False, CREAM, CREAM2)


def ac(xy, z):
    xy = np.asarray(xy, float)
    return np.column_stack((xy[:, 0] - ORIGIN_E, np.asarray(z, float) - 100, ORIGIN_N - xy[:, 1])).astype(np.float32)


# ------------------------------------------------------------------ Texturen
def _noise(shape, scales, seed):
    rng = np.random.default_rng(seed)
    out = np.zeros(shape, np.float32)
    for sigma, amp in scales:
        n = ndimage.gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma, mode="wrap")
        out += amp * n / (n.std() + 1e-9)
    return out


def race_asphalt_textures():
    """(Diffus-DDS, Normal-DDS, Diffus-DDS Randbelag): Streifen quer 0..1 über die Fahrbahn (~14 m), längs 16 m, in v nahtlos.
    Der Randbelag hat dasselbe Korn (gleiche Normal-Map), aber keine Fugen, Schlieren und Bremsspuren; 16-m-Kachel."""
    from dds import dds_bc1
    S = 1024
    fine = _noise((S, S), [(0.6, 7.0), (1.6, 3.5)], 11)
    broad = _noise((S, S), [(18, 3.0), (60, 3.5)], 12)
    streak = _noise((S, S), [((70, 1.6), 3.2)], 13)                  # Längsschlieren (Zeilen = längs)
    rng = np.random.default_rng(14)
    stones = ndimage.gaussian_filter(((rng.random((S, S)) > 0.988) * rng.uniform(18, 40, (S, S))).astype(np.float32), 0.6)
    rand = fine + broad + stones * 2.5
    u = np.linspace(0, 1, S)[None, :]
    edge = 9.0 * (np.abs(u - 0.5) * 2) ** 3                           # Ränder staubiger/heller
    v = 60.0 + fine + broad + streak + stones * 2.5 + edge
    for joint, wob in ((0.335, 15), (0.665, 16)):                     # zwei Längsfugen der Einbaubahnen
        w = _noise((S, 1), [(40, 2.5)], wob)[:, 0]
        cols = np.clip((joint * S + w).astype(int), 2, S - 3)
        for dc, a in ((-1, 4), (0, 9), (1, 4)):
            v[np.arange(S), cols + dc] -= a
    # Reifenspuren (Fotos: viele schwarze Bremsstriche): Paare dünner dunkler Längsstreifen, in v nahtlos
    rs = np.random.default_rng(15)
    rows = np.arange(S)
    for _ in range(14):
        c0 = rs.uniform(0.12, 0.88) * S
        drift = rs.uniform(-0.05, 0.05) * S
        start, length = rs.integers(0, S), int(rs.uniform(0.25, 0.8) * S)
        t = ((rows - start) % S) / max(length, 1)
        on = t < 1.0
        fade = np.where(on, np.sin(np.clip(t, 0, 1) * np.pi) ** 0.6, 0.0) * rs.uniform(7, 16)
        for side in (-0.75, 0.75):                                   # zwei Räder, ~1,6 m Spur
            cx = c0 + drift * t + side * (S / 14.0) * 0.8
            for w, a in ((-2, 0.35), (-1, 0.8), (0, 1.0), (1, 0.8), (2, 0.35)):
                cols = np.clip((cx + w).astype(int), 0, S - 1)
                v[rows, cols] -= fade * a
    v = np.clip(v, 22, 150)
    rand = np.clip(rand + v.mean() + 2.0 - rand.mean(), 22, 150)      # so hell wie die Fahrbahn, minimal staubiger
    rgb, rgb_rand = (np.stack([x * 0.985, x, x * 1.04], -1).clip(0, 255).astype(np.uint8) for x in (v, rand))
    h = fine * 0.9 + stones * 0.6
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.055
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.055
    n = np.stack([-gx, -gy, np.ones_like(gx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    nm = ((n * 0.5 + 0.5) * 255).astype(np.uint8)
    return dds_bc1(Image.fromarray(rgb)), dds_bc1(Image.fromarray(nm)), dds_bc1(Image.fromarray(rgb_rand))


def groove_texture():
    """Gummiabrieb: u quer zur Spur (weiche Ränder), v längs (Schlieren); RGBA."""
    import textures
    W, H = 64, 256
    u = np.linspace(-1, 1, W)[None, :]
    bell = np.clip(1 - u ** 2, 0, 1) ** 1.5
    st = _noise((H, W), [((30, 1.2), 1.0)], 21)
    a = np.clip(bell * (0.42 + 0.10 * st), 0, 0.6)
    rgba = np.zeros((H, W, 4), np.uint8)
    rgba[..., :3] = (22, 22, 24)
    rgba[..., 3] = (a * 255).astype(np.uint8)
    return textures.dds_rgba(rgba)


def seat_textures(col_a, col_b):
    """(Sitzfläche von oben, Stufe von vorn): 48 m breit (vier 12-m-Blöcke A A B B), je Block ein Aufgang."""
    from dds import dds_bc1
    W, H = 1024, 64
    px = W / 48.0
    top = np.zeros((H, W, 3), np.float32)
    front = np.zeros((H, W, 3), np.float32)
    conc = np.array([150, 148, 142], np.float32)
    top[:] = conc * 0.92
    front[:] = conc * 0.80
    rng = np.random.default_rng(5)
    for blk in range(4):
        col = np.array(col_a if blk < 2 else col_b, np.float32)
        x0 = blk * 12.0
        for s in range(21):
            a = int((x0 + 1.3 + s * 0.5 + 0.04) * px)
            b = int((x0 + 1.3 + s * 0.5 + 0.46) * px)
            shade = 1.0 + rng.uniform(-0.06, 0.06)
            for r0, r1 in ((4, 26), (36, 58)):                         # zwei Sitzreihen je Stufe
                top[r0:r1, a:b] = col * shade
                top[r0:r0 + 5, a:b] = col * shade * 0.72               # Lehne von oben
            front[6:40, a:b] = col * shade * 0.9                       # Lehnen-Rückseite der unteren Reihe
        a, b = int(x0 * px), int((x0 + 1.2) * px)                      # Aufgang
        top[:, a:b] = conc
        front[:, a:b] = conc * 0.88
        front[::8, a:b] = conc * 0.6
    n = _noise((H, W), [(1.0, 4.0)], 6)[..., None]
    f = lambda im: dds_bc1(Image.fromarray(np.clip(im + n, 0, 255).astype(np.uint8)))
    return f(top), f(front)


def panel_texture():
    """Tribünen-Rückwand: Betonfertigteile mit Fugen und dunklem Sockel."""
    from dds import dds_bc1
    S = 256
    v = 158 + _noise((S, S), [(1.2, 4), (20, 5)], 31)
    v[:, ::64] -= 28
    v[::64, :] -= 22
    v[int(S * 0.86):, :] -= 40
    return dds_bc1(Image.fromarray(np.clip(np.stack([v, v * 0.985, v * 0.96], -1), 0, 255).astype(np.uint8)))


def fence_texture():
    import textures
    S = 128
    rgba = np.zeros((S, S, 4), np.uint8)
    rgba[..., :3] = (120, 126, 130)
    m = np.zeros((S, S), bool)
    for o in range(0, S, 8):
        m[o:o + 1, :] = True
        m[:, o:o + 1] = True
    m[:3, :] = True                       # Spanndraht oben
    m[:, :3] = True                       # Pfosten je Kachel
    rgba[..., 3] = np.where(m, 255, 0)
    return textures.dds_rgba(rgba)


# ------------------------------------------------------------------ Asphalt + Gummispur (Kurs-KN5)
def race_surface(k, gp):
    """GP-Fahrbahn 1ROAD_hhr + Gummispur. gp: hockenheim_gp.Lane (geschlossen)."""
    dif, nm, rand = race_asphalt_textures()
    k.add_texture("hhr_race.dds", dif)
    k.add_texture("hhr_race_nm.dds", nm)
    # Rand, Boxengasse und Auslauf wie die Fahrbahn
    k.add_texture("hhr_asphalt.dds", rand)
    for name, tex in (("hhr_race", "hhr_race.dds"), ("hhr_asphalt", "hhr_asphalt.dds")):
        k.add_material(name, "ksPerPixelNM",
                       {"ksAmbient": 0.44, "ksDiffuse": 0.46, "ksSpecular": 0.14, "ksSpecularEXP": 34.0,
                        "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                       {"txDiffuse": tex, "txNormal": "hhr_race_nm.dds"})
    n = len(gp.xy)
    cross = np.linspace(-1, 1, 7)
    st = np.arange(n + 1) * gp.step
    V, UV = [], []
    for c in cross:
        p = gp.xy + gp.r * (gp.half * c)[:, None]
        p = np.vstack([p, p[:1]])
        z = np.r_[gp.z, gp.z[:1]]
        V.append(ac(p, z))
        UV.append(np.column_stack([np.full(n + 1, (c + 1) / 2), st / 16.0]))
    m = n + 1
    P = np.vstack(V)
    uv = np.vstack(UV).astype(np.float32)
    T = []
    i = np.arange(n)
    for c in range(len(cross) - 1):
        a, b = c * m + i, (c + 1) * m + i
        T += [np.column_stack([a, b, a + 1]), np.column_stack([b, b + 1, a + 1])]
    T = np.vstack(T)
    tri = P[T]
    bad = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 1] < 0
    T[bad] = T[bad][:, ::-1]
    k.add_mesh("1ROAD_hhr", P, T, "hhr_race", uv=uv, normals=np.tile(np.float32([0, 1, 0]), (len(P), 1)),
               group="1ROAD_hhr", lod_out=4500, cast_shadows=False)
    # Gummispur
    k.add_texture("hhr_groove.dds", groove_texture())
    k.add_material("hhr_groove", "ksPerPixel",
                   {"ksAmbient": 0.4, "ksDiffuse": 0.4, "ksSpecular": 0.0, "ksSpecularEXP": 1.0,
                    "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": "hhr_groove.dds"}, blend=1, depth=1)
    off = racing_offset(gp)
    hw = 2.4
    L = np.vstack([gp.xy + gp.r * (off - hw)[:, None]] * 1)
    Rr = gp.xy + gp.r * (off + hw)[:, None]
    L, Rr = np.vstack([L, L[:1]]), np.vstack([Rr, Rr[:1]])
    z = np.r_[gp.z, gp.z[:1]] + 0.007
    P = np.vstack([ac(L, z), ac(Rr, z)])
    uv = np.vstack([np.column_stack([np.zeros(m), st / 12.0]), np.column_stack([np.ones(m), st / 12.0])]).astype(np.float32)
    T = np.vstack([np.column_stack([i, m + i, i + 1]), np.column_stack([m + i, m + i + 1, i + 1])])
    tri = P[T]
    bad = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 1] < 0
    T[bad] = T[bad][:, ::-1]
    k.add_mesh("hhr_groove", P, T, "hhr_groove", uv=uv, normals=np.tile(np.float32([0, 1, 0]), (len(P), 1)),
               group="hhr_groove", lod_out=900, cast_shadows=False, transparent=True)
    patches(k, gp)                                # Flickstellen + gelbe Startplatzmarken (Fotos)
    grid_yellow(k, gp)


def racing_offset(gp):
    """Seitlicher Versatz der Gummispur (+ = rechts): innen am Scheitel, außen davor/danach."""
    k1 = gaussian_filter1d(gp.k, 20.0 / gp.step, mode="wrap")
    k2 = gaussian_filter1d(gp.k, 85.0 / gp.step, mode="wrap")
    d = k1 - k2
    lim = gp.half - 2.9
    o = d / max(np.percentile(np.abs(d), 96), 1e-9) * lim
    return gaussian_filter1d(np.clip(o, -lim, lim), 6.0 / gp.step, mode="wrap")


# ------------------------------------------------------------------ Tribünen
def _gp_line():
    w = json.loads((OUT / "ways.json").read_text(encoding="utf-8"))
    from hockenheim_gp import GP
    ways = [w[str(i)] for i in GP]
    coords = sum([v["xy"][:-1] for v in ways], []) + ways[-1]["xy"][-1:]
    return LineString(coords), w


def _tris(geom):
    """Dreiecke (n,3,2) eines (Multi)Polygons."""
    out = []
    for g in shapely.get_parts(geom):
        if g.geom_type != "Polygon" or g.area < 0.05:
            continue
        for t in shapely.get_parts(shapely.constrained_delaunay_triangles(g)):
            if t.area > 0.01:
                out.append(np.asarray(t.exterior.coords)[:3])
    return np.array(out).reshape(-1, 3, 2)


def _lines(geom):
    return [np.asarray(g.coords) for g in shapely.get_parts(geom) if g.geom_type == "LineString" and g.length > 0.3]


class Mesh:
    def __init__(self):
        self.P, self.UV, self.T = [], [], []

    def tris(self, xy, z, uv):
        """xy (n,3,2), z (n,3) oder Skalar, uv (n,3,2); nach oben orientiert."""
        if not len(xy):
            return
        a, b = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
        rev = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] < 0
        xy, uv = xy.copy(), uv.copy()
        z = np.broadcast_to(np.asarray(z, float).reshape(-1, 1) if np.ndim(z) < 2 else z, xy.shape[:2]).copy()
        xy[rev], uv[rev], z[rev] = xy[rev][:, ::-1], uv[rev][:, ::-1], z[rev][:, ::-1]
        o = sum(len(p) for p in self.P)
        self.P.append(ac(xy.reshape(-1, 2), z.reshape(-1)))
        self.UV.append(uv.reshape(-1, 2))
        self.T.append(np.arange(len(xy) * 3).reshape(-1, 3) + o)

    def wall(self, line, z_lo, z_hi, u, vscale=None, both=True):
        """Senkrechte Fläche entlang line (m,2); z_lo/z_hi Skalar oder (m,); u (m,) in Kacheln."""
        m = len(line)
        if m < 2:
            return
        z_lo = np.broadcast_to(np.asarray(z_lo, float), (m,))
        z_hi = np.broadcast_to(np.asarray(z_hi, float), (m,))
        o = sum(len(p) for p in self.P)
        self.P.append(np.vstack([ac(line, z_lo), ac(line, z_hi)]))
        vt = np.ones(m) if vscale is None else (z_hi - z_lo) / vscale
        self.UV.append(np.vstack([np.column_stack([u, vt]), np.column_stack([u, np.zeros(m)])]))
        i = np.arange(m - 1) + o
        T = np.vstack([np.column_stack([i, i + 1, i + m + 1]), np.column_stack([i, i + m + 1, i + m])])
        self.T.append(np.vstack([T, T[:, ::-1]]) if both else T)

    def add(self, k, name, mat, lod_out=2500, **kw):
        if not self.P:
            return 0
        P, UV, T = np.vstack(self.P), np.vstack(self.UV).astype(np.float32), np.vstack(self.T)
        k.add_mesh(name, P, T, mat, uv=UV, lod_out=lod_out, group=name, **kw)
        return len(T)


def stands():
    """-> Liste dict(name, poly, ref (Bezugslinie der Strecke), d0, d1, z0, H, roof, cols)"""
    import geo
    track, _ = _gp_line()
    ring = LineString(list(track.coords) + [track.coords[0]])
    out = []
    raw = []
    for o in json.loads((OUT / "osm_venue.json").read_text(encoding="utf-8")):
        t = o["tags"]
        if not (t.get("building") == "grandstand" or t.get("leisure") == "bleachers") or len(o["xy"]) < 4:
            continue
        g = shapely.Polygon(o["xy"]).buffer(0)
        if g.distance(ring) > 150:                           # Sportplatz-Tribünen abseits der Strecke
            continue
        raw.append([o, g])
    raw.sort(key=lambda x: -x[1].area)
    merged = []
    for o, g in raw:                                         # Oberrang (z. B. Südtribüne C+D) mit dem Hauptrang vereinen
        rf = [g] if STYLE.get(o["tags"].get("name"), DEFAULT_STYLE)[0] else []
        for m in merged:
            if m[1].distance(g) < 4.0:
                m[1] = shapely.unary_union([m[1].buffer(2.1), g.buffer(2.1)]).buffer(-2.1)
                m[2] += rf
                break
        else:
            merged.append([o, g, rf])
    for o, poly, roofs in merged:
        t = o["tags"]
        if poly.geom_type != "Polygon":
            poly = max(poly.geoms, key=lambda q: q.area)
        poly = shapely.segmentize(poly, 3.0)
        s = ring.project(poly.centroid)
        L = ring.length
        mnx, mny, mxx, mxy = poly.bounds
        half = 200.0 + 0.6 * max(mxx - mnx, mxy - mny)          # Bezugsstück deckt auch lange Tribünenbögen
        a, b = s - half, s + half
        if a < 0 or b > L:                                   # Bezugsstück über die Nahtstelle hinweg
            c = list(ring.coords)
            dbl = LineString(c + c[1:])
            a, b = (a + L, b + L) if a < 0 else (a, b)
            ref = substring(dbl, a, b)
        else:
            ref = substring(ring, a, b)
        # Vorderkante = Außenkanten, deren Normale zur Strecke zeigt; die Ränge laufen parallel dazu
        from shapely.geometry.polygon import orient
        ex = np.asarray(orient(poly, 1.0).exterior.coords)
        mid = (ex[:-1] + ex[1:]) / 2
        seg = ex[1:] - ex[:-1]
        nrm = np.column_stack([seg[:, 1], -seg[:, 0]]) / np.maximum(np.linalg.norm(seg, axis=1, keepdims=True), 1e-9)
        near = np.array([ref.interpolate(ref.project(Point(*m))).coords[0] for m in mid])
        to = near - mid
        to /= np.maximum(np.linalg.norm(to, axis=1, keepdims=True), 1e-9)
        isf = (nrm * to).sum(1) > 0.45
        if isf.sum() < 2:
            continue
        fr = shapely.line_merge(shapely.MultiLineString([[ex[i], ex[i + 1]] for i in np.where(isf)[0]]))
        parts = [g for g in shapely.get_parts(fr) if g.length > 6.0]
        if not parts:
            continue
        fr = shapely.MultiLineString(parts) if len(parts) > 1 else parts[0]
        d = shapely.distance(fr, shapely.points(ex))
        d0, d1 = 0.0, float(d.max())
        depth = d1 - d0
        if depth < 4:
            continue
        H = float(np.clip(FRONT_H + SLOPE * depth, 5.0, 26.0))
        front = np.vstack([np.asarray(g.coords) for g in shapely.get_parts(fr)])
        z0 = float(np.median(geo.sample(front[:, 0], front[:, 1])))
        name = t.get("name") or f"Tribüne {o['id']}"
        _, ca, cb = STYLE.get(name, DEFAULT_STYLE)
        roof = shapely.unary_union([r.buffer(1.5) for r in roofs]) if roofs else None
        out.append(dict(name=name, id=o["id"], poly=poly, ref=ref, front=fr, d0=d0, d1=d1, z0=z0, H=H, roof=roof, cols=(ca, cb)))
    return out


def build_stand(k, st, idx):
    import geo
    poly, ref, d0, d1, z0, H = st["poly"], st["ref"], st["d0"], st["d1"], st["z0"], st["H"]
    fr = st["front"]
    depth = d1 - d0
    nrow = max(3, int(round(depth / ROW)))
    row = depth / nrow
    rise = (H - FRONT_H) / nrow
    top_t, front_t = seat_textures(*st["cols"])
    mt, mf = f"hhr_seat_top_{idx}", f"hhr_seat_front_{idx}"
    for m, tex in ((mt, top_t), (mf, front_t)):
        k.add_texture(m + ".dds", tex)
        k.add_material(m, "ksPerPixel", {"ksAmbient": 0.5, "ksDiffuse": 0.5, "ksSpecular": 0.04, "ksSpecularEXP": 12.0,
                                         "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": m + ".dds"})
    station = lambda xy: shapely.line_locate_point(ref, shapely.points(np.asarray(xy).reshape(-1, 2))).reshape(np.asarray(xy).shape[:-1])
    dist = lambda xy: shapely.distance(fr, shapely.points(np.asarray(xy).reshape(-1, 2))).reshape(np.asarray(xy).shape[:-1])
    treads, risers, walls = Mesh(), Mesh(), Mesh()
    prev = None
    for kk in range(nrow):
        da, db = d0 + kk * row, d0 + (kk + 1) * row + (0.5 if kk == nrow - 1 else 0.0)
        inner = fr.buffer(da, quad_segs=6) if da > 0.05 else shapely.Polygon()
        outer = fr.buffer(db, quad_segs=6)
        band = poly.intersection(outer).difference(inner)
        zt = z0 + FRONT_H + kk * rise
        t = _tris(band)
        if len(t):
            uv = np.stack([station(t) / 48.0, (dist(t) - da) / row], -1)
            treads.tris(t, zt, uv)
        # Stufe (Vorderkante dieses Bands)
        edge = poly.intersection(inner.boundary) if da > 0.05 else shapely.LineString()
        if kk == 0:
            edge = fr
        for ln in _lines(edge):
            ln = np.asarray(shapely.segmentize(LineString(ln), 2.0).coords)
            if kk == 0:
                walls.wall(ln, z0 - 0.4, zt, station(ln) / 4.0, vscale=4.0)          # Frontmauer
            else:
                risers.wall(ln, zt - rise, zt, station(ln) / 48.0)
    # Rück- und Seitenwände (Höhe folgt der Rangneigung)
    ex = np.asarray(shapely.segmentize(poly.exterior, 2.0).coords)
    dd = dist(ex)
    hh = z0 + FRONT_H + np.clip(np.floor((dd - d0) / row), 0, nrow - 1) * rise
    zg = np.minimum(geo.sample(ex[:, 0], ex[:, 1]), z0) - 0.4
    keep = dd > d0 + 0.6
    run = []
    for i in range(len(ex)):
        if keep[i]:
            run.append(i)
        if (not keep[i] or i == len(ex) - 1) and len(run) >= 2:
            j = np.array(run)
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ex[j], axis=0), axis=1))]
            walls.wall(ex[j], zg[j], hh[j] + 1.0, s / 4.0, vscale=4.0)                # 1 m Brüstung über dem Rang
            run = []
        elif not keep[i]:
            run = []
    n = treads.add(k, f"hhr_stand_seats_{idx}", mt) + risers.add(k, f"hhr_stand_steps_{idx}", mf) \
        + walls.add(k, f"hhr_stand_walls_{idx}", "hhr_stand_panel")
    # Dach
    if st["roof"] is not None:
        da = d0 + 0.45 * depth
        region = shapely.segmentize(poly.intersection(st["roof"]).difference(fr.buffer(da, quad_segs=6)).buffer(1.2), 5.0)
        region = region.difference(fr.buffer(max(da - 2.5, 0.1), quad_segs=6))       # vorn 2,5 m Überstand
        t = _tris(region)
        if len(t):
            zr = lambda xy: z0 + H + 4.2 + 0.11 * (d1 - dist(xy))
            top, und = Mesh(), Mesh()
            uv = np.stack([station(t) / 6.0, dist(t) / 6.0], -1)
            top.tris(t, zr(t), uv)
            und.tris(t[:, ::-1], zr(t[:, ::-1]) - 0.45, uv[:, ::-1])
            und.T = [x[:, ::-1] for x in und.T]                                     # Unterseite nach unten
            for g in shapely.get_parts(region):
                if g.geom_type != "Polygon":
                    continue
                b = np.asarray(shapely.segmentize(g.exterior, 3.0).coords)
                top.wall(b, zr(b) - 0.45, zr(b), np.arange(len(b)) / 4.0)
            n += top.add(k, f"hhr_roof_{idx}", "hhr_roof") + und.add(k, f"hhr_roof_under_{idx}", "hhr_steel")
            # Stützen an der Rückseite, Kragträger nach vorn
            back = np.asarray(shapely.segmentize(poly.exterior, 1.0).coords)
            back = back[(dist(back) > d1 - 1.5) & shapely.contains_xy(st["roof"].buffer(2), back[:, 0], back[:, 1])]
            if len(back) >= 2:
                sb = station(back)
                order = np.argsort(sb)
                back, sb = back[order], sb[order]
                cols = Mesh()
                for s in np.arange(sb[0] + 2, sb[-1] - 1, 11.0):
                    p = back[np.argmin(np.abs(sb - s))]
                    q = np.array(shapely.ops.nearest_points(fr, Point(*p))[0].coords[0])
                    v = (q - p) / max(np.linalg.norm(q - p), 1e-9)                   # zur Strecke
                    w = np.array([-v[1], v[0]])
                    c = p + v * 0.8
                    sq = np.array([c + w * 0.35 - v * 0.35, c + w * 0.35 + v * 0.35, c - w * 0.35 + v * 0.35,
                                   c - w * 0.35 - v * 0.35, c + w * 0.35 - v * 0.35])
                    cols.wall(sq, z0 - 0.4, float(zr(c[None])[0]) - 0.45, np.arange(5) / 2.0, both=False)
                    e = c + v * (d1 - da + 1.5)                                       # Kragträger unter dem Dach
                    for sgn in (-1, 1):
                        ln = np.array([c + w * 0.2 * sgn, e + w * 0.2 * sgn])
                        cols.wall(ln, zr(ln) - 1.25, zr(ln) - 0.45, np.array([0, 3.0]))
                n += cols.add(k, f"hhr_roof_cols_{idx}", "hhr_steel")
    return n


def fences(k, st_list, track, ways):
    """Fangzaun 2,8 m auf kartierten Streckenmauern/Leitplanken im Bereich der Tribünen."""
    import geo
    near = shapely.union_all([s["poly"].buffer(70) for s in st_list])
    ring = LineString(list(track.coords) + [track.coords[0]])
    pit = LineString(ways["15446020"]["xy"]).buffer(6)
    m = Mesh()
    total = 0.0
    for rec in ways.values():
        if rec["tags"].get("barrier") not in ("wall", "guard_rail"):
            continue
        g = LineString(rec["xy"])
        if g.length < 6 or g.distance(ring) > 30 or g.distance(ring) < 5.5:
            continue
        for part in shapely.get_parts(g.intersection(near).difference(pit)):
            if part.geom_type != "LineString" or part.length < 8:
                continue
            xy = np.asarray(shapely.segmentize(part, 2.5).coords)
            z = geo.sample(xy[:, 0], xy[:, 1]) + 0.8
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
            m.wall(xy, z, z + 2.8, s / 2.5)
            total += part.length
    k.add_texture("hhr_fence.dds", fence_texture())
    k.add_material("hhr_fence", "ksPerPixelAT", {"ksAmbient": 0.5, "ksDiffuse": 0.45, "ksSpecular": 0.1, "ksSpecularEXP": 20.0,
                                                 "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.5},
                   {"txDiffuse": "hhr_fence.dds"}, alpha_tested=True)
    m.add(k, "hhr_fence", "hhr_fence", lod_out=700, cast_shadows=False)
    return total


# ------------------------------------------------------------------ Boxengebäude + Werbebanden
BANNERS = [("HOCKENHEIMRING", (246, 246, 244), (30, 64, 150)), ("MOTODROM", (22, 150, 78), (255, 255, 255)),
           ("RHEIN-NECKAR", (246, 246, 244), (30, 64, 150)), ("HEIDELBERG", (22, 150, 78), (255, 255, 255)),
           ("BADEN-WÜRTTEMBERG", (246, 246, 244), (30, 64, 150)), ("KURPFALZ", (196, 30, 34), (255, 255, 255)),
           ("HOCKENHEIM", (22, 150, 78), (255, 255, 255)), ("GRAND PRIX", (20, 20, 22), (255, 210, 40))]
BOARD_L, BOARD_H = 7.2, 0.9


def banner_atlas():
    """8 Banden untereinander (je 512x64), frei gewählte Orts-/Streckennamen – keine echten Marken."""
    from dds import dds_bc1
    from PIL import ImageDraw, ImageFont
    img = Image.new("RGB", (512, 512))
    d = ImageDraw.Draw(img)
    for i, (text, bg, fg) in enumerate(BANNERS):
        y = i * 64
        d.rectangle((0, y, 511, y + 63), fill=bg)
        d.rectangle((0, y, 511, y + 3), fill=fg)
        d.rectangle((0, y + 60, 511, y + 63), fill=fg)
        size = 44
        while size > 16:
            font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", size)
            if d.textlength(text, font=font) < 470:
                break
            size -= 2
        d.text((256, y + 32), text, anchor="mm", font=font, fill=fg)
    return dds_bc1(img)


def pit_facade_texture():
    """Boxenfront: 4 Garagen (24 m) breit, 10,2 m hoch – Tore unten, Glasband mit Balkon darüber, Attika."""
    from dds import dds_bc1
    from PIL import ImageDraw
    W, H = 1024, 512
    px, py = W / 24.0, H / 10.2
    img = Image.new("RGB", (W, H), (214, 216, 218))
    d = ImageDraw.Draw(img)
    Y = lambda h: int(H - h * py)                                    # Höhe über Boden -> Zeile
    d.rectangle((0, Y(10.2), W, Y(7.9)), fill=(226, 228, 230))        # Attika
    d.rectangle((0, Y(8.05), W, Y(7.9)), fill=(28, 70, 150))          # blauer Streifen
    d.rectangle((0, Y(7.9), W, Y(4.6)), fill=(34, 46, 62))            # Glasband
    for x in np.arange(0, 24.01, 1.5):
        d.rectangle((int(x * px) - 2, Y(7.9), int(x * px) + 2, Y(4.6)), fill=(170, 176, 182))
    d.rectangle((0, Y(6.3), W, Y(6.2)), fill=(170, 176, 182))
    for x in np.arange(0.2, 24, 3.0):                                 # Spiegelungen im Glas
        d.polygon([(int(x * px), Y(7.8)), (int((x + 0.9) * px), Y(7.8)), (int((x + 0.3) * px), Y(4.7)),
                   (int((x - 0.6) * px), Y(4.7))], fill=(52, 70, 92))
    d.rectangle((0, Y(4.6), W, Y(4.0)), fill=(200, 202, 204))         # Balkonplatte / Sturz
    d.rectangle((0, Y(4.15), W, Y(4.0)), fill=(120, 124, 128))
    for b in range(4):
        x0 = b * 6.0
        a, c = int((x0 + 0.45) * px), int((x0 + 5.55) * px)
        d.rectangle((a, Y(3.9), c, Y(0)), fill=(26, 27, 30))          # offene Box
        d.rectangle((a, Y(3.9), c, Y(3.0)), fill=(150, 154, 158))     # hochgezogenes Rolltor
        for h in np.arange(3.05, 3.9, 0.12):
            d.line((a, Y(h), c, Y(h)), fill=(126, 130, 134))
        d.rectangle((a + 8, Y(1.0), c - 8, Y(0)), fill=(40, 42, 46))  # Werkbank-Schatten
        d.rectangle((int((x0 + 2.4) * px), Y(4.55), int((x0 + 3.6) * px), Y(4.2)), fill=(245, 245, 245))  # Nummernschild
    n = _noise((H, W), [(1.0, 3.0)], 41)[..., None]
    return dds_bc1(Image.fromarray(np.clip(np.asarray(img, np.float32) + n, 0, 255).astype(np.uint8)))


def pit_side_texture():
    from dds import dds_bc1
    from PIL import ImageDraw
    W, H = 512, 512
    img = Image.new("RGB", (W, H), (208, 210, 212))
    d = ImageDraw.Draw(img)
    py = H / 10.2
    Y = lambda h: int(H - h * py)
    d.rectangle((0, Y(8.05), W, Y(7.9)), fill=(28, 70, 150))
    for lo, hi in ((5.0, 7.2), (1.2, 3.2)):
        for x in range(0, W, 128):
            d.rectangle((x + 14, Y(hi), x + 114, Y(lo)), fill=(40, 52, 68))
            d.rectangle((x + 62, Y(hi), x + 66, Y(lo)), fill=(170, 176, 182))
    d.rectangle((0, Y(0.5), W, Y(0)), fill=(150, 152, 154))
    n = _noise((H, W), [(1.0, 3.0)], 42)[..., None]
    return dds_bc1(Image.fromarray(np.clip(np.asarray(img, np.float32) + n, 0, 255).astype(np.uint8)))


def pit_footprint():
    """-> ((Kachel-E, Kachel-N, Gebäude-Index, Grundriss, Bodenhöhe, Firsthöhe) oder None, Boxengassen-Linie)."""
    from collections import defaultdict
    w = json.loads((OUT / "ways.json").read_text(encoding="utf-8"))
    pit = LineString(w["15446020"]["xy"])
    best = None
    for ke in (468,):
        for kn in (5463, 5464):
            f = DATA / "lod2_npz" / f"{ke}_{kn}_v3.npz"
            if not f.exists():
                continue
            z = np.load(f, allow_pickle=True)
            per, top, bot = defaultdict(list), defaultdict(float), defaultdict(lambda: 1e9)
            for tri, b in zip(z["roofs"], z["roof_bid"]):
                q = shapely.Polygon(tri[:, :2])
                if q.area > 0.01:
                    per[int(b)].append(q.buffer(0.05))
                    top[int(b)] = max(top[int(b)], float(tri[:, 2].max()))
            for tri, b in zip(z["walls"], z["wall_bid"]):
                bot[int(b)] = min(bot[int(b)], float(tri[:, 2].min()))
            for b, ps in per.items():
                fp = shapely.union_all(ps)
                if fp.area > 2000 and fp.distance(pit) < 25 and (best is None or fp.area > best[3].area):
                    best = (ke, kn, b, fp, bot[b], top[b])
    return best, pit


def pit_building(k):
    found, pit = pit_footprint()
    if found is None:
        return 0
    ke, kn, b, fp, z0, z1 = found
    if fp.geom_type != "Polygon":
        fp = max(fp.geoms, key=lambda q: q.area)
    fp = shapely.simplify(fp.buffer(0.3).buffer(-0.3), 0.3)
    H = 10.2
    from shapely.geometry.polygon import orient
    ex = np.asarray(orient(fp, 1.0).exterior.coords)
    seg = ex[1:] - ex[:-1]
    ln = np.linalg.norm(seg, axis=1)
    mid = (ex[:-1] + ex[1:]) / 2
    nrm = np.column_stack([seg[:, 1], -seg[:, 0]]) / np.maximum(ln[:, None], 1e-9)
    near = np.array([pit.interpolate(pit.project(Point(*m))).coords[0] for m in mid])
    to = near - mid
    dist = np.linalg.norm(to, axis=1)
    to /= np.maximum(dist[:, None], 1e-9)
    front = ((nrm * to).sum(1) > 0.6) & (dist < 30) & (ln > 3)
    for name, tex in (("hhr_pit_front", pit_facade_texture()), ("hhr_pit_side", pit_side_texture())):
        k.add_texture(name + ".dds", tex)
        k.add_material(name, "ksPerPixel", {"ksAmbient": 0.46, "ksDiffuse": 0.5, "ksSpecular": 0.12, "ksSpecularEXP": 30.0,
                                            "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": name + ".dds"})
    fm, sm, slab = Mesh(), Mesh(), Mesh()
    u_s = 0.0
    for i in range(len(seg)):
        line = np.array([ex[i], ex[i + 1]])
        if front[i]:
            n = max(1, int(round(ln[i] / 6.0)))                        # ganze Boxen je Fassadenstück
            fm.wall(line, z0 - 0.2, z0 + H, np.array([0.0, n / 4.0]), both=True)
            for hh, depth, thick in ((4.3, 3.2, 0.3), (H - 0.15, 1.8, 0.3)):   # Balkon / Dachüberstand
                a, c = line, line + nrm[i] * depth
                t = np.array([[a[0], a[1], c[1]], [a[0], c[1], c[0]]])
                uv = np.zeros((2, 3, 2))
                slab.tris(t, z0 + hh, uv)
                slab.tris(t, z0 + hh - thick, uv)
                slab.T[-1] = slab.T[-1][:, ::-1]                       # Unterseite nach unten
                slab.wall(np.array([c[0], c[1]]), z0 + hh - thick, z0 + hh, np.array([0.0, 1.0]))
        else:
            sm.wall(line, z0 - 0.2, z0 + H, np.array([u_s, u_s + ln[i] / 12.0]), both=True)
            u_s += ln[i] / 12.0
    roof = _tris(fp)
    slab.tris(roof, z0 + H, np.zeros(roof.shape))
    n = fm.add(k, "hhr_pit_front", "hhr_pit_front") + sm.add(k, "hhr_pit_side", "hhr_pit_side") \
        + slab.add(k, "hhr_pit_slabs", "hhr_roof")
    print(f"  Boxengebäude: {fp.area:.0f} m², {ln[front].sum():.0f} m Boxenfront ({int(round(ln[front].sum() / 6))} Boxen), "
          f"Höhe {H} m (LoD2 {z1 - z0:.1f} m), {n} Dreiecke")
    return n


# ------------------------------------------------------------------ Details nach Fotos
def _flat_mat(k, name, col, spec=0.05):
    import textures
    if name in k._mat_index:
        return name
    k.add_texture(name + ".dds", textures.flat_dds(col))
    k.add_material(name, "ksPerPixel", {"ksAmbient": 0.46, "ksDiffuse": 0.5, "ksSpecular": spec, "ksSpecularEXP": 14.0,
                                        "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": name + ".dds"})
    return name


def _runs(mask):
    """zusammenhängende True-Läufe eines Ringmaskenfelds -> Liste Index-Arrays (über die Nahtstelle hinweg)."""
    n = len(mask)
    if mask.all():
        return [np.arange(n)]
    start = int(np.argmin(mask))                 # an einer False-Stelle beginnen
    out, cur = [], []
    for q in range(n):
        i = (start + q) % n
        if mask[i]:
            cur.append(i)
        elif cur:
            out.append(np.array(cur))
            cur = []
    if cur:
        out.append(np.array(cur))
    return out


def painted_runoff(k, gp, terrain_heights):
    """Lackierte Fläche hinter den blau-weißen Curbs: grün, in der Mitte längerer Kurven ein schwarz-rot-goldenes Feld
    (drei Längsstreifen, Gold an der Strecke) – wie auf den Fotos. Folgt der Schulter zum Gelände."""
    green = _flat_mat(k, "hhr_green", (30, 132, 70))
    flag = [_flat_mat(k, "hhr_gold", (236, 186, 32)), _flat_mat(k, "hhr_red", (196, 30, 34)), _flat_mat(k, "hhr_black", (24, 24, 26))]
    n = len(gp.xy)
    offs = np.array([1.1, 1.9, 2.7, 3.5])
    for sign in (-1, 1):
        turn = gaussian_filter1d(gp.k, 4, mode="wrap") * sign > 0.006          # gleiche Maske wie die Curbs
        if not turn.any():
            continue
        outer = gp.pos(sign * (gp.half + 3.8))
        zo = terrain_heights(outer) + 0.012
        z_in = gp.z - 0.012
        rows = []
        for o in offs:
            f = o / 3.8
            rows.append(ac(gp.pos(sign * (gp.half + o)), z_in + (zo - z_in) * f + (0.062 if o == offs[0] else 0.03)))
        is_flag = np.zeros(n, bool)
        for run in _runs(turn):
            if len(run) * gp.step > 45:
                a, b = int(len(run) * 0.32), int(len(run) * 0.68)
                is_flag[run[a:b]] = True
        P = np.vstack(rows)

        def band(c0, c1, mask, mat, name):
            i = np.where(mask & np.roll(turn, -1))[0]
            if not len(i):
                return
            j = (i + 1) % n
            a, b = c0 * n, c1 * n
            T = np.vstack([np.column_stack([a + i, b + i, a + j]), np.column_stack([b + i, b + j, a + j])])
            tri = P[T]
            bad = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 1] < 0
            T[bad] = T[bad][:, ::-1]
            k.add_mesh(name, P, T, mat, uv=np.zeros((len(P), 2), np.float32), group=name, lod_out=1500, cast_shadows=False)
        side = "l" if sign < 0 else "r"
        band(0, 3, turn & ~is_flag, green, "hhr_green_" + side)
        for c, mat in enumerate(flag):
            band(c, c + 1, turn & is_flag, mat, f"hhr_flag{c}_{side}")


def patches(k, gp, count=26, seed=7):
    """Dunklere Flickstellen im Belag (einmalige, nicht gekachelte Rechtecke entlang der Strecke)."""
    import textures
    S = 32
    a = np.ones((S, S), np.float32)
    ramp = np.clip(np.minimum(np.arange(S), np.arange(S)[::-1]) / 3.0, 0, 1)
    a *= ramp[None, :] * ramp[:, None]
    rgba = np.zeros((S, S, 4), np.uint8)
    rgba[..., :3] = (30, 31, 35)
    rgba[..., 3] = (a * 105).astype(np.uint8)
    k.add_texture("hhr_patch.dds", textures.dds_rgba(rgba))
    k.add_material("hhr_patch", "ksPerPixel", {"ksAmbient": 0.4, "ksDiffuse": 0.4, "ksSpecular": 0.0, "ksSpecularEXP": 1.0,
                                               "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": "hhr_patch.dds"},
                   blend=1, depth=1)
    rng = np.random.default_rng(seed)
    n = len(gp.xy)
    P, UV, T = [], [], []
    for _ in range(count):
        i0 = int(rng.integers(0, n))
        m = int(rng.uniform(8, 36) / gp.step)
        idx = (i0 + np.arange(m + 1)) % n
        w = rng.uniform(3.0, 5.5)
        lim = gp.half[idx].min() - w / 2 - 0.4
        c = rng.uniform(-lim, lim)
        L = gp.xy[idx] + gp.r[idx] * (c - w / 2)
        R = gp.xy[idx] + gp.r[idx] * (c + w / 2)
        z = gp.z[idx] + 0.005
        o = len(P)
        P += list(ac(L, z)) + list(ac(R, z))
        v = np.linspace(0, 1, m + 1)
        UV += [(0.0, t) for t in v] + [(1.0, t) for t in v]
        q = np.arange(m)
        T += list(np.column_stack([o + q, o + m + 1 + q, o + q + 1])) + list(np.column_stack([o + m + 1 + q, o + m + 2 + q, o + q + 1]))
    P, T = np.array(P, np.float32), np.array(T)
    tri = P[T]
    bad = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 1] < 0
    T[bad] = T[bad][:, ::-1]
    k.add_mesh("hhr_patch", P, T, "hhr_patch", uv=np.array(UV, np.float32), normals=np.tile(np.float32([0, 1, 0]), (len(P), 1)),
               group="hhr_patch", lod_out=700, cast_shadows=False, transparent=True)


def grid_yellow(k, gp):
    """Gelbe Startplatz-Markierungen (T-Strich in der Platzmitte + zwei Eckmarken), wie auf den Fotos."""
    yel = _flat_mat(k, "hhr_yellow", (240, 200, 30))
    P, T = [], []

    def quad(center, f, r, width, depth, z):
        o = len(P)
        c = [center - r * width / 2 - f * depth / 2, center + r * width / 2 - f * depth / 2,
             center + r * width / 2 + f * depth / 2, center - r * width / 2 + f * depth / 2]
        P.extend(ac(np.array(c), np.full(4, z)))
        T.extend([(o, o + 2, o + 1), (o, o + 3, o + 2)])
    for i in range(20):
        s = -12 - i * 8
        off = (-1 if i % 2 else 1) * 3
        j = gp.index(s + 2.5)
        f, r, z = gp.f[j], gp.r[j], gp.z[j] + 0.016
        c = gp.xy[j] + r * off
        quad(c - f * 0.75, f, r, 0.14, 1.3, z)                       # Längsstrich hinter der Startlinie des Platzes
        for sd in (-1, 1):
            quad(c + r * sd * 1.05 - f * 0.25, f, r, 0.5, 0.14, z)    # Eckmarken
    P, T = np.array(P, np.float32), np.array(T)
    tri = P[T]
    bad = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 1] < 0
    T[bad] = T[bad][:, ::-1]
    k.add_mesh("hhr_grid_yellow", P, T, yel, uv=np.zeros((len(P), 2), np.float32), group="hhr_grid_yellow", lod_out=500,
               cast_shadows=False)


def _ring_curvature(ring, step=3.0):
    """(Stationen, Punkte, Tangenten, Krümmung links +) der Streckenmitte, über ~40 m als Maximum geglättet."""
    from scipy.ndimage import maximum_filter1d
    s = np.arange(0, ring.length, step)
    p = np.array([ring.interpolate(v).coords[0] for v in s])
    t = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    a, b = np.roll(t, 4, 0), np.roll(t, -4, 0)
    k = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / (8 * step)
    k = gaussian_filter1d(k, 3, mode="wrap")
    w = int(40 / step) | 1
    kmax = np.where(maximum_filter1d(k, w, mode="wrap") > -maximum_filter1d(-k, w, mode="wrap"),
                    maximum_filter1d(k, w, mode="wrap"), -maximum_filter1d(-k, w, mode="wrap"))
    return s, p, t, kmax


def tyre_texture():
    """Grün verkleideter Reifenstapel: Förderband-Grün mit Befestigungsbändern und Reifenwülsten."""
    from dds import dds_bc1
    W, H = 256, 64
    v = np.zeros((H, W, 3), np.float32)
    v[:] = (28, 138, 66)
    for x in range(0, W, 16):
        v[:, x:x + 1] *= 0.72
    for y in (12, 34, 56):
        v[y:y + 2, :] *= 0.8
    v += _noise((H, W), [(1.0, 5.0), (6.0, 6.0)], 51)[..., None]
    return dds_bc1(Image.fromarray(np.clip(v, 0, 255).astype(np.uint8)))


def pit_extras(k):
    """Weißes Zeltdach auf dem Boxengebäude + goldener Turm daneben (LoD2-Grundriss), nach den Fotos."""
    from collections import defaultdict
    found, pit = pit_footprint()
    n = 0
    if found is not None:
        ke, kn, b, fp, z0, z1 = found
        rect = np.asarray(fp.minimum_rotated_rectangle.exterior.coords)[:4]
        e01, e12 = np.linalg.norm(rect[1] - rect[0]), np.linalg.norm(rect[2] - rect[1])
        if e01 < e12:
            rect = np.roll(rect, -1, axis=0)                           # rect[0]->rect[1] = Längsseite
        u = (rect[1] - rect[0]) / np.linalg.norm(rect[1] - rect[0])
        v = (rect[3] - rect[0]) / np.linalg.norm(rect[3] - rect[0])
        Lg, Wd = np.linalg.norm(rect[1] - rect[0]), np.linalg.norm(rect[3] - rect[0])
        o = rect[0] + u * 6.0 + v * 2.0
        Lg, Wd = Lg - 12.0, Wd - 4.0
        zt, hr = z0 + 10.2, 3.4
        tent = _flat_mat(k, "hhr_tent", (244, 244, 240), 0.1)
        m = Mesh()
        segs = max(2, int(Lg // 12))                                    # leicht gewellter First wie Zeltbahnen
        for q in range(segs):
            a0, a1 = o + u * Lg * q / segs, o + u * Lg * (q + 1) / segs
            ridge0, ridge1 = a0 + v * Wd / 2, a1 + v * Wd / 2
            for far in (0.0, 1.0):
                e0, e1 = a0 + v * Wd * far, a1 + v * Wd * far
                t = np.array([[e0, e1, ridge1], [e0, ridge1, ridge0]])
                z = np.array([[zt + 0.25, zt + 0.25, zt + hr], [zt + 0.25, zt + hr, zt + hr]])
                m.tris(t, z, np.zeros((2, 3, 2)))
        for a in (o, o + u * Lg):                                       # Giebel
            base = np.array([a, a + v * Wd])
            o2 = sum(len(p) for p in m.P)
            m.P.append(np.vstack([ac(base, np.full(2, zt + 0.25)), ac((a + v * Wd / 2)[None], [zt + hr])]))
            m.UV.append(np.zeros((3, 2)))
            m.T.append(np.array([[o2, o2 + 1, o2 + 2], [o2 + 2, o2 + 1, o2]]))
        n += m.add(k, "hhr_pit_tent", tent)
    # goldener Turm: höchstes schlankes LoD2-Gebäude an der Boxengasse
    best = None
    for kn in (5463, 5464):
        f = DATA / "lod2_npz" / f"468_{kn}_v3.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        per, top, bot = defaultdict(list), defaultdict(float), defaultdict(lambda: 1e9)
        for tri, b in zip(z["roofs"], z["roof_bid"]):
            q = shapely.Polygon(tri[:, :2])
            if q.area > 0.01:
                per[int(b)].append(q.buffer(0.05))
                top[int(b)] = max(top[int(b)], float(tri[:, 2].max()))
        for tri, b in zip(z["walls"], z["wall_bid"]):
            bot[int(b)] = min(bot[int(b)], float(tri[:, 2].min()))
        for b, ps in per.items():
            fp = shapely.union_all(ps)
            h = top[b] - bot[b]
            if 150 < fp.area < 800 and h > 18 and fp.distance(pit) < 30 and (best is None or h > best[4]):
                best = (468, kn, b, fp, h, bot[b])
    if best is not None:
        _, kn, b, fp, h, zb = best
        if fp.geom_type != "Polygon":
            fp = max(fp.geoms, key=lambda q: q.area)
        fp = shapely.segmentize(shapely.simplify(fp.buffer(0.3).buffer(-0.3), 0.3), 2.0)
        from dds import dds_bc1
        S = 128
        g = np.zeros((S, S, 3), np.float32)
        g[:] = (198, 160, 66)
        g[::32, :] *= 0.78
        g[:, ::32] *= 0.85
        g += _noise((S, S), [(1.0, 5.0), (12, 8.0)], 61)[..., None]
        k.add_texture("hhr_gold_tower.dds", dds_bc1(Image.fromarray(np.clip(g, 0, 255).astype(np.uint8))))
        k.add_material("hhr_gold_tower", "ksPerPixel", {"ksAmbient": 0.42, "ksDiffuse": 0.5, "ksSpecular": 0.45, "ksSpecularEXP": 40.0,
                                                        "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": "hhr_gold_tower.dds"})
        # echte LoD2-Form (segelartiger Turm) statt Grundriss-Block: Wand- und Dachdreiecke des Gebäudes in Gold
        zz = np.load(DATA / "lod2_npz" / f"468_{kn}_v3.npz", allow_pickle=True)
        tri = np.vstack([zz["walls"][zz["wall_bid"] == b], zz["roofs"][zz["roof_bid"] == b]]).astype(float)
        P = ac(tri.reshape(-1, 3)[:, :2], tri.reshape(-1, 3)[:, 2])
        T = np.arange(len(P)).reshape(-1, 3)
        fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-9)
        uv = np.column_stack([(tri.reshape(-1, 3)[:, 0] + tri.reshape(-1, 3)[:, 1]) / 4.0, -tri.reshape(-1, 3)[:, 2] / 4.0])
        k.add_mesh("hhr_gold_tower", np.vstack([P, P]), np.vstack([T, T[:, ::-1] + len(P)]), "hhr_gold_tower",
                   normals=np.vstack([np.repeat(fn, 3, axis=0), -np.repeat(fn, 3, axis=0)]).astype(np.float32),
                   uv=np.vstack([uv, uv]).astype(np.float32), lod_out=2500, group="hhr_gold_tower")
        n += 2 * len(T)
        print(f"  Turm: {fp.area:.0f} m², {h:.1f} m hoch (LoD2 468_{kn} Geb. {b})")
        pit_extras.tower = [468, kn, b]
    return n


def boards(k, track, ways):
    """Werbebanden an kartierten Streckenmauern (auf der Streckenseite) und hinter Leitplanken (auf Pfosten);
    außen in Kurven (Radius < ~170 m) steht vor der Mauer ein grün verkleideter Reifenstapel, die Bande hängt davor."""
    import geo
    ring = LineString(list(track.coords) + [track.coords[0]])
    pit = LineString(ways["15446020"]["xy"]).buffer(7)
    cs, cp, ct, ck = _ring_curvature(ring)
    k.add_texture("hhr_banner.dds", banner_atlas())
    k.add_material("hhr_banner", "ksPerPixel", {"ksAmbient": 0.55, "ksDiffuse": 0.5, "ksSpecular": 0.05, "ksSpecularEXP": 10.0,
                                                "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": "hhr_banner.dds"})
    k.add_texture("hhr_tyres.dds", tyre_texture())
    k.add_material("hhr_tyres", "ksPerPixel", {"ksAmbient": 0.46, "ksDiffuse": 0.5, "ksSpecular": 0.04, "ksSpecularEXP": 10.0,
                                               "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": "hhr_tyres.dds"})
    P, UV, T = [], [], []
    PB, TB = [], []
    ty = Mesh()
    count, serial, tyres = 0, 0, 0
    tyre_runs = []
    for wid in sorted(ways, key=lambda q: int(q)):
        rec = ways[wid]
        kind = rec["tags"].get("barrier")
        if kind not in ("wall", "guard_rail"):
            continue
        g = LineString(rec["xy"])
        if g.length < 20:
            continue
        for part in shapely.get_parts(g.difference(pit)):
            if part.geom_type != "LineString" or part.length < 22:
                continue
            npan = int(part.length // BOARD_L)
            s0 = (part.length - npan * BOARD_L) / 2
            for j in range(npan):
                a = np.array(part.interpolate(s0 + j * BOARD_L).coords[0])
                b = np.array(part.interpolate(s0 + (j + 1) * BOARD_L - 0.15).coords[0])
                m = (a + b) / 2
                d = ring.distance(Point(*m))
                if d < 7.5 or d > 30:
                    continue
                sr = ring.project(Point(*m))
                q = np.array(ring.interpolate(sr).coords[0])
                v = (q - m) / max(np.linalg.norm(q - m), 1e-9)          # zur Strecke
                t = (b - a) / max(np.linalg.norm(b - a), 1e-9)
                if abs(float(v @ t)) > 0.5:                              # Mauer läuft auf die Strecke zu -> keine Bande
                    continue
                ci = int(np.argmin(np.abs(cs - sr)))
                left = float((m - q) @ np.array([-ct[ci][1], ct[ci][0]])) > 0      # Mauer links der Fahrtrichtung
                outside = abs(ck[ci]) > 1 / 170.0 and ((ck[ci] > 0) != left) and d > 9.0
                has_tyres = kind == "wall" and outside
                if has_tyres:                                            # Reifenstapel 0,2..1,1 m vor der Mauer, 1,0 m hoch
                    f0, f1 = a + v * 0.2, b + v * 0.2
                    g0, g1 = a + v * 1.1, b + v * 1.1
                    zz = float(np.mean(geo.sample(np.array([g0[0], g1[0]]), np.array([g0[1], g1[1]]))))
                    ty.wall(np.array([g0, g1]), zz - 0.05, zz + 1.0, np.array([0.0, 2.0]))
                    ty.wall(np.array([f0, g0]), zz - 0.05, zz + 1.0, np.array([0.0, 0.25]))
                    ty.wall(np.array([f1, g1]), zz - 0.05, zz + 1.0, np.array([0.0, 0.25]))
                    top = np.array([[f0, f1, g1], [f0, g1, g0]])
                    ty.tris(top, zz + 1.0, np.array([[[0, 0], [2, 0], [2, 1]], [[0, 0], [2, 1], [0, 1]]], float))
                    tyre_runs.append(ac(np.array([(f0 + g0) / 2, (f1 + g1) / 2]), np.full(2, zz)))   # Kollision
                    tyres += 1
                if j % 9 >= 6:                                           # Gruppen aus 6 Banden, dann 3 frei
                    continue
                off = v * (1.14 if has_tyres else 0.25 if kind == "wall" else -0.8)
                zb = (0.05 if kind == "wall" else 0.95)
                e = np.array([a + off, b + off])
                z = geo.sample(e[:, 0], e[:, 1]) + zb
                row = (serial // 3) % len(BANNERS)
                serial += 1
                o = len(P)
                P += list(ac(e, z)) + list(ac(e, z + BOARD_H))
                left_first = float(v[0] * t[1] - v[1] * t[0]) > 0          # von der Strecke aus links -> rechts lesbar
                u = (0.0, 1.0) if left_first else (1.0, 0.0)
                UV += [(u[0], (row + 1) / 8), (u[1], (row + 1) / 8), (u[0], row / 8), (u[1], row / 8)]
                T += [(o, o + 1, o + 3), (o, o + 3, o + 2), (o + 3, o + 1, o), (o + 2, o + 3, o)]
                if kind == "guard_rail":                                 # zwei Pfosten
                    for w0 in (a + t * 0.6 + off, b - t * 0.6 + off):
                        zz = float(geo.sample(w0[:1], w0[1:])[0])
                        pp = np.array([w0 - t * 0.05, w0 + t * 0.05])
                        ob = len(PB)
                        PB += list(ac(pp, np.full(2, zz))) + list(ac(pp, np.full(2, zz + zb + 0.1)))
                        TB += [(ob, ob + 1, ob + 3), (ob, ob + 3, ob + 2), (ob + 3, ob + 1, ob), (ob + 2, ob + 3, ob)]
                count += 1
    if P:
        k.add_mesh("hhr_banner", np.array(P, np.float32), np.array(T), "hhr_banner", uv=np.array(UV, np.float32),
                   lod_out=900, cast_shadows=False, group="hhr_banner")
    if PB:
        k.add_mesh("hhr_banner_posts", np.array(PB, np.float32), np.array(TB), "hhr_steel",
                   uv=np.zeros((len(PB), 2), np.float32), lod_out=400, cast_shadows=False, group="hhr_banner_posts")
    ty.add(k, "hhr_tyres", "hhr_tyres", lod_out=900)
    if tyre_runs:                                  # Reifenstapel kollidieren (0,9 m tief, 1,0 m hoch)
        import collide
        collide.add_walls(k, "1WALL_hhr_tyres", tyre_runs, "hhr_tyres", thick=0.9, lo=-0.1, hi=1.0)
    boards.tyres = tyres
    return count


# ------------------------------------------------------------------ Kiesbetten
def gravel_polygons(gp, ways, debug=None):
    """Kiesbetten = Auslaufzone außen in Kurven (Fahrbahnrand+4 m bis vor die Mauer) UND im Luftbild sandfarben.
    Nicht kartiert (OSM) -> aus Geometrie + DOP abgeleitet; Asphalt-Auslaufzonen (grau) fallen durch den Farbtest."""
    import rasterio.features
    import rasterio.transform as rtf
    from config import DOP_DIR
    Image.MAX_IMAGE_PIXELS = None
    n = len(gp.xy)
    ks = gaussian_filter1d(gp.k, 12.0 / gp.step, mode="wrap")
    barriers = shapely.union_all([LineString(r["xy"]) for r in ways.values()
                                  if r["tags"].get("barrier") in ("wall", "guard_rail", "fence") and len(r["xy"]) > 1])
    pit = LineString(ways["15446020"]["xy"]).buffer(9)
    zones = []
    for sign in (-1, 1):                               # sign = Seite (+ rechts); außen, wenn die Kurve zur anderen Seite dreht
        out = ks * sign < -1 / 220.0
        out = ndimage.binary_dilation(out, iterations=int(25 / gp.step))            # Bremszone davor/danach
        for run in _runs(out):
            if len(run) * gp.step < 30:
                continue
            idx = run[::4]
            inner = gp.xy[idx] + gp.r[idx] * (sign * (gp.half[idx] + 4.2))[:, None]
            far = []
            for i in idx:
                ray = LineString([gp.xy[i] + gp.r[i] * sign * (gp.half[i] + 5.0), gp.xy[i] + gp.r[i] * sign * 42.0])
                hit = ray.intersection(barriers)
                d = 26.0 if hit.is_empty else max(6.0, Point(*gp.xy[i]).distance(hit) - 1.4)
                far.append(min(d, 40.0))
            far = np.minimum(gaussian_filter1d(np.array(far), 2), np.array(far))
            outer = gp.xy[idx] + gp.r[idx] * (sign * far)[:, None]
            keep = far > gp.half[idx] + 6.5
            for a in range(len(idx) - 1):
                if keep[a] and keep[a + 1]:
                    q = shapely.Polygon([inner[a], inner[a + 1], outer[a + 1], outer[a]])
                    if q.is_valid and q.area > 1:
                        zones.append(q)
    if not zones:
        return shapely.Polygon()
    zone = shapely.union_all(zones).buffer(0.5).difference(pit)
    # Farbtest im Luftbild (0,5 m/px über den vier Ring-Kacheln)
    x0, y1 = 468000.0, 5465000.0
    mos = Image.new("RGB", (4000, 4000))
    for e in (468, 469):
        for nn in (5463, 5464):
            f = DOP_DIR / f"{e}_{nn}.jpg"
            if f.exists():
                mos.paste(Image.open(f).convert("RGB").resize((2000, 2000), Image.LANCZOS), ((e - 468) * 2000, (5464 - nn) * 2000))
    a = np.asarray(mos, np.float32)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    br = (R + G + B) / 3
    sand = (br > 150) & (br < 232) & (R - B > 17) & (R - B < 62) & (R >= G - 2) & (G - B > 6)
    sand = ndimage.binary_closing(ndimage.binary_opening(sand, iterations=2), iterations=4)
    tf = rtf.from_origin(x0, y1, 0.5, 0.5)
    zm = rasterio.features.rasterize([(zone, 1)], out_shape=(4000, 4000), transform=tf, dtype="uint8").astype(bool)
    m = sand & zm
    polys = [shapely.geometry.shape(g) for g, v in rasterio.features.shapes(m.astype("uint8"), mask=m, transform=tf) if v == 1]
    polys = [q.buffer(0) for q in polys if q.area > 120]
    out = shapely.union_all(polys).buffer(1.0).buffer(-1.0).simplify(0.6) if polys else shapely.Polygon()
    if debug is not None:
        img = a.copy()
        img[zm & ~m] = img[zm & ~m] * 0.6 + np.array([0, 90, 255]) * 0.4
        img[m] = img[m] * 0.35 + np.array([255, 0, 0]) * 0.65
        Image.fromarray(img.astype(np.uint8)).crop((0, 300, 4000, 3300)).resize((1600, 1200)).save(debug, quality=85)
    return out


def gravel_texture():
    from dds import dds_bc1
    S = 512
    v = _noise((S, S), [(0.7, 13.0), (2.0, 7.0), (22, 6.0)], 71)
    rng = np.random.default_rng(72)
    peb = ndimage.gaussian_filter(((rng.random((S, S)) > 0.9) * rng.uniform(-28, 28, (S, S))).astype(np.float32), 0.8)
    v = v + peb * 2.2
    rgb = np.stack([188 + v, 178 + v * 0.98, 154 + v * 0.92], -1)
    return dds_bc1(Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)))


def gravel_material(k):
    k.add_texture("hhr_gravel.dds", gravel_texture())
    k.add_material("hhr_gravel", "ksPerPixel", {"ksAmbient": 0.5, "ksDiffuse": 0.5, "ksSpecular": 0.02, "ksSpecularEXP": 6.0,
                                                "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": "hhr_gravel.dds"})


def gravel(k, gp, terrain, ways):
    """Kiesbetten als Optik auf dem Gelände (Physik bleibt die Fläche darunter). terrain: hockenheim_gp.Terrain."""
    g = gravel_polygons(gp, ways, debug=OUT / "kies_zonen.jpg")
    if g.is_empty:
        return 0.0
    gravel_material(k)
    area, part = 0.0, 0
    for piece in shapely.get_parts(g):
        if piece.geom_type != "Polygon" or piece.area < 80:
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


def build(out=None, exclude=None):
    """exclude: UTM-Fläche, in der keine Dreiecke entstehen (alter Kurs fährt dort durch)."""
    import textures
    from kn5 import KN5
    k = KN5("hockenheim_venue")
    if exclude is not None:
        from config import ORIGIN_E, ORIGIN_N
        shapely.prepare(exclude)
        _orig = k.add_mesh

        def _add(name, pos, idx, material, *a, **kw):
            pos = np.asarray(pos, np.float32)
            idx = np.asarray(idx, np.int64).reshape(-1, 3)
            c = pos[idx].mean(1)
            keep = ~shapely.contains_xy(exclude, c[:, 0] + ORIGIN_E, ORIGIN_N - c[:, 2])
            _add.dropped += int((~keep).sum())
            return _orig(name, pos, idx[keep], material, *a, **kw)
        _add.dropped = 0
        k.add_mesh = _add
    k.add_texture("hhr_stand_panel.dds", panel_texture())
    k.add_material("hhr_stand_panel", "ksPerPixel", {"ksAmbient": 0.46, "ksDiffuse": 0.48, "ksSpecular": 0.03, "ksSpecularEXP": 10.0,
                                                     "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": "hhr_stand_panel.dds"})
    for name, col, spec in (("hhr_roof", (206, 210, 214), 0.25), ("hhr_steel", (92, 98, 104), 0.2)):
        k.add_texture(name + ".dds", textures.flat_dds(col))
        k.add_material(name, "ksPerPixel", {"ksAmbient": 0.45, "ksDiffuse": 0.5, "ksSpecular": spec, "ksSpecularEXP": 30.0,
                                            "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": name + ".dds"})
    track, ways = _gp_line()
    S = stands()
    tris = 0
    for i, st in enumerate(S):
        n = build_stand(k, st, i)
        tris += n
        print(f"  {st['name'][:22]:22s} Tiefe {st['d1'] - st['d0']:5.1f} m, Höhe {st['H']:4.1f} m, Vorderkante {st['front'].length:4.0f} m, "
              f"{'Dach' if st['roof'] is not None else 'offen'}, {n} Dreiecke")
    fl = fences(k, S, track, ways)
    tris += pit_building(k)
    tris += pit_extras(k)
    nb = boards(k, track, ways)
    out = out or BUILD / "hockenheim_venue.kn5"
    if exclude is not None:
        print(f"  {k.add_mesh.dropped} Dreiecke im Ausschlussbereich weggelassen")
    k.write(out)
    print(f"{len(S)} Tribünen, {tris} Dreiecke, {fl:.0f} m Fangzaun, {nb} Werbebanden ({nb * BOARD_L:.0f} m), {boards.tyres} Reifenstapel-Felder "
          f"-> {out} ({out.stat().st_size / 1e6:.1f} MB)")


def write_ids():
    """LoD2-Gebäude unter den Tribünen-Grundrissen -> data/landmarks/hockenheim_ids.json (build._landmark_hidden).
    Wie landmarks.footprints: Grundriss je Gebäude aus den Dachdreiecken; ausgeblendet ab 60 % Überdeckung."""
    from collections import defaultdict
    S = stands()
    cover = shapely.union_all([s["poly"].buffer(3.0) for s in S])
    x0, y0, x1, y1 = cover.bounds
    ids, area = [], 0.0
    for ke in range(int(x0 // 1000), int(x1 // 1000) + 1):
        for kn in range(int(y0 // 1000), int(y1 // 1000) + 1):
            f = DATA / "lod2_npz" / f"{ke}_{kn}_v3.npz"
            if not f.exists():
                continue
            z = np.load(f, allow_pickle=True)
            per = defaultdict(list)
            for tri, b in zip(z["roofs"], z["roof_bid"]):
                q = shapely.Polygon(tri[:, :2])
                if q.area > 0.01:
                    per[int(b)].append(q.buffer(0.05))
            for b, ps in per.items():
                fp = shapely.union_all(ps)
                if str(z["func"][b]).startswith("53001") or fp.area < 1:
                    continue
                if fp.intersection(cover).area > 0.6 * fp.area:
                    ids.append([ke, kn, b])
                    area += fp.area
    found, _ = pit_footprint()
    if found is not None and [found[0], found[1], found[2]] not in ids:
        ids.append([found[0], found[1], found[2]])                     # Boxengebäude (eigenes Modell)
        area += found[3].area
    from kn5 import KN5
    pit_extras.tower = None
    pit_extras(KN5("tmp"))                                              # ermittelt den Turm (eigenes Modell)
    if pit_extras.tower is not None and pit_extras.tower not in ids:
        ids.append(pit_extras.tower)
    p = DATA / "landmarks" / "hockenheim_ids.json"
    p.write_text(json.dumps(ids))
    print(f"{len(ids)} LoD2-Gebäude ({area:.0f} m²) werden ausgeblendet -> {p}")


if __name__ == "__main__":
    write_ids() if sys.argv[1:] == ["ids"] else build()
