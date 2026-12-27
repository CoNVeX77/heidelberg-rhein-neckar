"""Gleise (Schotterbett, Schwellen, Schienen), Straßenbahn in der Fahrbahn, Bahnübergänge."""
import numpy as np
import shapely
from shapely.geometry import box

import bridges
import textures

GAUGE = 1.435
RAIL_W = 0.07
RAIL_H = 0.16
BALLAST_TOP = 1.35      # halbe Breite Oberkante
BALLAST_BOT = 2.2
XING_MAX = 30.0         # m: längere Gleisstücke im Belag sind kein Bahnübergang (kein Übergangsbelag)


def materials(k):
    k.add_texture("track.dds", textures.track_dds())
    k.add_material("track", "ksPerPixel",
                   {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.0, "ksSpecularEXP": 1.0,
                    "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": "track.dds"})
    k.add_texture("steel.dds", textures.flat_dds((92, 88, 84)))
    k.add_material("steel", "ksPerPixel",
                   {"ksAmbient": 0.4, "ksDiffuse": 0.4, "ksSpecular": 0.6, "ksSpecularEXP": 40.0,
                    "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": "steel.dds"})
    k.add_texture("xing.dds", textures.crossing_panel_dds())
    k.add_material("xing", "ksPerPixel",
                   {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.05, "ksSpecularEXP": 5.0,
                    "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": "xing.dds"})
    k.add_texture("andreas.dds", textures.andreaskreuz_dds())
    k.add_material("andreas", "ksPerPixel",
                   {"ksAmbient": 0.5, "ksDiffuse": 0.5, "ksSpecular": 0.1, "ksSpecularEXP": 10.0,
                    "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": "andreas.dds"})


class Acc:
    """Sammelt Dreiecke je Material."""

    def __init__(self):
        self.d = {}

    def add(self, mat, V, T, uv):
        lst = self.d.setdefault(mat, [[], [], [], 0])
        lst[0].append(V)
        lst[1].append(T + lst[3])
        lst[2].append(uv)
        lst[3] += len(V)


def _frame(xy):
    t = np.gradient(xy, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return t, np.stack([-t[:, 1], t[:, 0]], 1)


def _densify_line(ls, step=2.0):
    n = max(2, int(np.ceil(ls.length / step)) + 1)
    s = np.linspace(0, ls.length, n)
    return s, np.array([ls.interpolate(v).coords[0] for v in s])


def _band(xy, z, offs, zoffs, s, uv_u, both=False):
    """Querprofil-Band: offs (Querversatz), zoffs (Höhenversatz) -> Vertices, Dreiecke, UV."""
    t, nrm = _frame(xy)
    m, n = len(offs), len(xy)
    V = np.zeros((n * m, 3))
    uv = np.zeros((n * m, 2))
    for j, (o, dz) in enumerate(zip(offs, zoffs)):
        V[j::m, :2] = xy + nrm * o
        V[j::m, 2] = z + dz
        uv[j::m, 0] = uv_u[j]
        uv[j::m, 1] = s
    T = []
    for i in range(n - 1):
        for j in range(m - 1):
            a, b = i * m + j, i * m + j + 1
            c, d = a + m, b + m
            T += [(a, b, d), (a, d, c)]      # Profil von links (+n) nach rechts: offs absteigend
    T = np.array(T)
    if both:
        T = np.vstack([T, T[:, ::-1]])
    return V, T, uv


def _rails(acc, xy, z, s, flush, gauge=GAUGE, surface=None):
    base = 0.02 if flush else 0.18
    h = 0.02 if flush else RAIL_H
    for side in (-1, 1):
        o = side * (gauge + RAIL_W) / 2
        offs = [o + RAIL_W/2, o + RAIL_W/2, o - RAIL_W/2, o - RAIL_W/2]
        zo = [base - h + 0.0, base, base, base - h]
        V, T, uv = _band(xy, z, offs, zo, s / 4, [0, 0.3, 0.7, 1], both=True)
        if surface is not None:
            V[:, 2] = surface(V[:, 0], V[:, 1]) + np.tile(zo, len(xy)) + 0.005
        acc.add("steel", V, T, uv)


import rail_clearance
import rail_bridge_fix


def add_rails(k, ke, kn, ctx, roadf, paved, road_z=None):
    road_z = road_z or roadf
    """ctx: dict(rails, rail_tree, roads, road_tree, nodes). paved: Fahrbahnpolygon (Kachel, ungeclippt)."""
    e0, n0 = ke * 1000, kn * 1000
    tb = box(e0, n0, e0 + 1000, n0 + 1000)
    acc = Acc()
    rails = ctx["rails"]
    road_area = shapely.make_valid(paved).buffer(0.3) if not paved.is_empty else paved
    if not road_area.is_empty:
        road_area = shapely.make_valid(road_area)
    nb = nflush = 0
    import parkhaus                                  # keine Gleise im Einschnitt der Parkhausrampe
    cut = parkhaus.trench()
    cut = cut if not cut.is_empty and cut.intersects(tb) else None
    # Feste Quellreihenfolge statt systemabhängiger Reihenfolge der räumlichen Treffer.
    for i in sorted(ctx["rail_tree"].query(tb)):
        r = rails[i]
        if r["tunnel"]:
            continue
        # OSM gauge in millimetres. Multi-gauge ways retain their main pair.
        gauge_tag = str(r.get("gauge") or "").split(";")[0].strip()
        gauge = int(gauge_tag)/1000 if gauge_tag.isdigit() and 500 <= int(gauge_tag) <= 2000 else GAUGE
        # Bahnbrücke auf Fahrbahnhöhe quer über einer Straße (Zonen ohne Höhendaten) -> als Gleis
        # auf dem Gelände bauen statt als Brücke mit Kollision (rail_clearance.py)
        if r["bridge"] and not rail_clearance.conflict(r, ctx["roads"], ctx["road_tree"]):
            mid = r["line"].interpolate(0.5, normalized=True)
            if e0 <= mid.x < e0 + 1000 and n0 <= mid.y < n0 + 1000 and r["line"].length > 4:
                r.setdefault("w", 4.5)
                s, xy, z, _ = bridges.profile(r)
                if rail_bridge_fix.FLUSH.get(r["id"]):
                    # Straßenbahn auf einer Straßenbrücke -> Asphaltdeck auf Fahrbahnhöhe, befahrbar,
                    # Schienen bündig, Brüstung nur am freien Rand (rail_bridge_fix.py)
                    ctx["add_bridge"](k, r, 4.6, e0, n0, "road", f"rl_{r['id']}", deck_physics=True, zfun=road_z)
                    _rails(acc, xy, z + 0.02, s, flush=True, gauge=gauge)
                    nflush += 1
                else:
                    ctx["add_bridge"](k, r, 4.6, e0, n0, "track", f"rl_{r['id']}", deck_physics=False)
                    _rails(acc, xy, z + 0.02, s, flush=False, gauge=gauge)
                nb += 1
            continue
        part = r["line"].intersection(tb)
        if cut is not None and not part.is_empty:
            part = part.difference(cut)
        if part.is_empty:
            continue
        for ls in getattr(part, "geoms", [part]):
            if ls.geom_type != "LineString" or ls.length < 1:
                continue
            try:
                inside = ls.intersection(road_area) if not road_area.is_empty else shapely.LineString()
                outside = ls.difference(road_area) if not road_area.is_empty else ls
            except shapely.errors.GEOSException:
                ra = shapely.set_precision(road_area, 0.01)
                inside, outside = ls.intersection(ra), ls.difference(ra)
            for g in getattr(outside, "geoms", [outside]):
                if g.is_empty or g.geom_type != "LineString" or g.length < 0.5:
                    continue
                s, xy = _densify_line(g)
                z = roadf(xy[:, 0], xy[:, 1])
                zt = z
                z = rail_bridge_fix.lift(r, xy, z)       # am Brückenende auf Deckhöhe heranführen
                sv = s + g.project(shapely.Point(g.coords[0]))
                V, T, uv = _band(xy, z, [BALLAST_BOT, BALLAST_TOP, -BALLAST_TOP, -BALLAST_BOT],
                                 [-0.45, 0.03, 0.03, -0.45], sv / 2.4, [0.0, 0.08, 0.92, 1.0])
                if (z - zt).max() > 0.2:                 # angehobenes Stück: Böschungsfuß bis ins Gelände ziehen
                    for j in (0, 3):
                        V[j::4, 2] = np.minimum(V[j::4, 2], roadf(V[j::4, 0], V[j::4, 1]) - 0.15)
                if not road_area.is_empty:               # Schotter, der in den Belag ragt, unter die Fahrbahn
                    inr = shapely.contains_xy(road_area, V[:, 0], V[:, 1])
                    if inr.any():
                        V[inr, 2] = np.minimum(V[inr, 2], road_z(V[inr, 0], V[inr, 1]) - 0.25)
                acc.add("track", V, T, uv)
                _rails(acc, xy, z, sv, flush=False, gauge=gauge)
            for g in getattr(inside, "geoms", [inside]):
                if g.is_empty or g.geom_type != "LineString" or g.length < 0.3:
                    continue
                s, xy = _densify_line(g, 1.0)
                z = road_z(xy[:, 0], xy[:, 1])
                # Der 3 m breite Übergangsbelag war für Bahnübergänge gedacht, lag aber auf ganzer Länge unter
                # der OEG (narrow_gauge), wo das Gleis neben/in der Fahrbahn läuft. Nur noch für kurze Querungen.
                if r["kind"] != "tram" and g.length <= XING_MAX:
                    V, T, uv = _band(xy, z, [1.5, -1.5], [0.015, 0.015], s / 1.2, [0, 1])
                    V[:, 2] = road_z(V[:, 0], V[:, 1]) + 0.015
                    acc.add("xing", V, T, uv)
                _rails(acc, xy, z, s, flush=True, gauge=gauge, surface=road_z)
    # Andreaskreuze an Bahnübergängen (nur Vollbahn auf modellierten Straßen)
    nx = 0
    for nd in ctx["nodes"]:
        if nd["kind"] != "level_crossing" or not (e0 <= nd["x"] < e0 + 1000 and n0 <= nd["y"] < n0 + 1000):
            continue
        pt = shapely.Point(nd["x"], nd["y"])
        ri = ctx["rail_tree"].nearest(pt)
        if rails[ri]["kind"] == "tram" or rails[ri]["line"].distance(pt) > 1.0:
            continue
        # Straße, die den Bahnübergangs-Knoten wirklich enthält (sonst die nächste)
        own = [i for i in ctx.get("node_ways", {}).get(nd["id"], ()) if ctx["roads"][i]["line"].distance(pt) <= 2.0]
        wi = own[0] if own else ctx["road_tree"].nearest(pt)
        w = ctx["roads"][wi]
        if w["line"].distance(pt) > 2.0:
            continue
        s0 = w["line"].project(pt)
        for direction in (1, -1):
            s = s0 - direction * 6.0
            if not (0 < s < w["line"].length):
                continue
            p = np.array(w["line"].interpolate(s).coords[0])
            q = np.array(w["line"].interpolate(min(w["line"].length, max(0, s + direction))).coords[0])
            t = (q - p) / max(np.linalg.norm(q - p), 1e-9)
            right = np.array([t[1], -t[0]])
            base = p + right * (w["w"] / 2 + 1.0)
            # Die OEG läuft 9–16 m neben der B 3; bei Seitenstraßen, die
            # gleich nach dem Abbiegen das Gleis queren, stand das Kreuz 6 m vor dem Gleis in der B 3. Kreuze, die in
            # oder direkt an einer anderen Fahrbahn stünden, weglassen.
            if _in_other_road(ctx, wi, base):
                continue
            zb = float(roadf(base[0:1], base[1:2])[0])
            _andreas(acc, base, t, zb)
            nx += 1
    for mat, (Vs, Ts, UVs, _) in acc.d.items():
        V = np.vstack(Vs)
        T = np.vstack(Ts)
        uv = np.vstack(UVs).astype(np.float32)
        P = ctx["to_ac"](V[:, 0], V[:, 1], V[:, 2])
        lod = {"steel": 250.0, "andreas": 300.0, "xing": 450.0}.get(mat, 900.0)
        k.add_mesh(f"rail_{mat}_{ke}_{kn}", P, T, mat, uv=uv, lod_out=lod, cast_shadows=False,
                   group=f"rail_{mat}_{k.root_name}")
    return {"rail_bridges": nb, "rail_flush": nflush, "andreas": nx}


def _in_other_road(ctx, wi, base, margin=1.0):
    pt = shapely.Point(float(base[0]), float(base[1]))
    for j in ctx["road_tree"].query(pt.buffer(25.0)):
        j = int(j)
        if j == wi:
            continue
        r = ctx["roads"][j]
        if r["line"].distance(pt) < r["w"] / 2 + margin:
            return True
    return False


def _andreas(acc, base, t, z):
    """Mast + Andreaskreuz (zwei gekreuzte Balken, beidseitig), Blickrichtung entgegen t."""
    side = np.array([t[1], -t[0]])
    pw = 0.05                                   # Mast
    corners = [base + side * pw * a + t * pw * b for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    V, T = [], []
    for q in range(4):
        p0, p1 = corners[q], corners[(q + 1) % 4]
        off = len(V)
        V += [[*p0, z - 0.3], [*p1, z - 0.3], [*p1, z + 2.6], [*p0, z + 2.6]]
        T += [(off, off + 1, off + 2), (off, off + 2, off + 3), (off, off + 2, off + 1), (off, off + 3, off + 2)]
    acc.add("steel", np.array(V), np.array(T), np.zeros((len(V), 2)))
    # Kreuz: zwei Balken 1,0 x 0,13 m, 45°, Mitte bei 2,2 m
    c = np.array([*base, z + 2.2]) - np.array([*t, 0]) * 0.06
    for ang in (45, -45):
        a = np.radians(ang)
        u = np.array([*side, 0]) * np.cos(a) + np.array([0, 0, 1]) * np.sin(a)
        v = np.array([*side, 0]) * -np.sin(a) + np.array([0, 0, 1]) * np.cos(a)
        V = np.array([c - u * 0.55 - v * 0.065, c + u * 0.55 - v * 0.065, c + u * 0.55 + v * 0.065,
                      c - u * 0.55 + v * 0.065])
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
        T = np.array([[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]])
        acc.add("andreas", V, T, uv)
