"""Sitzbänke aus OpenStreetMap (amenity=bench) als einfache Modelle -> build/benches.kn5.

Rein visuell, keine Kollision,
Sichtweite 120 m. Ausrichtung aus dem OSM-Tag `direction` (Blickrichtung der Sitzenden), sonst zur nächsten Straße.
Daten: (c) OpenStreetMap-Mitwirkende, ODbL

    python benches.py scan     # OSM-Extrakt lesen -> data/osm/benches.pkl (einige Minuten)
    python benches.py          # build/benches.kn5
"""
import pickle
import sys

import numpy as np
import shapely
import shapely.ops                   # fehlte (AttributeError shapely.ops ohne ausstattung.py)

import textures
from config import BUILD, E_MIN, E_MAX, N_MIN, N_MAX, ORIGIN_E, ORIGIN_N, OSM_DIR
from geo import sample
from kn5 import KN5

FILE = OSM_DIR / "benches.pkl"
BASE_H = 100.0
LOD_OUT = 120.0
RAIL_CLEAR = 3.5         # m Mindestabstand einer Bank zur nächsten Gleisachse
LEN, SEAT_D, SEAT_H, BACK_H = 1.8, 0.45, 0.45, 0.42
CARD = {"N": 0, "NNE": 22.5, "NE": 45, "ENE": 67.5, "E": 90, "ESE": 112.5, "SE": 135, "SSE": 157.5, "S": 180,
        "SSW": 202.5, "SW": 225, "WSW": 247.5, "W": 270, "WNW": 292.5, "NW": 315, "NNW": 337.5}


def scan():
    import osmium
    from pyproj import Transformer

    tr = Transformer.from_crs(4326, 25832, always_xy=True)
    inv = Transformer.from_crs(25832, 4326, always_xy=True)
    lo = inv.transform(E_MIN * 1000 - 2000, N_MIN * 1000 - 2000)
    hi = inv.transform(E_MAX * 1000 + 2000, N_MAX * 1000 + 2000)
    out = []

    class H(osmium.SimpleHandler):
        def node(self, n):
            if n.tags.get("amenity") != "bench":
                return
            loc = n.location
            if not (lo[0] <= loc.lon <= hi[0] and lo[1] <= loc.lat <= hi[1]):
                return
            x, y = tr.transform(loc.lon, loc.lat)
            if E_MIN * 1000 <= x <= E_MAX * 1000 and N_MIN * 1000 <= y <= N_MAX * 1000:
                t = n.tags
                out.append(dict(id=n.id, xy=(x, y), direction=t.get("direction", ""), backrest=t.get("backrest", ""),
                                material=t.get("material", ""), seats=t.get("seats", "")))

    H().apply_file(str(OSM_DIR / "karlsruhe-regbez.osm.pbf"))
    pickle.dump(out, open(FILE, "wb"))
    print(len(out), "Bänke ->", FILE)


def _bearing(tag):
    tag = (tag or "").strip().upper()
    if tag in CARD:
        return CARD[tag]
    try:
        return float(tag) % 360.0
    except ValueError:
        return None


_BOX_T = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
                   [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]])


def _box(c, ex, ey, ez, fwd):
    """Quader mit nur 8 Ecken (gemeinsame Vertices, Normalen zur Ecke hin): 11.159 Bänke sollen klein bleiben.
    ex entlang fwd (horizontal), ey Höhe, ez quer."""
    f = np.array([fwd[0], 0.0, fwd[1]])
    s_ = np.array([-f[2], 0.0, f[0]])
    up = np.array([0.0, 1.0, 0.0])
    V, N = [], []
    for sy in (-1, 1):
        for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            V.append(np.asarray(c) + f * ex * sx + up * ey * sy + s_ * ez * sz)
            n = f * sx + up * sy + s_ * sz
            N.append(n / np.linalg.norm(n))
    V, T = np.array(V), _BOX_T.copy()
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    flip = (fn * (V[T].mean(1) - np.asarray(c))).sum(1) < 0
    T[flip] = T[flip][:, ::-1]
    return V, np.array(N), T


def geometry(base, fwd, backrest=True):
    """base: AC-Fußpunkt, fwd: Blickrichtung der Sitzenden (AC x, z, Einheitsvektor) -> {Material: [(V, N, T)]}"""
    base = np.asarray(base, float)
    f3 = np.array([fwd[0], 0.0, fwd[1]])
    side = (-fwd[1], fwd[0])                           # Längsrichtung der Bank
    s3 = np.array([side[0], 0.0, side[1]])
    parts = {"bench_wood": [], "bench_metal": []}
    # _box: ex entlang der übergebenen Richtung, ez quer dazu -> Längsrichtung übergeben
    parts["bench_wood"].append(_box(base + [0, SEAT_H, 0], LEN / 2, 0.03, SEAT_D / 2, side))
    if backrest:
        parts["bench_wood"].append(_box(base + [0, SEAT_H + 0.12 + BACK_H / 2, 0] - f3 * (SEAT_D / 2 + 0.02),
                                        LEN / 2, BACK_H / 2, 0.025, side))
    for sg in (-1, 1):                                 # Wangen, 0,3 m in den Boden (Geländeunschärfe)
        c = base + s3 * sg * (LEN / 2 - 0.18) + [0, (SEAT_H - 0.3) / 2, 0]
        parts["bench_metal"].append(_box(c, 0.03, (SEAT_H + 0.3) / 2, SEAT_D / 2, side))
    return parts


def build():
    from roads import load_roads
    import ausstattung_ost                          # Ost-Erweiterung HINTER den Altbestand (ausstattung_ost.py)
    B = pickle.load(open(FILE, "rb")) + ausstattung_ost.laden_ost("benches")
    import ausstattung_nord                         # Nord + hessischer Rand, ganz hinten (ausstattung_nord.py)
    B = B + ausstattung_nord.laden_nord("benches")
    roads = [r for r in load_roads() if not r["tunnel"]]
    tree = shapely.STRtree([r["line"] for r in roads])
    xs = np.array([b["xy"][0] for b in B])
    ys = np.array([b["xy"][1] for b in B])
    # Bank in einer Fahrbahn -> quer hinaus an den Rand (0,5 m daneben).
    # Alle Wege im Umkreis prüfen, nicht nur den nächsten (breite Straße neben einer Einmündung); zwei Durchgänge.
    n_raus = 0
    for j in range(len(B)):
        moved = False
        for _ in range(2):
            p = shapely.Point(xs[j], ys[j])
            hit = None
            for i in tree.query(p, predicate="dwithin", distance=12.0):
                r = roads[i]
                if not r["bridge"] and r["line"].distance(p) < r["w"] / 2 + 0.3:
                    hit = r
                    break
            if hit is None:
                break
            r = hit
            q = shapely.ops.nearest_points(r["line"], p)[0]
            v = np.array([xs[j] - q.x, ys[j] - q.y])
            if np.linalg.norm(v) < 0.05:                    # genau auf der Achse: quer zur Fahrtrichtung
                s_ = r["line"].project(p)
                a_, b_ = r["line"].interpolate(max(s_ - 1, 0)), r["line"].interpolate(min(s_ + 1, r["line"].length))
                v = np.array([-(b_.y - a_.y), b_.x - a_.x])
            v = v / max(np.linalg.norm(v), 1e-9)
            xs[j], ys[j] = q.x + v[0] * (r["w"] / 2 + 0.5), q.y + v[1] * (r["w"] / 2 + 0.5)
            moved = True
        n_raus += moved
    print(f"{n_raus} Bänke aus einer Fahrbahn an den Rand gesetzt")
    import gehweg_dz                                # ebene Gehwege – Fußpunkt auf gebaute Höhe
    z = np.asarray(sample(xs, ys, nan=True), float) + gehweg_dz.lookup(xs, ys)
    z = ausstattung_nord.hoehe("benches", xs, ys, z)
    k = KN5("benches")
    for name, col in (("bench_wood", (120, 86, 58)), ("bench_metal", (70, 74, 78))):
        k.add_texture(f"{name}.dds", textures.flat_dds(col))
        k.add_material(name, "ksPerPixel", {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.05,
                                            "ksSpecularEXP": 12.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                       {"txDiffuse": f"{name}.dds"})
    # keine Bank näher als RAIL_CLEAR an einer Gleisachse
    _rl = pickle.load(open(OSM_DIR / "rail.pkl", "rb"))["rails"]
    _rt = shapely.STRtree([shapely.LineString(np.asarray(q["xy"])[:, :2]) for q in _rl if len(q["xy"]) >= 2])
    _ri, _rd = _rt.query_nearest(shapely.points(np.column_stack([xs, ys])), return_distance=True, all_matches=False)
    rail_d = np.full(len(B), 1e9)
    rail_d[_ri[0]] = _rd
    n_rail = int((rail_d < RAIL_CLEAR).sum())
    n = n_dir = n_road = 0
    for bi, (b, x, y, zz) in enumerate(zip(B, xs, ys, z)):
        if not np.isfinite(zz) or rail_d[bi] < RAIL_CLEAR:
            continue
        brg = _bearing(b["direction"])
        if brg is not None:
            d = (np.sin(np.radians(brg)), np.cos(np.radians(brg)))
            n_dir += 1
        else:
            p = shapely.Point(x, y)
            i = tree.nearest(p)
            q = shapely.ops.nearest_points(roads[i]["line"], p)[0]
            v = np.array([q.x - x, q.y - y])
            L = np.linalg.norm(v)
            if 0.5 < L < 40:
                d = tuple(v / L)                       # zur Straße schauen
                n_road += 1
            else:
                a = (b["id"] * 2654435761 % 360) * np.pi / 180
                d = (np.sin(a), np.cos(a))
        base = (x - ORIGIN_E, zz - BASE_H, -(y - ORIGIN_N))
        for mat, objs in geometry(base, (d[0], -d[1]), backrest=b["backrest"] != "no").items():
            for V, N, T in objs:
                k.add_mesh("benches", V, T, mat, normals=N, cast_shadows=False, lod_out=LOD_OUT,
                           group=f"benches_{mat}")
        n += 1
    out = BUILD / "benches.kn5"
    k.write(out)
    print(f"{n_rail} Bänke im Gleisbereich weggelassen")
    print(f"{n} Bänke ({n_dir} mit OSM-Richtung, {n_road} zur Straße gedreht) -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    import shapely.ops  # noqa: F401
    if len(sys.argv) > 1 and sys.argv[1] == "scan":
        scan()
    else:
        build()
