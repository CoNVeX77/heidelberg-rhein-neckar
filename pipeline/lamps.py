"""Straßenlaternen in Ortslagen (Basis-DLM): eigene build/lamps.kn5 + CSP-Lichter.

Laternen stehen auf dem Gehweg (Straßen mit Gehweg innerorts, wie build.SIDEWALK_HW), Ausleger zur Fahrbahn.
Rein visuell, keine Kollision. Autobahnen macht build_motorway_details.py.

python lamps.py          -> build/lamps.kn5 + build/lamps_stats.txt
"""
from collections import defaultdict

import numpy as np
import shapely

import textures
from config import BUILD, DATA, ORIGIN_E, ORIGIN_N
from geo import sample
from kn5 import KN5
from roads import load_roads

BASE_H = 100.0
SIDEWALK_W = 2.2                 # wie build.py
SIDEWALK_HW = {"primary", "secondary", "tertiary", "unclassified", "residential", "living_street",
               "primary_link", "secondary_link", "tertiary_link"}
# Klasse -> (Abstand m, beidseitig versetzt?, Masthöhe m, Ausleger m, Leuchtenlänge m)
STYLE = {
    "primary": (30.0, True, 9.0, 1.6, 0.80), "secondary": (30.0, True, 8.5, 1.5, 0.80),
    "primary_link": (30.0, False, 8.5, 1.5, 0.80), "secondary_link": (30.0, False, 8.0, 1.4, 0.80),
    "tertiary": (32.0, False, 7.5, 1.2, 0.70), "tertiary_link": (32.0, False, 7.5, 1.2, 0.70),
    "unclassified": (36.0, False, 6.0, 0.7, 0.60), "residential": (36.0, False, 6.0, 0.7, 0.60),
    "living_street": (30.0, False, 4.5, 0.0, 0.45),
}
LOD_OUT = 600.0
MAT_POLE, MAT_HEAD, MAT_GLOW = "lamp_town_pole", "lamp_town_head", "lamp_town_glow"


def placements(roads, ort):
    """-> Liste (x, y, dx, dy, hw): Standort (UTM) und Richtung zur Fahrbahn."""
    tree = shapely.STRtree([r["line"] for r in roads])
    out = []
    for r in roads:
        hw = r["hw"]
        if hw not in STYLE or r["bridge"] or r["tunnel"] or r["len"] < 12:
            continue
        piece = r["line"].intersection(ort)
        if piece.is_empty:
            continue
        spacing, both, *_ = STYLE[hw]
        side0 = 1 if int(r["id"]) % 2 else -1
        off = r["w"] / 2 + SIDEWALK_W - 0.45
        for ln in getattr(piece, "geoms", [piece]):
            if ln.geom_type != "LineString" or ln.length < 10:
                continue
            n = max(1, int(round(ln.length / spacing)))
            ss = (np.arange(n) + 0.5) * ln.length / n
            for k, s in enumerate(ss):
                p = ln.interpolate(s)
                a, b = ln.interpolate(max(0, s - 1.5)), ln.interpolate(min(ln.length, s + 1.5))
                t = np.array([b.x - a.x, b.y - a.y])
                if np.linalg.norm(t) < 1e-6:
                    continue
                t /= np.linalg.norm(t)
                side = side0 * (-1 if (both and k % 2) else 1)
                nrm = np.array([-t[1], t[0]]) * side
                q = np.array([p.x, p.y]) + nrm * off
                out.append((q[0], q[1], -nrm[0], -nrm[1], hw, int(r["id"])))
    # Konflikte: nicht auf fremder Fahrbahn / im Kreuzungsbereich
    keep = []
    seen = set()
    by_id = {int(r["id"]): r for r in roads}
    for x, y, dx, dy, hw, rid in out:
        pt = shapely.Point(x, y)
        bad = False
        for i in tree.query(pt, predicate="dwithin", distance=14):
            o = roads[i]
            if int(o["id"]) == rid:
                if o["line"].distance(pt) < o["w"] / 2 + 0.2:   # Mast auf der EIGENEN Fahrbahn (enge Schleife,
                    bad = True                                   # Wendehammer) – 2 von 27.706 standen 1,2 m darin
                    break
                continue
            if o["line"].distance(pt) < o["w"] / 2 + (1.2 if o["hw"] in STYLE else 2.5):
                bad = True
                break
        if bad:
            continue
        key = (int(x // 9), int(y // 9))
        if any((key[0] + i, key[1] + j) in seen for i in (-1, 0, 1) for j in (-1, 0, 1)):
            continue
        seen.add(key)
        keep.append((x, y, dx, dy, hw))
    del by_id
    return keep


BRIDGE_MIN_LEN = 25.0            # m: kürzere Brücken bekommen keine eigenen Laternen
BRIDGE_ORT_DIST = 60.0           # m: Brücke gilt als innerorts, wenn sie der Ortslage so nahe kommt


def bridge_placements(roads, ort, rails=()):
    """Laternen auf Straßenbrücken in/an
    Ortslagen. Sie stehen auf der Brüstungslinie am FREIEN Rand des Decks (nicht zwischen zwei Richtungsfahrbahnen
    und nicht neben dem Straßenbahn-Deck), Fußpunkt = Deckhöhe aus bridges.profile.
    -> Liste (x, y, dx, dy, hw, z_deck)."""
    import bridges
    import theodor_heuss                   # die Theodor-Heuss-Brücke hat eigene Lichtmasten
    br = [r for r in roads if r["bridge"] and not r["tunnel"] and r["hw"] in STYLE and r["len"] >= 4
          and r["id"] not in theodor_heuss.WAYS]
    import ernst_walz                      # ebenso die Ernst-Walz-Brücke
    br = [r for r in br if r["id"] not in ernst_walz.WAYS]
    if not br:
        return []
    decks = shapely.STRtree([shapely.buffer(r["line"], r["w"] / 2 + 0.3, cap_style="flat") for r in br])
    rail_lines = [r["line"] for r in rails if r.get("bridge") and not r.get("tunnel") and "line" in r]
    rtree = shapely.STRtree(rail_lines) if rail_lines else None
    by_node = {}
    for i, r in enumerate(br):
        for n in (r["nodes"][0], r["nodes"][-1]):
            by_node.setdefault(n, []).append(i)
    # Brückenzüge: aneinanderhängende Brückenwege derselben Fahrbahn -> gleichmäßiger Abstand über die ganze Brücke
    seen, out = set(), []
    for i0, r0 in enumerate(br):
        if i0 in seen:
            continue
        chain, front = [i0], [i0]
        seen.add(i0)
        while front:
            i = front.pop()
            for n in (br[i]["nodes"][0], br[i]["nodes"][-1]):
                for j in by_node.get(n, []):
                    if j not in seen and len(by_node[n]) == 2:
                        seen.add(j)
                        chain.append(j)
                        front.append(j)
        total = sum(br[i]["len"] for i in chain)
        if total < BRIDGE_MIN_LEN:
            continue
        if not any(ort.intersects(br[i]["line"]) or ort.distance(br[i]["line"]) < BRIDGE_ORT_DIST for i in chain):
            continue
        for i in chain:
            r = br[i]
            hw = r["hw"]
            spacing, both, *_ = STYLE[hw]
            s_prof, xy, z, _ = bridges.profile(r)
            ln = r["line"]
            n = max(1, int(round(ln.length / spacing)))
            off = r["w"] / 2 + 0.3 - 0.22         # knapp innerhalb der Brüstungslinie
            side0 = 1 if int(r["id"]) % 2 else -1
            for k, sv in enumerate((np.arange(n) + 0.5) * ln.length / n):
                p = ln.interpolate(sv)
                a, b = ln.interpolate(max(0, sv - 1.5)), ln.interpolate(min(ln.length, sv + 1.5))
                t = np.array([b.x - a.x, b.y - a.y])
                if np.linalg.norm(t) < 1e-6:
                    continue
                t /= np.linalg.norm(t)
                zd = float(np.interp(sv, s_prof, z))
                free = []
                for side in (1, -1):
                    nrm = np.array([-t[1], t[0]]) * side
                    probe = shapely.Point(*(np.array([p.x, p.y]) + nrm * (off + 1.5)))
                    inner = any(br[j] is not r for j in decks.query(probe, predicate="intersects"))
                    if not inner and rtree is not None:
                        inner = len(rtree.query(probe, predicate="dwithin", distance=3.0)) > 0
                    if not inner:
                        free.append(side)
                if not free:
                    continue
                if len(free) == 2:
                    sides = [side0 * (-1 if (both and k % 2) else 1)]
                else:
                    sides = free
                for side in sides:
                    nrm = np.array([-t[1], t[0]]) * side
                    q = np.array([p.x, p.y]) + nrm * off
                    out.append((q[0], q[1], -nrm[0], -nrm[1], hw, zd))
    return out


def drop_in_buildings(pl, clear=0.5):
    """Standorte in/an LoD2-Gebäuden (Dachflächen in Draufsicht) verwerfen."""
    from collections import defaultdict as dd
    by_tile = dd(list)
    for i, q in enumerate(pl):
        by_tile[(int(q[0] // 1000), int(q[1] // 1000))].append(i)
    bad = set()
    for (ke, kn), idx in by_tile.items():
        f = DATA / "lod2_npz" / f"{ke}_{kn}_v3.npz"
        if not f.exists():
            continue
        roofs = np.load(f)["roofs"][:, :, :2]
        if len(roofs) == 0:
            continue
        polys = shapely.polygons(roofs)
        tree = shapely.STRtree(polys)
        pts = shapely.buffer(shapely.points([pl[i][0] for i in idx], [pl[i][1] for i in idx]), clear, quad_segs=2)
        a, _ = tree.query(pts, predicate="intersects")
        bad.update(idx[j] for j in np.unique(a))
    return [q for i, q in enumerate(pl) if i not in bad], len(bad)


def _cyl(a, b, r, sides=8):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    d /= np.linalg.norm(d)
    ax = np.array([0.0, 1.0, 0.0]) if abs(d[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(d, ax)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    ang = np.arange(sides) * 2 * np.pi / sides
    ring = r * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)
    V = np.vstack((a + ring, b + ring))
    N = np.vstack((ring, ring)) / r
    T = []
    for i in range(sides):
        j = (i + 1) % sides
        T += [(i, sides + j, j), (i, sides + i, sides + j)]
    T = np.array(T)
    # Orientierung nach außen sicherstellen
    c = V[T].mean(1)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    flip = (fn * (c - (a + b) / 2)).sum(1) < 0
    T[flip] = T[flip][:, ::-1]
    return V, N, T


def _box(c, ex, ey, ez, fwd):
    """Quader mit Mittelpunkt c, halben Ausdehnungen; ex entlang fwd (horizontal)."""
    f = np.array([fwd[0], 0.0, fwd[1]])
    s = np.array([-f[2], 0.0, f[0]])
    up = np.array([0.0, 1.0, 0.0])
    axes = [(f, ex), (s, ez), (up, ey)]
    V, N, T = [], [], []
    for ai, (ax, e) in enumerate(axes):
        o1, o2 = [axes[k] for k in range(3) if k != ai]
        for sg in (1, -1):
            n = ax * sg
            base = np.asarray(c) + n * e
            quad = [base + o1[0] * o1[1] * i + o2[0] * o2[1] * j for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            k0 = len(V)
            V += quad
            N += [n] * 4
            t = np.array([[k0, k0 + 1, k0 + 2], [k0, k0 + 2, k0 + 3]])
            fn = np.cross(V[t[0, 1]] - V[t[0, 0]], V[t[0, 2]] - V[t[0, 0]])
            if np.dot(fn, n) < 0:
                t = t[:, ::-1]
            T += t.tolist()
    return np.array(V), np.array(N), np.array(T)


def lamp_geometry(base, fwd, hw, foot_depth=1.5):
    """base: AC-Fußpunkt (x, y, z), fwd: horizontale Richtung zur Fahrbahn (AC x, z)."""
    _, _, H, arm, L = STYLE[hw]
    base = np.asarray(base, float)
    f3 = np.array([fwd[0], 0.0, fwd[1]])
    parts = {MAT_POLE: [], MAT_HEAD: [], MAT_GLOW: []}
    foot = base - [0, foot_depth, 0]               # in den Boden (Höhen-Unschärfe); auf Brücken nur ins Deck
    top = base + [0, H, 0]
    rp = 0.09 if H >= 7.5 else 0.065
    parts[MAT_POLE].append(_cyl(foot, top - [0, 0.05, 0], rp))
    if arm > 0:
        tip = top + f3 * arm + [0, 0.15 * arm, 0]
        parts[MAT_POLE].append(_cyl(top - [0, 0.25, 0], tip, rp * 0.6, sides=6))
        hc = tip + f3 * (L / 2 - 0.05)
        th = 0.12
        parts[MAT_HEAD].append(_box(hc, L / 2, th / 2, 0.16 if L > 0.65 else 0.13, fwd))
        gv, gn, gt = _box(hc - [0, th / 2 + 0.012, 0], L / 2 - 0.06, 0.012, 0.11 if L > 0.65 else 0.09, fwd)
    else:                                          # Pilzleuchte (Wohnstraße/Altstadt)
        parts[MAT_HEAD].append(_box(top + [0, 0.30, 0], 0.26, 0.04, 0.26, fwd))
        gv, gn, gt = _box(top + [0, 0.12, 0], 0.17, 0.14, 0.17, fwd)
    parts[MAT_GLOW].append((gv, gn, gt))
    return parts


def build():
    # Straßen und Gleise wie der Blockbau laden (Brückenhöhen, bündige Straßenbahn-Decks)
    import build as B
    B._init_worker()
    roads = B._W["roads"]
    p = DATA / "bdlm" / "ortslage.wkb"
    ort = shapely.from_wkb(p.read_bytes())
    shapely.prepare(ort)
    pl = placements(roads, ort)
    bpl = bridge_placements(roads, ort, B.RAILCTX.get("rails", ()))
    pl, n_bld = drop_in_buildings(pl)
    print(f"{n_bld} Standorte in/an Gebäuden verworfen")
    xs = np.array([q[0] for q in pl])
    ys = np.array([q[1] for q in pl])
    import gehweg_dz                                # ebene Gehwege – Fußpunkt auf gebaute Höhe
    z = np.asarray(sample(xs, ys, nan=True), float) + gehweg_dz.lookup(xs, ys)
    ok = np.isfinite(z)
    k = KN5("lamps")
    for name, col in ((MAT_POLE, (78, 82, 86)), (MAT_HEAD, (60, 63, 66)), (MAT_GLOW, (250, 238, 214))):
        tex = f"{name}.dds"
        k.add_texture(tex, textures.flat_dds(col))
        k.add_material(name, "ksPerPixel",
                       {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.3 if name != MAT_GLOW else 0.05,
                        "ksSpecularEXP": 30.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                       {"txDiffuse": tex})
    cnt = defaultdict(int)
    for (x, y, dx, dy, hw), zz, good in zip(pl, z, ok):
        if not good:
            continue
        base = (x - ORIGIN_E, zz + 0.12 - BASE_H, -(y - ORIGIN_N))
        fwd = (dx, -dy)                            # UTM (Ost, Nord) -> AC (x, z)
        for mat, objs in lamp_geometry(base, fwd, hw).items():
            for V, N, T in objs:
                k.add_mesh("lamps", V, T, mat, normals=N, cast_shadows=False, lod_out=LOD_OUT,
                           group=f"lamps_{mat}")
        cnt[hw] += 1
    for x, y, dx, dy, hw, zd in bpl:               # Brückenlaternen: Fuß auf Deckhöhe, nur 0,4 m ins Deck
        base = (x - ORIGIN_E, zd - BASE_H, -(y - ORIGIN_N))
        for mat, objs in lamp_geometry(base, (dx, -dy), hw, foot_depth=0.4).items():
            for V, N, T in objs:
                k.add_mesh("lamps", V, T, mat, normals=N, cast_shadows=False, lod_out=LOD_OUT,
                           group=f"lamps_{mat}")
        cnt["Brücke"] += 1
    out = BUILD / "lamps.kn5"
    k.write(out)
    total = sum(cnt.values())
    msg = f"{total} Laternen -> {out} ({out.stat().st_size / 1e6:.1f} MB)\n" + \
          "".join(f"  {h:16s} {n}\n" for h, n in sorted(cnt.items(), key=lambda t: -t[1]))
    (BUILD / "lamps_stats.txt").write_text(msg, encoding="utf-8")
    print(msg)


LIGHT_POSITIONS = True           # Lichter als feste Positionen statt aus den Leuchtenglas-Netzen
LIGHT_CELL = 2000.0              # m: je Zelle ein eigener [LIGHT_SERIES_...]-Abschnitt (kurze Schlüssellisten)

_LIGHT_PARAMS = """DIRECTION = 0, -1, 0
SPOT = 150
SPOT_SHARPNESS = 0.35
RANGE = 22
RANGE_GRADIENT_OFFSET = 0.2
FADE_AT = 200
FADE_SMOOTH = 40
COLOR = 1, 0.84, 0.64, 9
COLOR_OFF = 0
CONDITION = NIGHT_SMOOTH
"""


def light_positions():
    """Mittelpunkt jedes Leuchtenglases aus build/lamps.kn5 (AC-Koordinaten x, y, z).
    CSP bildet Lichter aus Netzen, indem es JEDEN Eckpunkt mit allen schon gefundenen Gruppen
    vergleicht – bei 513.000 Eckpunkten und 21.400 Laternen kostete das beim Laden 64 s (CSP-Protokoll
    „Setting track lights“). Mit POSITION_n entfällt das Gruppieren. Zwischenspeicher build/lamps_lights.npz,
    gilt nur für genau diese lamps.kn5 (Größe + Änderungszeit)."""
    src = BUILD / "lamps.kn5"
    cache = BUILD / "lamps_lights.npz"
    st = src.stat()
    key = np.array([st.st_size, st.st_mtime_ns], np.int64)
    if cache.exists():
        d = np.load(cache)
        if np.array_equal(d["key"], key):
            return d["pos"]
    import kn5_read
    from scipy import sparse
    from scipy.sparse import csgraph
    from scipy.spatial import cKDTree
    _, mats, meshes, _ = kn5_read.read(src)
    mi = [m["name"] for m in mats].index(MAT_GLOW)
    P = np.concatenate([m["v"][:, :3] for m in meshes if m["mat"] == mi]).astype(np.float64)
    pairs = cKDTree(P).query_pairs(1.5, output_type="ndarray")      # Ecken desselben Glases hängen zusammen
    g = sparse.coo_matrix((np.ones(len(pairs), bool), (pairs[:, 0], pairs[:, 1])), shape=(len(P), len(P)))
    nc, lab = csgraph.connected_components(g, directed=False)
    cnt = np.bincount(lab, minlength=nc)
    pos = np.stack([np.bincount(lab, P[:, k], nc) / cnt for k in range(3)], 1)
    np.savez(cache, key=key, pos=pos)
    return pos


def _light_sections():
    """Ein [LIGHT_SERIES_...]-Abschnitt je LIGHT_CELL-Zelle mit POSITION_n (Licht 5 cm unter dem Glas)."""
    pos = light_positions()
    cell = np.floor(pos[:, [0, 2]] / LIGHT_CELL).astype(int)
    order = np.lexsort((pos[:, 2], pos[:, 0], cell[:, 1], cell[:, 0]))
    pos, cell = pos[order], cell[order]
    cut = np.flatnonzero(np.any(np.diff(cell, axis=0) != 0, axis=1)) + 1
    out = []
    for grp in np.split(np.arange(len(pos)), cut):
        cx, cz = cell[grp[0]]
        rows = "\n".join(f"POSITION_{i} = {pos[j, 0]:.2f}, {pos[j, 1] - 0.05:.2f}, {pos[j, 2]:.2f}"
                         for i, j in enumerate(grp))
        out.append(f"""
[LIGHT_SERIES_...]
ACTIVE = 1
DESCRIPTION = Strassenlaternen innerorts (lamps.py), Zelle {cx} {cz}, {len(grp)} Lichter
{_LIGHT_PARAMS}{rows}
""")
    return "".join(out)


def ext_config():
    """CSP-Abschnitte für make_track.write_ext_config (Lichtkegel + nächtliches Leuchten)."""
    if LIGHT_POSITIONS and (BUILD / "lamps.kn5").exists():
        lights = _light_sections()
    else:                                          # alter Weg: CSP gruppiert die Eckpunkte der Glas-Netze selbst
        lights = f"""
[LIGHT_SERIES_...]
; Abschnitt MUSS auf _... oder eine Zahl enden, sonst liest CSP ihn nicht
ACTIVE = 1
DESCRIPTION = Straßenlaternen innerorts (lamps.py)
MATERIALS = {MAT_GLOW}
OFFSET = 0, -0.05, 0
CLUSTER_THRESHOLD = 4
{_LIGHT_PARAMS}"""
    return lights + f"""
[MATERIAL_ADJUSTMENT_...]
; Abschnitt MUSS auf _... oder eine Zahl enden, sonst liest CSP ihn nicht
ACTIVE = 1
DESCRIPTION = Leuchtenglas nachts
MATERIALS = {MAT_GLOW}
KEY_0 = ksEmissive
VALUE_0 = 255, 222, 180, 0.06
VALUE_0_OFF = 0, 0, 0
CONDITION = NIGHT_SMOOTH
"""


if __name__ == "__main__":
    build()
