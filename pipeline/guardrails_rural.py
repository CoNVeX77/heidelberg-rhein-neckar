"""Leitplanken an Landstraßen mit Absturzkante (außerorts) -> build/guardrails.kn5.

Regel: Seite einer Straße bekommt eine Leitplanke, wo das Gelände 3–8 m neben dem Fahrbahnrand mehr als DROP
tiefer liegt als die Fahrbahn (Hang, Damm). Nicht innerorts, nicht an Einmündungen, nicht wo andere Straßen
nahe sind. Kollision: unsichtbare Wand 0–0,8 m (1WALL). Autobahnen macht build_motorway_details.py.

python guardrails_rural.py
"""
from collections import Counter

import numpy as np
import shapely

import collide
import textures
from config import BUILD, DATA
from geo import sample
from kn5 import KN5
from roads import load_roads, road_profile

HW = {"trunk", "primary", "secondary", "tertiary", "unclassified", "trunk_link", "primary_link",
      "secondary_link", "tertiary_link"}
DROP = 2.0           # m Gelände unter Fahrbahn -> Leitplanke
OFF = 0.7            # m Abstand Leitplanke vom Fahrbahnrand
STEP = 2.0
JUNCTION_CLEAR = 12.0
GAP_FILL = 10.0
MIN_RUN = 16.0
H_BEAM = (0.45, 0.75)
POST_EVERY = 4.0
LOD_OUT = 600.0
# fest eingetragene
# Abschnitte, wo die Böschungsregel nichts findet (flaches Gelände). (Weg-ID, Seite −1 = rechts in Wegrichtung,
# Station von, bis). L 531 südlich Dossenheim: Kurvenaußenseite.
EXTRA = [(339557981, -1.0, 60.0, 232.0)]
# Richtungstafeln (Zeichen 625) hinter der Leitplanke: (Weg-ID, Seite, Stationen)
TAFELN = [(339557981, -1.0, (105.0, 140.0, 172.0, 204.0))]


def _tafel_dds():
    """Rot-weiße Richtungstafel, Pfeilspitze nach +u."""
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", (128, 128), (236, 236, 232, 255))
    d = ImageDraw.Draw(im)
    for x0 in (-6,):
        d.polygon([(22 + x0, 6), (62 + x0, 6), (112 + x0, 64), (62 + x0, 122), (22 + x0, 122), (72 + x0, 64)], fill=(196, 28, 30, 255))
    return textures.dds_rgba(np.asarray(im))


def _runs(mask, s):
    out, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j + 1 < len(mask) and mask[j + 1]:
                j += 1
            out.append([i, j])
            i = j + 1
        else:
            i += 1
    merged = []
    for a, b in out:
        if merged and s[a] - s[merged[-1][1]] < GAP_FILL:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if s[b] - s[a] >= MIN_RUN]


def main():
    import bridges
    import chains
    import tunnels
    from build import to_ac
    roads = load_roads()
    bridges.init_ground_ends(roads)
    chains.build(roads, use_cache=True)
    tunnels.init(roads)
    ort = shapely.from_wkb((DATA / "bdlm" / "ortslage.wkb").read_bytes())
    shapely.prepare(ort)
    ends = Counter(n for r in roads for n in (r["nodes"][0], r["nodes"][-1]))
    jxy = np.array([r["xy"][0] for r in roads if ends[r["nodes"][0]] > 2] +
                   [r["xy"][-1] for r in roads if ends[r["nodes"][-1]] > 2])
    from scipy.spatial import cKDTree
    jtree = cKDTree(jxy)
    tree = shapely.STRtree([r["line"] for r in roads])

    k = KN5("guardrails")
    import ost_kante                     # nichts über den Rand der Ost-Erweiterung hinaus
    ost_kante.kappen(k)
    imp = DATA / "import_assets" / "de2"
    if (imp / "guardrail_w.dds").exists():                # W-Profil (DrivEarth-Export)
        k.add_texture("guardrail_steel.dds", (imp / "guardrail_w.dds").read_bytes())
        k.add_texture("guardrail_steel_nm.dds", (imp / "guardrail_w_nm.dds").read_bytes())
        k.add_material("guardrail_steel", "ksPerPixelNM", {"ksAmbient": 0.45, "ksDiffuse": 0.5, "ksSpecular": 0.45,
                                                           "ksSpecularEXP": 40.0, "ksEmissive": (0.0, 0.0, 0.0),
                                                           "ksAlphaRef": 0.0},
                       {"txDiffuse": "guardrail_steel.dds", "txNormal": "guardrail_steel_nm.dds"})
    else:
        k.add_texture("guardrail_steel.dds", textures.flat_dds((176, 180, 182)))
        k.add_material("guardrail_steel", "ksPerPixel", {"ksAmbient": 0.45, "ksDiffuse": 0.5, "ksSpecular": 0.45,
                                                         "ksSpecularEXP": 35.0, "ksEmissive": (0.0, 0.0, 0.0),
                                                         "ksAlphaRef": 0.0}, {"txDiffuse": "guardrail_steel.dds"})
    k.add_material("concrete", "ksPerPixel", {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.0,
                                              "ksSpecularEXP": 1.0, "ksEmissive": (0.0, 0.0, 0.0),
                                              "ksAlphaRef": 0.0}, {"txDiffuse": "guardrail_steel.dds"})
    k.add_texture("richtungstafel.dds", _tafel_dds())
    k.add_material("richtungstafel", "ksPerPixel", {"ksAmbient": 0.5, "ksDiffuse": 0.55, "ksSpecular": 0.05,
                                                    "ksSpecularEXP": 10.0, "ksEmissive": (0.0, 0.0, 0.0),
                                                    "ksAlphaRef": 0.0}, {"txDiffuse": "richtungstafel.dds"})
    total_m, n_runs = 0.0, 0
    wall_runs = []
    for r in roads:
        if r["hw"] not in HW or r["bridge"] or r["tunnel"] or r["len"] < 30:
            continue
        xy0, z0 = road_profile(r)
        st0 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy0, axis=0), axis=1))]
        s = np.arange(0, st0[-1], STEP)
        if len(s) < 4:
            continue
        xy = np.column_stack([np.interp(s, st0, xy0[:, 0]), np.interp(s, st0, xy0[:, 1])])
        z = np.interp(s, st0, z0)
        t = np.gradient(xy, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        nrm = np.column_stack([-t[:, 1], t[:, 0]])
        rural = ~shapely.contains_xy(ort, xy[:, 0], xy[:, 1])
        near_j = jtree.query(xy, distance_upper_bound=JUNCTION_CLEAR)[0] < JUNCTION_CLEAR
        for side in (-1.0, 1.0):
            off = r["w"] / 2 + OFF
            p3 = xy + nrm * side * (r["w"] / 2 + 3.0)
            p8 = xy + nrm * side * (r["w"] / 2 + 8.0)
            g = np.minimum(sample(p3[:, 0], p3[:, 1]), sample(p8[:, 0], p8[:, 1]))
            need = rural & ~near_j & ((z - g) > DROP)
            rail = xy + nrm * side * off
            if need.any():                          # andere Straßen in der Nähe der Leitplanke -> weglassen
                pts = shapely.points(rail[need])
                a, b = tree.query(pts, predicate="dwithin", distance=12.0)
                bad = np.zeros(len(pts), bool)
                for ia, ib in zip(a, b):
                    o = roads[ib]
                    if o["id"] != r["id"] and o["line"].distance(pts[ia]) < o["w"] / 2 + 2.0:
                        bad[ia] = True
                idx = np.where(need)[0]
                need[idx[bad]] = False
            for wid, sd, sa, sb in EXTRA:            # fest eingetragene Abschnitte (nach allen Ausschlussregeln)
                if wid == r["id"] and sd == side:
                    need |= (s >= sa) & (s <= sb)
            for wid, sd, stationen in TAFELN:
                if wid == r["id"] and sd == side:
                    for sp in stationen:
                        c = np.array([np.interp(sp, s, xy[:, 0]), np.interp(sp, s, xy[:, 1])])
                        nn = np.array([np.interp(sp, s, nrm[:, 0]), np.interp(sp, s, nrm[:, 1])])
                        nn /= max(np.linalg.norm(nn), 1e-9)
                        zc = float(np.interp(sp, s, z))
                        c = c + nn * side * (off + 0.9)
                        a, b2 = c - nn * 0.25, c + nn * 0.25          # u = 0 außen … u = 1 innen (Kurvenrichtung)
                        V = np.array([(*a, zc + 1.45), (*b2, zc + 1.45), (*b2, zc + 0.95), (*a, zc + 0.95)])
                        T = np.array([(0, 1, 2), (0, 2, 3), (2, 1, 0), (3, 2, 0)])
                        uv = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], np.float32)
                        k.add_mesh("richtungstafel", to_ac(V[:, 0], V[:, 1], V[:, 2]), T, "richtungstafel", uv=uv,
                                   lod_out=LOD_OUT, cast_shadows=False, group="richtungstafel")
                        tt = np.array([nn[1], -nn[0]])                # Pfosten 5 x 5 cm
                        Q = []
                        for zq in (zc - 0.3, zc + 0.95):
                            for (u, v) in ((-0.025, -0.025), (0.025, -0.025), (0.025, 0.025), (-0.025, 0.025)):
                                Q.append((*(c + tt * (u + 0.04) + nn * v), zq))
                        Q = np.array(Q)
                        F = np.array([[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
                        k.add_mesh("richtungstafel_pfosten", to_ac(Q[:, 0], Q[:, 1], Q[:, 2]), np.vstack([F, F[:, ::-1]]),
                                   "guardrail_steel", lod_out=350.0, cast_shadows=False, group="guardrail_posts")
            for i0, i1 in _runs(need, s):
                P = rail[i0:i1 + 1]
                zz = z[i0:i1 + 1]
                lo = np.column_stack([P, zz + H_BEAM[0]])
                hi = np.column_stack([P, zz + H_BEAM[1]])
                n = len(P)
                V = np.vstack([lo, hi])
                T = np.array([(i, i + 1, n + i + 1) for i in range(n - 1)] + [(i, n + i + 1, n + i) for i in range(n - 1)])
                T = np.vstack([T, T[:, ::-1]])           # Profilband beidseitig
                Pa = to_ac(V[:, 0], V[:, 1], V[:, 2])
                uv = np.column_stack([np.r_[s[i0:i1 + 1], s[i0:i1 + 1]] / 4.0, np.r_[np.zeros(n), np.ones(n)]])
                k.add_mesh("guardrail", Pa, T, "guardrail_steel", uv=uv.astype(np.float32), lod_out=LOD_OUT,
                           cast_shadows=False, group="guardrail_beam")
                # Pfosten
                posts = []
                for sp in np.arange(s[i0], s[i1] + 0.01, POST_EVERY):
                    c = np.array([np.interp(sp, s, rail[:, 0]), np.interp(sp, s, rail[:, 1])])
                    zc = float(np.interp(sp, s, z))
                    tt = np.array([np.interp(sp, s, t[:, 0]), np.interp(sp, s, t[:, 1])])
                    nn = np.array([-tt[1], tt[0]]) * side
                    for (u, v) in ((-0.05, 0.08), (0.05, 0.08), (0.05, 0.18), (-0.05, 0.18)):
                        posts.append((*(c + tt * u + nn * v), zc - 0.4))
                    for (u, v) in ((-0.05, 0.08), (0.05, 0.08), (0.05, 0.18), (-0.05, 0.18)):
                        posts.append((*(c + tt * u + nn * v), zc + H_BEAM[1] - 0.05))
                if posts:
                    Q = np.array(posts).reshape(-1, 8, 3)
                    faces = np.array([[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
                    TT = (np.arange(len(Q))[:, None, None] * 8 + faces[None]).reshape(-1, 3)
                    TT = np.vstack([TT, TT[:, ::-1]])
                    QQ = Q.reshape(-1, 3)
                    k.add_mesh("guardrail_posts", to_ac(QQ[:, 0], QQ[:, 1], QQ[:, 2]), TT, "guardrail_steel",
                               lod_out=350.0, cast_shadows=False, group="guardrail_posts")
                # Kollision: geschlossener Wandkörper (collide.py), nicht mehr dünn/doppelseitig
                wall_runs.append(to_ac(P[:, 0], P[:, 1], zz))
                total_m += s[i1] - s[i0]
                n_runs += 1
    n_walls = collide.add_walls(k, "1WALL_guardrail", wall_runs, "concrete")
    out = BUILD / "guardrails.kn5"
    k.write(out)
    msg = f"{n_runs} Leitplankenabschnitte, {total_m / 1000:.1f} km -> {out} ({out.stat().st_size / 1e6:.1f} MB)"
    print(msg)
    return msg


if __name__ == "__main__":
    main()
