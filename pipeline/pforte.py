"""Pforte Kirschnerstraße und Schranken im Neuenheimer Feld (pforte.kn5).
Der Kasten ist der amtliche Gebäudekörper der Pforte (OSM 118838477, building=guardhouse, 4,0 x 3,1 m) auf der Insel
zwischen Einfahrt (Weg 24272223) und Ausfahrt (25240443) der Kirschnerstraße.
  - Gebäudekörper entfällt (lod2_mask), dafür ein Pförtnerhäuschen: Sockel, umlaufendes Fensterband, Flachdach mit
    Überstand, auf einem Inselsockel; Kollision als 1WALL.
  - Beide Fahrspuren auf 3,5 m (roads.WIDTH_FIX), damit die Insel frei bleibt.
  - An allen Schranken (OSM barrier=lift_gate) auf gebauten Straßen des Campus: Antriebssäule am rechten Rand und
    rot-weißer Schrankenbaum, GEÖFFNET (hochgestellt, keine Kollision) – die Durchfahrt bleibt frei.
Keine Schriftzüge, keine Logos.

    python pforte.py     -> build/pforte.kn5 (nach dem Blockbau 475_5472 / 475_5474)
"""
import pickle

import numpy as np
import shapely

from config import BUILD

OSM = BUILD / "inf" / "osm.pkl"
HAUS, CAMPUS = 118838477, 26946230
MITTE = (476433.5, 5473495.3)
TILE = (476, 5473)
SPUREN = {24272223: 3.5, 25240443: 3.5, 572930188: 3.5}
BLOECKE = ((475, 5472), (475, 5474))
H_SOCKEL, H_GLAS, H_HAUS = 0.95, 2.15, 2.65
LOD = 700.0


def lod2_mask(ke, kn, c):
    """Amtlicher Körper der Pforte – Aufruf aus build.add_buildings."""
    c = np.asarray(c, float)
    if (ke, kn) != TILE or len(c) == 0:
        return np.zeros(len(c), bool)
    return np.hypot(c[:, 0] - MITTE[0], c[:, 1] - MITTE[1]) < 4.0


def schranken():
    """[(Knoten xy, Fahrtrichtung, Fahrbahnbreite)] – lift_gate-Knoten auf gebauten Straßen im Campus."""
    from roads import load_roads, road_width
    g = pickle.load(open(OSM, "rb"))
    campus = shapely.Polygon(next(o for o in g if o["id"] == CAMPUS and not o.get("node"))["xy"]).buffer(20)
    R = [r for r in load_roads() if not r.get("bridge") and not r.get("tunnel")]
    lines = [shapely.LineString(r["xy"]) for r in R]
    tree = shapely.STRtree(lines)
    out = []
    for o in g:
        if not o.get("node") or o["tags"].get("barrier") != "lift_gate":
            continue
        p = shapely.Point(o["xy"][0])
        if not campus.contains(p):
            continue
        i = tree.nearest(p)
        if lines[i].distance(p) > 0.6:
            continue
        s = lines[i].project(p)
        a, b = lines[i].interpolate(max(0, s - 1.0)), lines[i].interpolate(min(lines[i].length, s + 1.0))
        d = np.array([b.x - a.x, b.y - a.y])
        out.append((np.array(o["xy"][0], float), d / np.linalg.norm(d), float(road_width(R[i]))))
    return out


def _kasten(m, name, mat, c, ax, tw=1.0):
    """Quader mit Mitte c und drei Halbachsen-Vektoren ax (3x3) -> sechs Flächen."""
    c, ax = np.asarray(c, float), np.asarray(ax, float)
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        for sg in (-1, 1):
            e = [c + sg * ax[i] + u * ax[j] + v * ax[k] for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            lj, lk = 2 * np.linalg.norm(ax[j]), 2 * np.linalg.norm(ax[k])
            m.add(name, mat, e, sg * ax[i] / np.linalg.norm(ax[i]), [(0, 0), (lj / tw, 0), (lj / tw, lk / tw), (0, lk / tw)],
                  [[0, 1, 2], [0, 2, 3]])


def modell():
    import teleports
    import geo
    import zoo
    g = pickle.load(open(OSM, "rb"))
    haus = np.asarray(next(o for o in g if o["id"] == HAUS and not o.get("node"))["xy"], float)[:4]
    c = haus.mean(0)
    el, eq = haus[1] - haus[0], haus[2] - haus[1]
    if np.linalg.norm(el) < np.linalg.norm(eq):
        el, eq = eq, el
    L, B = np.linalg.norm(el), np.linalg.norm(eq)
    el, eq = el / L, eq / B
    boden = zoo.Boden((c[0] - 30, c[1] - 30, c[0] + 30, c[1] + 30), BLOECKE[0])
    z0 = float(boden(c)[0])
    X, Y, Z = np.array([*el, 0.0]), np.array([*eq, 0.0]), np.array([0, 0, 1.0])
    o = np.array([*c, z0])
    m = zoo.Netz()
    K = lambda mat, mitte, halb, tw=1.0: _kasten(m, "pforte_haus", mat, o + mitte[0] * X + mitte[1] * Y + mitte[2] * Z,
                                                 [halb[0] * X, halb[1] * Y, halb[2] * Z], tw)
    K("pf_bord", (0, 0, 0.0), (L / 2 + 1.2, B / 2 + 0.6, 0.16))                       # Inselsockel
    K("pf_wand", (0, 0, H_SOCKEL / 2 + 0.08), (L / 2, B / 2, H_SOCKEL / 2 + 0.08))
    K("pf_glas", (0, 0, (H_SOCKEL + H_GLAS) / 2), (L / 2 - 0.04, B / 2 - 0.04, (H_GLAS - H_SOCKEL) / 2))
    for sx in (-1, 1):                                                               # Eckpfosten + Türrahmen
        for sy in (-1, 1):
            K("pf_wand", (sx * (L / 2 - 0.06), sy * (B / 2 - 0.06), (H_SOCKEL + H_GLAS) / 2), (0.07, 0.07, (H_GLAS - H_SOCKEL) / 2))
    K("pf_wand", (0, 0, (H_GLAS + H_HAUS) / 2), (L / 2, B / 2, (H_HAUS - H_GLAS) / 2))
    K("pf_dach", (0, 0, H_HAUS + 0.07), (L / 2 + 0.45, B / 2 + 0.45, 0.07))
    K("pf_wand", (L / 2 - 0.9, -B / 2 - 0.01, 1.05), (0.45, 0.02, 1.05))              # Tür an der Längsseite
    ring = np.array([c + sx * el * L / 2 + sy * eq * B / 2 for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))])
    wand = np.column_stack([ring, np.full(len(ring), z0)])
    # Schranken
    ns = 0
    for p, d, w in schranken():
        h = teleports.surface_height(p, float(geo.sample(np.array([p[0]]), np.array([p[1]]))[0]))
        if h is None:
            continue
        re = np.array([d[1], -d[0]])                                                 # rechts der Fahrtrichtung
        fuss = np.array([*(p + re * (w / 2 + 0.45)), h])
        Q, D = np.array([*(-re), 0.0]), np.array([*d, 0.0])                          # Q zeigt von der Säule über die Fahrbahn
        _kasten(m, "pforte_schranken", "pf_saeule", fuss + Z * 0.55, [0.16 * Q, 0.2 * D, 0.55 * Z])
        la = min(w, 5.0)
        wk = np.radians(80.0)
        A = np.cos(wk) * Q + np.sin(wk) * Z                                          # Baumrichtung (geöffnet)
        N = np.cross(A, D)
        _kasten(m, "pforte_schranken", "pf_baum", fuss + Z * 0.95 + A * (la / 2 - 0.3), [A * la / 2, D * 0.04, N * 0.06], tw=0.8)
        ns += 1
    return m, wand, dict(haus=f"{L:.1f}x{B:.1f} m, Fuß {z0:.2f} m", schranken=ns)


def build():
    import collide
    import textures
    import zoo
    from build import to_ac
    from dds import dds_bc1
    from kn5 import KN5
    from PIL import Image
    m, wand, info = modell()
    k = KN5("pforte")
    flach = {"pf_wand": (214, 216, 214), "pf_glas": (46, 62, 78), "pf_dach": (70, 72, 76), "pf_bord": (168, 166, 160), "pf_saeule": (224, 150, 40)}
    for (name, mat) in m.parts:
        if mat in k._mat_index:
            continue
        k.add_texture(f"{mat}.dds", dds_bc1(Image.fromarray(zoo._tex_streifen((224, 224, 220), (196, 36, 32)))) if mat == "pf_baum"
                      else textures.flat_dds(flach[mat]))
        k.add_material(mat, "ksPerPixel", {"ksAmbient": 0.38, "ksDiffuse": 0.46, "ksSpecular": 0.5 if mat == "pf_glas" else 0.04,
                                           "ksSpecularEXP": 60.0 if mat == "pf_glas" else 20.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                       {"txDiffuse": f"{mat}.dds"})
    ntri = 0
    for (name, mat), (P, N, Uv, T, _) in sorted(m.parts.items()):
        P, N = np.vstack(P), np.vstack(N)
        k.add_mesh(f"{name}_{mat}", to_ac(P[:, 0], P[:, 1], P[:, 2]), np.vstack(T), mat, normals=np.column_stack([N[:, 0], N[:, 2], -N[:, 1]]).astype(np.float32),
                   uv=np.vstack(Uv).astype(np.float32), lod_out=LOD, cast_shadows=True)
        ntri += len(np.vstack(T))
    nw = collide.add_walls(k, "1WALL_pforte", [to_ac(wand[:, 0], wand[:, 1], wand[:, 2])], "pf_wand", thick=0.3, lo=-0.2, hi=H_HAUS)
    out = BUILD / "pforte.kn5"
    k.write(out)
    print(f"Pforte: {info}, {ntri} Dreiecke, {nw} Kollisionskörper -> {out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    build()
