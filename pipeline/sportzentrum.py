"""Sportzentrum Nord, Heidelberg (sportzentrum.kn5).

Grundlage: OSM (build/sportzentrum/scan.py -> osm.pkl; © OpenStreetMap-Mitwirkende, ODbL) und das amtliche Luftbild.
Die 400-m-Rundbahn fehlt in OSM (dort nur die Sprintgerade 618861677) -> aus dem Luftbild vermessen: Achse = lange
Kante des Rasenplatzes 25769861, Innenkante 37 m, Außenkante 44–45 m, Länge 170,5 m => Normbahn mit 6 Bahnen
(Geraden 84,39 m, Radius 36,5 m, Bahnbreite 1,22 m), Mitte 1,2 m südlich der Rasenmitte.
  - Rundbahn und Sprintgerade: Tartan mit weißen Bahnlinien (in der Textur), befahrbar mit Fahrbahn-Haftung (1ROAD)
  - Südsegment ganz Tartan (Hochsprung, zwei Matten), Nordsegment zwei Anlaufbahnen + Sandgrube
  - Sandgruben und Beachfeld (1SAND), zwei Tartan-Kleinspielfelder, Kunstrasenplatz mit Linien, Linien und Tore
    auf dem Rasenplatz, Fußwege des Geländes als Pflaster (Zufahrt vom Parkplatz zur Bahn)
Hallen bleiben die amtlichen Gebäudekörper des Blocks 475_5474. Keine Schriftzüge, keine Logos.

    python sportzentrum.py     -> build/sportzentrum.kn5 (nach dem Blockbau 475_5474; Höhen aus dem Block-KN5)
"""
import pickle

import numpy as np
import shapely

from config import BUILD

BLOCK = (475, 5474)
OSM = BUILD / "sportzentrum" / "osm.pkl"
GELAENDE, SPRINT, RASEN, KUNSTRASEN = 342043650, 618861677, 25769861, 25769860
KLEIN = (25782861, 25782863)
SAND = (618861670, 618861673, 618861680)
MITTE = np.array([475629.96, 5474896.32])           # Mitte Rasenplatz
ACHSE = np.array([-0.32241, 0.94660])               # lange Platzkante, nach Norden
QUER = np.array([ACHSE[1], -ACHSE[0]])              # nach Osten
S0, T0 = -1.2, -0.3                                 # Bahnmitte gegen die Rasenmitte
GERADE, R_LINIE, BAHN_B, N_BAHN = 84.39, 36.5, 1.22, 6
R_IN, R_AUS = R_LINIE - 0.20, R_LINIE + N_BAHN * BAHN_B + 0.13     # Tartan 36,30 … 43,95 m
TEX_B = R_AUS - R_IN                                # Texturbreite quer = 7,65 m
WEG_B = 2.8
MATTEN = ((475643.75, 5474830.0), (475663.75, 5474835.75))          # Hochsprungmatten im Südsegment (Luftbild)
DZ = 0.04
LOD = 900.0


def st(s, t):
    return MITTE + np.outer(np.atleast_1d(s) + S0, ACHSE) + np.outer(np.atleast_1d(t) + T0, QUER)


def oval(r, schritt=2.0, nb=None):
    """Stadionlinie im Abstand r -> (Punkte xy, Bogenlänge), gegen den Uhrzeigersinn ab Südende der Ostgeraden."""
    h = GERADE / 2
    ng, nb = max(2, int(GERADE / schritt)), nb or max(8, int(np.pi * r / schritt))
    f = np.linspace(0, np.pi, nb + 1)
    s = np.r_[np.linspace(-h, h, ng + 1)[:-1], h + r * np.sin(f[:-1]), np.linspace(h, -h, ng + 1)[:-1], -h - r * np.sin(f[:-1])]
    t = np.r_[np.full(ng, r), r * np.cos(f[:-1]), np.full(ng, -r), -r * np.cos(f[:-1])]
    xy = st(s, t)
    xy = np.vstack([xy, xy[:1]])
    return xy, np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]


def _kasten(s0, s1, t0, t1):
    return shapely.Polygon(st([s0, s1, s1, s0], [t0, t0, t1, t1]))


def daten():
    g = {o["id"]: o for o in pickle.load(open(OSM, "rb")) if not o.get("node")}
    pg = lambda i: shapely.Polygon(g[i]["xy"]).buffer(0)
    gel = pg(GELAENDE)
    innen = shapely.Polygon(oval(R_IN)[0])
    d = dict(gelaende=gel, innen=innen, bahn=shapely.Polygon(oval(R_AUS)[0]).difference(innen), sprint=pg(SPRINT),
             rasen=pg(RASEN), kunstrasen=pg(KUNSTRASEN), klein=[pg(i) for i in KLEIN], sand=[pg(i) for i in SAND])
    d["sued"] = innen.intersection(_kasten(-100, -55.3, -60, 60))
    grube = shapely.Polygon(st([59.5, 59.5, 71.0], [-31.0, -18.0, -19.5])).intersection(innen)
    d["nord"] = shapely.union_all([_kasten(52.3, 56.3, -33.5, 8.0), _kasten(56.3, 90, -15.0, -11.0)]).intersection(innen).difference(grube)
    d["sand"].append(grube)
    wege = [shapely.LineString(o["xy"]) for o in g.values()
            if o["tags"].get("highway") in ("footway", "path") and not o.get("closed") and o["tags"].get("surface") != "grass"]
    belegt = shapely.union_all([d["bahn"], innen, d["sprint"], d["kunstrasen"], *d["klein"], *d["sand"]])
    d["wege"] = shapely.union_all([w.buffer(WEG_B / 2, cap_style="round") for w in wege]).intersection(gel.buffer(3)).difference(belegt)
    return d


def frei_flaeche():
    """Fläche, die build_trees baumfrei hält (Bahn, Segmente, Sprintgerade, Kunstrasen, Kleinspielfelder)."""
    d = daten()
    return shapely.union_all([shapely.Polygon(oval(R_AUS)[0]).buffer(1.5), d["sprint"].buffer(1.5), d["kunstrasen"], *d["klein"]])


def _feld_linien(platz, rand, tor_b=7.32):
    """Linien eines Fußballfelds im kleinsten Rechteck um platz (rand m eingerückt) -> (Linienfläche, Tore [(Mitte, Richtung)])."""
    r = np.asarray(platz.minimum_rotated_rectangle.exterior.coords)[:4]
    if np.linalg.norm(r[1] - r[0]) < np.linalg.norm(r[2] - r[1]):
        r = np.roll(r, -1, axis=0)
    c = r.mean(0)
    el, eq = (r[1] - r[0]), (r[2] - r[1])
    L, B = np.linalg.norm(el) - 2 * rand, np.linalg.norm(eq) - 2 * rand
    el, eq = el / np.linalg.norm(el), eq / np.linalg.norm(eq)
    P = lambda a, b: c + el * a + eq * b
    ln = [[P(-L / 2, -B / 2), P(L / 2, -B / 2), P(L / 2, B / 2), P(-L / 2, B / 2), P(-L / 2, -B / 2)], [P(0, -B / 2), P(0, B / 2)]]
    for sg in (-1, 1):
        for tief, breit in ((16.5, 40.32), (5.5, 18.32)):
            x0, x1 = sg * L / 2, sg * (L / 2 - tief)
            ln.append([P(x0, -breit / 2), P(x1, -breit / 2), P(x1, breit / 2), P(x0, breit / 2)])
    f = [shapely.LineString(l).buffer(0.06, cap_style="flat", join_style="mitre") for l in ln]
    f.append(shapely.Point(c).buffer(9.15 + 0.06, 24).difference(shapely.Point(c).buffer(9.15 - 0.06, 24)))
    return shapely.union_all(f), [(P(sg * L / 2, 0), el * sg, eq, tor_b) for sg in (-1, 1)]


def modell():
    import zoo
    d = daten()
    boden = zoo.Boden(d["gelaende"].buffer(40).bounds, BLOCK)
    m = zoo.Netz()
    # Rundbahn: Ringnetz mit eigener UV (u quer über die Bahnen -> Linien aus der Textur, v längs)
    ringe = [oval(r, nb=72) for r in np.linspace(R_IN, R_AUS, 5)]
    n = len(ringe[0][0])
    for j in range(4):
        (a, _), (b, _), la = ringe[j], ringe[j + 1], ringe[2][1]
        P = np.vstack([a, b])
        z = boden(P) + DZ
        U = np.column_stack([np.r_[np.full(n, j / 4), np.full(n, (j + 1) / 4)], np.r_[la, la] / TEX_B])
        i = np.arange(n - 1)
        m.add("1ROAD_sz_bahn", "sz_bahn", np.column_stack([P, z]), (0, 0, 1.0), U, np.vstack([np.column_stack([i, i + n, i + n + 1]),
                                                                                             np.column_stack([i, i + n + 1, i + 1])]))
    # Sprintgerade: Rechteck aus OSM, gleiche Textur (5 Bahnen)
    r = np.asarray(d["sprint"].minimum_rotated_rectangle.exterior.coords)[:4]
    if np.linalg.norm(r[1] - r[0]) < np.linalg.norm(r[2] - r[1]):
        r = np.roll(r, -1, axis=0)
    L, B = np.linalg.norm(r[1] - r[0]), np.linalg.norm(r[2] - r[1])
    nl, nq = int(L / 2.5), 3
    gl, gq = np.meshgrid(np.linspace(0, 1, nl + 1), np.linspace(0, 1, nq + 1))
    P = r[0] + np.outer(gl.ravel(), r[1] - r[0]) + np.outer(gq.ravel(), r[2] - r[1])
    U = np.column_stack([(0.5 - B / 2 / TEX_B) + gq.ravel() * B / TEX_B, gl.ravel() * L / TEX_B])
    T = [(a, a + 1, a + nl + 2) for q in range(nq) for a in (q * (nl + 1) + np.arange(nl))] + \
        [(a, a + nl + 2, a + nl + 1) for q in range(nq) for a in (q * (nl + 1) + np.arange(nl))]
    m.add("1ROAD_sz_sprint", "sz_bahn", np.column_stack([P, boden(P) + DZ]), (0, 0, 1.0), U, np.array(T))
    sand = shapely.union_all(d["sand"])
    tartan = shapely.union_all([d["sued"], d["nord"]])
    zoo._drape(m, "1ROAD_sz_segment", "sz_tartan", tartan, boden, DZ, 4.0)
    zoo._drape(m, "1ROAD_sz_klein", "sz_hartplatz", shapely.union_all(d["klein"]), boden, DZ, 4.0)
    zoo._drape(m, "1SAND_sz_sand", "sz_sand", sand.difference(d["bahn"]).difference(d["sprint"]), boden, DZ, 4.0)
    zoo._drape(m, "sz_kunstrasen", "sz_kunstrasen", d["kunstrasen"], boden, DZ, 4.0)
    zoo._drape(m, "1ROAD_sz_wege", "sz_weg", d["wege"], boden, DZ + 0.02, 3.0)
    # Linien: Ziellinie am Nordende der Westgeraden, Spielfelder
    ziel = shapely.LineString(st([GERADE / 2] * 2, [-R_AUS + 0.15, -R_IN - 0.05])).buffer(0.05, cap_style="flat")
    tore = []
    for platz, rand, dz in ((d["kunstrasen"], 3.0, DZ + 0.015), (d["rasen"], 1.0, 0.03)):
        lin, t = _feld_linien(platz, rand)
        zoo._drape(m, "sz_linien", "sz_weiss", lin, boden, dz, 1.0, raster=2.0)
        tore += t
    zoo._drape(m, "sz_linien", "sz_weiss", ziel, boden, DZ + 0.012, 1.0, raster=2.0)
    for c, aus, quer, b in tore:                     # Tor: zwei Pfosten, Latte, hintere Stützen
        z = float(boden(c)[0])
        f = zoo.Figur(m, "sz_tore", (*c, z), np.degrees(np.arctan2(aus[1], aus[0])))
        for y in (-b / 2, b / 2):
            f.quader("sz_weiss", (0, y, 1.22), (0.12, 0.12, 2.44))
            f.quader("sz_weiss", (1.5, y, 0.06), (3.0, 0.08, 0.08))
            f.quader("sz_weiss", (0.75, y, 2.05), (1.5, 0.06, 0.06))
        f.quader("sz_weiss", (0, 0, 2.44), (0.12, b + 0.12, 0.12))
        f.quader("sz_weiss", (1.5, 0, 2.02), (0.06, b, 0.06))
    kurs = np.degrees(np.arctan2(QUER[1], QUER[0]))
    for c in MATTEN:
        f = zoo.Figur(m, "sz_matten", (*c, float(boden(c)[0]) + DZ), kurs)
        f.quader("sz_matte", (0, 0, 0.35), (6.0, 4.0, 0.7))
    info = dict(bahn_m2=round(d["bahn"].area), bahn_innen_m=round(float(oval(R_LINIE + 0.3)[1][-1]), 1), sprint_m=round(L),
                tartan_m2=round(tartan.area), sand_m2=round(sand.area), wege_m2=round(d["wege"].area), tore=len(tore))
    return m, info


def _tex_bahn(S=512):
    """Tartan mit weißen Bahnlinien: u quer (TEX_B m), v längs (kachelt)."""
    import zoo
    img = zoo._tex_rausch((138, 58, 46), S, 9, 11, 0.10).astype(np.float32)
    x = (np.arange(S) + 0.5) / S * TEX_B
    for k in range(N_BAHN + 1):
        w = np.clip(1.0 - (np.abs(x - (R_LINIE - R_IN + BAHN_B * k)) - 0.025) / 0.02, 0, 1)
        img = img * (1 - w[None, :, None]) + np.array((232, 230, 224), np.float32) * w[None, :, None]
    return np.clip(img, 0, 255).astype(np.uint8)


def build():
    import textures
    import zoo
    from build import to_ac
    from dds import dds_bc1
    from kn5 import KN5
    from PIL import Image
    m, info = modell()
    k = KN5("sportzentrum")
    bilder = {"sz_bahn": _tex_bahn, "sz_tartan": lambda: zoo._tex_rausch((138, 58, 46), 256, 9, 11, 0.10),
              "sz_hartplatz": lambda: zoo._tex_rausch((112, 58, 50), 256, 9, 12, 0.18),
              "sz_sand": lambda: zoo._tex_rausch((196, 180, 144), 256, 9, 13, 0.12),
              "sz_kunstrasen": lambda: zoo._tex_rausch((44, 92, 50), 256, 7, 14, 0.06),
              "sz_weg": lambda: zoo._tex_rausch((150, 148, 142), 256, 10, 15, 0.12)}
    flach = {"sz_weiss": (236, 236, 230), "sz_matte": (64, 92, 150)}
    for (name, mat) in m.parts:
        if mat in k._mat_index:
            continue
        k.add_texture(f"{mat}.dds", dds_bc1(Image.fromarray(bilder[mat]())) if mat in bilder else textures.flat_dds(flach[mat]))
        k.add_material(mat, "ksPerPixel", {"ksAmbient": 0.36, "ksDiffuse": 0.46, "ksSpecular": 0.03, "ksSpecularEXP": 30.0,
                                           "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": f"{mat}.dds"})
    ntri = 0
    for (name, mat), (P, N, Uv, T, _) in sorted(m.parts.items()):
        P, N = np.vstack(P), np.vstack(N)
        k.add_mesh(f"{name}_{mat}", to_ac(P[:, 0], P[:, 1], P[:, 2]), np.vstack(T), mat, normals=np.column_stack([N[:, 0], N[:, 2], -N[:, 1]]).astype(np.float32),
                   uv=np.vstack(Uv).astype(np.float32), lod_out=LOD, cast_shadows=name in ("sz_tore", "sz_matten"))
        ntri += len(np.vstack(T))
    out = BUILD / "sportzentrum.kn5"
    k.write(out)
    print(f"Sportzentrum Nord: {info}, {ntri} Dreiecke -> {out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    build()
