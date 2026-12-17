"""Barockschloss Mannheim als eigenes Modell (schloss_mannheim.kn5).

Im amtlichen Modell ist der Hauptbau (Mittelbau, Ehrenhofflügel, Westflügel) nur ein 20 m hoher Klotz mit Flachdach
(Kachel 460/5481, Körper um 461056.6/5481345.5, 14 200 m²). Hier wird er aus demselben Umriss neu aufgebaut:
  - Wände bis zur Traufe (15,8 m) mit Barockfassade: gelber Putz, rote Sandsteingliederung, Erdgeschoss-Arkaden,
    Beletage mit Dreiecksgiebeln, quadratische Fenster im 2. OG; die Achsen (~4,5 m) werden je Wand eingepasst
  - Schieferdach: ringsum 45° geneigt, 6 m nach innen, oben flach abgeschlossen (Walm-/Mansardform vereinfacht)
Der Ostflügel (Körper um 461189.4/5481275.4) hat im LoD2 echte Dächer; er behält seine Form und bekommt nur die Fassade.
Daten: build/perf/recherche/schloss_mannheim.txt (OSM rel 60105, Fotos; Höhen/Achsmaß geschätzt). Keine Wappen/Monogramme.

    python schloss_mannheim.py     -> build/schloss_mannheim.kn5
"""
import numpy as np

from config import BUILD

TILE_HAUPT, LOD2_HAUPT = (460, 5481), (461056.6, 5481345.5)
TILE_OST, LOD2_OST = (461, 5481), (461189.4, 5481275.4)
FUSS = 97.6
TRAUFE = 15.8                 # m über Fuß
DACH_EIN, DACH_H = 6.0, 6.0   # Dach: so weit nach innen, so hoch
ACHSE = 4.5
PUTZ, STEIN = (230, 204, 152), (160, 98, 90)
LOD_OUT = 3000.0


def lod2_mask(ke, kn, c):
    """LoD2-Gebäude, die dieses Modell ersetzt – Aufruf aus build.add_buildings."""
    m = np.zeros(len(c), bool)
    for tile, (e, n) in ((TILE_HAUPT, LOD2_HAUPT), (TILE_OST, LOD2_OST)):
        if (ke, kn) == tile:
            m |= (np.abs(c[:, 0] - e) < 1.0) & (np.abs(c[:, 1] - n) < 1.0)
    return m


def _tex_barock(W=256, H=1024):
    """Eine Achse (4,5 m) über 15,8 m: Sockel, Rundbogenarkade, Gurtgesims, Beletage mit Dreiecksgiebel, 2. OG, Hauptgesims."""
    r = np.random.default_rng(2)
    mpp = TRAUFE / H
    img = np.empty((H, W, 3), np.float32)
    img[:] = PUTZ
    img += r.normal(0, 3, (H, W, 1))
    yy, xx = np.mgrid[0:H, 0:W]
    z = (H - yy) * mpp                                                    # Höhe über Fuß je Bildzeile
    u = xx / W * ACHSE                                                    # Meter quer
    stein = np.array(STEIN, float)
    glas, rahmen = np.array([58, 68, 80.0]), np.array([242, 242, 236.0])
    # Erdgeschoss: Pfeiler aus roten Quadern, Bogenöffnung 2,8 m, Kämpfer 3,6 m, Scheitel 5,0 m
    mitte = ACHSE / 2
    pfeiler = (z < 3.6) & (np.abs(u - mitte) > 1.4)
    img[pfeiler] = stein
    fugen = pfeiler & ((np.mod(z, 0.45) < 0.035))
    img[fugen] = stein * 0.75
    bogen_a = ((u - mitte) / 1.75) ** 2 + ((z - 3.6) / 1.75) ** 2 <= 1
    bogen_i = ((u - mitte) / 1.4) ** 2 + ((z - 3.6) / 1.4) ** 2 <= 1
    img[bogen_a & (z >= 3.6)] = stein                                     # Archivolte
    offen = ((z < 3.6) & (np.abs(u - mitte) <= 1.4)) | (bogen_i & (z >= 3.6))
    img[offen] = np.array([52, 46, 44.0])                                 # verschattete Arkade
    tuer = (z < 2.9) & (np.abs(u - mitte) < 0.75)
    img[tuer] = glas * 0.8
    img[tuer & ((np.abs(u - mitte) < 0.03) | (np.abs(z - 2.2) < 0.03))] = rahmen * 0.8
    img[z < 0.5] = stein * 0.85                                           # Sockel
    img[(z >= 5.75) & (z < 6.15)] = stein                                 # Gurtgesims
    img[(z >= 5.7) & (z < 5.75)] = stein * 0.7

    def fenster(z0, z1, b, giebel):
        a = (z >= z0 - 0.22) & (z < z1 + 0.22) & (np.abs(u - mitte) < b / 2 + 0.22)
        i = (z >= z0) & (z < z1) & (np.abs(u - mitte) < b / 2)
        img[a] = stein
        img[i] = glas * (0.85 + 0.3 * (z[i] - z0) / (z1 - z0))[:, None]
        spr = i & ((np.abs(u - mitte) < 0.035) | (np.abs(np.mod(z - z0, (z1 - z0) / (3 if z1 - z0 > 2 else 2))) < 0.03))
        img[spr] = rahmen
        if giebel:
            g = (z >= z1 + 0.3) & (z < z1 + 0.3 + (b / 2 + 0.45 - np.abs(u - mitte)) * 0.55) & (np.abs(u - mitte) < b / 2 + 0.45)
            img[g] = stein
            img[(z >= z0 - 1.1) & (z < z0 - 0.22) & (np.abs(u - mitte) < b / 2 + 0.22)] = stein * 0.92      # Brüstung
    fenster(7.3, 10.6, 1.7, True)
    fenster(12.4, 13.9, 1.5, False)
    img[z >= TRAUFE - 0.8] = stein                                        # Hauptgesims
    img[(z >= TRAUFE - 0.85) & (z < TRAUFE - 0.8)] = stein * 0.7
    img[z >= TRAUFE - 0.12] = stein * 0.75
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_stein(S=256):
    """Rote Quaderlisene / kurze Wandstücke, 2 x 2 m."""
    from sandsteinbau import _quader
    return np.clip(_quader(S, S, np.array(STEIN, float), 2.0 / S, 12), 0, 255).astype(np.uint8)


def _umriss(b, i):
    import shapely
    R = b["roofs"][b["roof_bid"] == i]
    fp = shapely.union_all([shapely.Polygon(r[:, :2]).buffer(0.05, join_style="mitre") for r in R]).buffer(-0.05, join_style="mitre")
    if fp.geom_type == "MultiPolygon":
        fp = max(fp.geoms, key=lambda g: g.area)
    return shapely.simplify(fp, 0.25)


def modell():
    import lod2
    import shapely
    from feuerwache import Netz
    from hauptbahnhof import _tris
    from sandsteinbau import haut
    m = Netz()
    # ---------------- Hauptbau: aus dem Umriss neu
    b = lod2.parse(*TILE_HAUPT)
    c = np.asarray(b["centers"])
    i = int(np.flatnonzero(lod2_mask(*TILE_HAUPT, c))[0])
    fp = _umriss(b, i)
    zt = FUSS + TRAUFE
    nachs = nkurz = 0
    for ring in [fp.exterior, *fp.interiors]:
        xy = np.asarray(ring.coords)
        for p, q in zip(xy[:-1], xy[1:]):
            L = float(np.linalg.norm(q - p))
            if L < 0.3:
                continue
            if L < 3.2:                                                   # Versprünge, Kanten: rote Quader
                m.wand("1WALL_schloss", "sm_stein", p, q, FUSS - 0.5, zt, 2.0, 2.0, FUSS)
                nkurz += 1
            else:
                n = max(1, round(L / ACHSE))
                m.wand("1WALL_schloss", "sm_barock", p, q, FUSS, zt, L / n, TRAUFE, FUSS)
                m.wand("1WALL_schloss", "sm_stein", p, q, FUSS - 0.5, FUSS, 2.0, 2.0, FUSS)
                nachs += n
    innen = fp.buffer(-DACH_EIN, join_style="mitre")
    band = fp.difference(innen)
    aussen_rand = fp.boundary
    ndach = 0
    for teil, flach in ((band, False), (innen, True)):
        if teil.is_empty:
            continue
        for tri in shapely.constrained_delaunay_triangles(teil).geoms:
            xy = np.asarray(tri.exterior.coords)[:3]
            if flach:
                zz = np.full(3, zt + DACH_H)
            else:
                zz = np.array([zt if aussen_rand.distance(shapely.Point(*p)) < 0.02 else zt + DACH_H for p in xy])
            P = np.column_stack([xy, zz])
            nrm = np.cross(P[1] - P[0], P[2] - P[0])[:2]
            if flach or np.linalg.norm(nrm) < 1e-6:
                uv = xy / 3.0
            else:
                dd = np.array([-nrm[1], nrm[0]]) / np.linalg.norm(nrm)
                uv = np.column_stack([xy @ dd / 2.0, -zz / 1.0])
            _tris(m, "schloss_dach", "ss_schiefer", [P], [uv])
            ndach += 1
    # ---------------- Ostflügel: LoD2-Form mit Barockfassade
    b2 = lod2.parse(*TILE_OST)
    c2 = np.asarray(b2["centers"])
    j = int(np.flatnonzero(lod2_mask(*TILE_OST, c2))[0])
    W, R = b2["walls"][b2["wall_bid"] == j], b2["roofs"][b2["roof_bid"] == j]
    fuss2 = float(W[:, :, 2].min())
    tr2 = float(np.median(W[:, :, 2].max(1)))
    st = haut(m, "schloss_ost", W, R, fuss2, tr2 - fuss2, "sm_barock", "sm_stein", ACHSE)
    info = dict(umriss_m2=round(fp.area), ringe=1 + len(fp.interiors), achsen=nachs, kurze_waende=nkurz, dachdreiecke=ndach,
                ost=st, ost_fuss=fuss2, ost_traufe=tr2)
    return m, info


def build():
    import textures
    from build import to_ac
    from dds import dds_bc1
    from kn5 import KN5
    from PIL import Image
    from sandsteinbau import _tex_schiefer
    m, info = modell()
    k = KN5("schloss_mannheim")
    bilder = {"sm_barock": _tex_barock, "sm_stein": _tex_stein, "ss_schiefer": _tex_schiefer}
    flach = {"ss_metall": (112, 122, 116)}
    for (name, mat) in m.parts:
        if mat in k._mat_index:
            continue
        k.add_texture(f"{mat}.dds", dds_bc1(Image.fromarray(bilder[mat]())) if mat in bilder else textures.flat_dds(flach[mat]))
        k.add_material(mat, "ksPerPixel", {"ksAmbient": 0.22, "ksDiffuse": 0.55, "ksSpecular": 0.04, "ksSpecularEXP": 30.0,
                                           "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": f"{mat}.dds"})
    ntri = 0
    for (name, mat), (P, T, U, _) in sorted(m.parts.items()):
        P = np.vstack(P)
        k.add_mesh(name, to_ac(P[:, 0], P[:, 1], P[:, 2]), np.vstack(T), mat, uv=np.vstack(U).astype(np.float32),
                   lod_out=LOD_OUT, cast_shadows=True)
        ntri += len(np.vstack(T))
    out = BUILD / "schloss_mannheim.kn5"
    k.write(out)
    print(f"Schloss Mannheim: {info}, {ntri} Dreiecke -> {out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    build()
