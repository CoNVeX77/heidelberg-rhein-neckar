"""SAP Arena Mannheim als eigenes Modell (sap_arena.kn5).
Ohne Logos, Schriftzüge und Eingangsbuchstaben.

Grundlage ist der amtliche Körper (Kachel 464/5479, Mitte 465054.3/5479133.5): Arena-Kasten und Trainingshallen.
  - Arena: Wände aus dem LoD2-Umriss neu – unten Foyerverglasung (0–11 m), darüber helles Paneelband mit einer Reihe
    quadratischer Fenster (11–16 m), zurückliegendes dunkelblaues Glasband (16–19 m)
  - Dach von Hand: ovale Linse („Ufo“), 134 x 104 m, dunkle Untersicht, runder silberner Rand (21,5–24,5 m),
    flach gewölbte Oberseite bis 29,5 m, mittig der Technikaufbau bis 33 m
  - Trainingshallen und Mittelriegel: LoD2-Form mit dunkelblauen Metallkassetten
Maße: Gesamthöhe 33 m und Grundriss belegt (Structurae, OSM), alles andere aus Fotos geschätzt
(build/perf/recherche/sap_arena.txt).

    python sap_arena.py     -> build/sap_arena.kn5
"""
import numpy as np

from config import BUILD

TILE, LOD2 = (464, 5479), (465054.3, 5479133.5)
FUSS = 95.0
Z_FOYER, Z_BAND, Z_KASTEN = 11.0, 16.0, 19.0
DACH_A, DACH_B = 67.0, 52.0              # Halbachsen der Dachlinse
Z_UNTEN, Z_RAND0, Z_RAND1, Z_SCHEITEL, Z_AUFBAU = 19.0, 21.5, 24.5, 29.5, 33.0
LOD_OUT = 6000.0


def lod2_mask(ke, kn, c):
    """LoD2-Körper der Arena (wird durch dieses Modell ersetzt) – Aufruf aus build.add_buildings."""
    if (ke, kn) != TILE:
        return np.zeros(len(c), bool)
    return (np.abs(c[:, 0] - LOD2[0]) < 1.0) & (np.abs(c[:, 1] - LOD2[1]) < 1.0)


def _tex_foyer(S=512):
    """Pfosten-Riegel-Verglasung: 6 m breit (4 Scheiben), 11 m hoch."""
    r = np.random.default_rng(31)
    img = np.empty((S, S, 3), np.float32)
    img[:] = np.array([84, 108, 124]) * np.linspace(1.15, 0.78, S)[:, None, None]
    for x in np.linspace(0, S, 4, endpoint=False).astype(int):
        img[:, max(0, x - 3):x + 3] = (150, 154, 158)
    for y in np.linspace(0, S, 7, endpoint=False).astype(int):
        img[max(0, y - 2):y + 3] = (150, 154, 158)
    img[int(S * 0.5) - 6:int(S * 0.5) + 6] = (205, 207, 208)             # Deckenkante zwischen den zwei Geschossen
    img[S - 14:] = (120, 122, 124)
    img += r.normal(0, 2.5, (S, S, 1))
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_paneel(S=256):
    """Helles Metallpaneelband: 4 m breit, 5 m hoch, ein quadratisches Fenster (1,5 m)."""
    r = np.random.default_rng(32)
    img = np.empty((S, S, 3), np.float32)
    img[:] = (226, 228, 228)
    img[:, ::S // 4] *= 0.9
    img[::S // 5] *= 0.9
    a, b = int(S * (2.0 - 0.75) / 4), int(S * (2.0 + 0.75) / 4)
    ya, yb = int(S * (1 - 3.3 / 5)), int(S * (1 - 1.8 / 5))
    img[ya - 3:yb + 3, a - 3:b + 3] = (140, 144, 148)
    img[ya:yb, a:b] = (52, 66, 84)
    img += r.normal(0, 2.5, (S, S, 1))
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_blau(S=256):
    """Dunkelblaue Metallkassetten der Trainingshallen, 4 x 4 m."""
    r = np.random.default_rng(33)
    img = np.empty((S, S, 3), np.float32)
    img[:] = (38, 58, 112)
    for i in range(4):
        for j in range(4):
            img[i * S // 4:(i + 1) * S // 4, j * S // 4:(j + 1) * S // 4] *= r.uniform(0.93, 1.06)
    img[:, ::S // 4] *= 0.7
    img[::S // 4] *= 0.7
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_dach(S=256):
    """Silbergraues Stehfalzdach."""
    r = np.random.default_rng(34)
    img = np.empty((S, S, 3), np.float32)
    img[:] = (214, 216, 218)
    img *= r.uniform(0.96, 1.03, (1, S, 1))
    img[:, ::16] *= 0.86
    return np.clip(img, 0, 255).astype(np.uint8)


def modell():
    import lod2
    import shapely
    from feuerwache import Netz
    from hauptbahnhof import _richtung, _tris
    b = lod2.parse(*TILE)
    c = np.asarray(b["centers"])
    i = int(np.flatnonzero(lod2_mask(*TILE, c))[0])
    W, R = b["walls"][b["wall_bid"] == i], b["roofs"][b["roof_bid"] == i]
    hoch = R[:, :, 2].max(1) > FUSS + 20
    fp = shapely.union_all([shapely.Polygon(r[:, :2]).buffer(0.05, join_style="mitre") for r in R[hoch]]).buffer(-0.05, join_style="mitre")
    if fp.geom_type == "MultiPolygon":
        fp = max(fp.geoms, key=lambda g: g.area)
    fp = shapely.simplify(shapely.Polygon(fp.exterior), 0.5)
    m = Netz()
    z0 = FUSS
    # --- Arena-Kasten
    xy = np.asarray(fp.exterior.coords)
    for p, q in zip(xy[:-1], xy[1:]):
        L = float(np.linalg.norm(q - p))
        if L < 0.3:
            continue
        nf, npan = max(1, round(L / 6.0)), max(1, round(L / 4.0))
        if L < 5.0:                                                       # Eckblöcke / Treppenhäuser: geschlossen, hell
            m.wand("1WALL_sap", "sa_hell", p, q, z0 - 0.5, z0 + Z_KASTEN, 4.0, 4.0, z0)
            continue
        m.wand("1WALL_sap", "sa_foyer", p, q, z0 - 0.5, z0 + Z_FOYER, L / nf, Z_FOYER, z0)
        m.wand("sap_band", "sa_paneel", p, q, z0 + Z_FOYER, z0 + Z_BAND, L / npan, Z_BAND - Z_FOYER, z0 + Z_FOYER)
    innen = fp.buffer(-2.5, join_style="mitre")                           # zurückgesetztes blaues Glasband
    xi = np.asarray(innen.exterior.coords)
    for p, q in zip(xi[:-1], xi[1:]):
        m.wand("sap_band", "sa_blauglas", p, q, z0 + Z_BAND, z0 + Z_KASTEN, 4.0, 4.0)
    for teil in shapely.constrained_delaunay_triangles(innen).geoms:      # Abschluss über dem Glasband (Ecken liegen außerhalb des Ovals)
        t = np.asarray(teil.exterior.coords)[:3]
        _tris(m, "sap_band", "sa_dunkel", [np.column_stack([t, np.full(3, z0 + Z_KASTEN)])], [t / 4.0])
    for teil in shapely.constrained_delaunay_triangles(fp).geoms:         # Deckel auf dem Paneelband
        t = np.asarray(teil.exterior.coords)[:3]
        _tris(m, "sap_band", "sa_dunkel", [np.column_stack([t, np.full(3, z0 + Z_BAND)])], [t / 4.0])
    # --- Dachlinse: Achsen aus dem kleinsten umschließenden Rechteck des Kastens
    rr = np.asarray(fp.minimum_rotated_rectangle.exterior.coords)[:4]
    k1, k2 = rr[1] - rr[0], rr[2] - rr[1]
    lang, quer = (k1, k2) if np.linalg.norm(k1) > np.linalg.norm(k2) else (k2, k1)
    ul, uq = lang / np.linalg.norm(lang), quer / np.linalg.norm(quer)
    mitte = rr.mean(0)
    w = np.linspace(0, 2 * np.pi, 65)

    def ell(s, z):
        return np.column_stack([mitte[0] + ul[0] * np.cos(w) * DACH_A * s + uq[0] * np.sin(w) * DACH_B * s,
                                mitte[1] + ul[1] * np.cos(w) * DACH_A * s + uq[1] * np.sin(w) * DACH_B * s, np.full(len(w), z0 + z)])

    def haut(name, mat, s_a, z_a, s_b, z_b, vr=1.0):
        A, B = ell(s_a, z_a), ell(s_b, z_b)
        for j in range(64):
            m.quad(name, mat, [A[j], A[j + 1], B[j + 1], B[j]], [[j / 2, 0], [(j + 1) / 2, 0], [(j + 1) / 2, -vr], [j / 2, -vr]])

    haut("sap_dach", "sa_dunkel", 0.80, Z_UNTEN, 0.985, Z_RAND0)           # schräge dunkle Untersicht
    for (sa, za), (sb, zb) in zip(((0.985, Z_RAND0), (1.0, 22.2), (1.0, 23.8)), ((1.0, 22.2), (1.0, 23.8), (0.985, Z_RAND1))):
        haut("sap_dach", "sa_rand", sa, za, sb, zb)                        # runder Rand
    stufen = np.linspace(0, np.pi / 2, 9)
    for ta, tb in zip(stufen[:-1], stufen[1:]):                            # Oberseite: flach gewölbt
        haut("sap_dach", "sa_dach", 0.985 * np.cos(ta), Z_RAND1 + (Z_SCHEITEL - Z_RAND1) * np.sin(ta),
             max(0.985 * np.cos(tb), 0.0), Z_RAND1 + (Z_SCHEITEL - Z_RAND1) * np.sin(tb), vr=3.0)
    # Technikaufbau: 40 x 22 m unten, geneigte Seiten
    ecke = lambda a, bq: mitte + ul * a + uq * bq
    unten = [ecke(-20, -11), ecke(20, -11), ecke(20, 11), ecke(-20, 11)]
    oben = [ecke(-17, -8.5), ecke(17, -8.5), ecke(17, 8.5), ecke(-17, 8.5)]
    zu, zo = z0 + Z_SCHEITEL - 1.2, z0 + Z_AUFBAU
    for j in range(4):
        m.quad("sap_dach", "sa_rand", [[*unten[j], zu], [*unten[(j + 1) % 4], zu], [*oben[(j + 1) % 4], zo], [*oben[j], zo]], [[0, 0], [8, 0], [8, -1], [0, -1]])
    m.platte("sap_dach", "sa_dach", oben, zo, 4.0)
    # --- Trainingshallen und Mittelriegel: LoD2-Form, blaue Kassetten; die hohen Arena-Wände entfallen (oben ersetzt)
    nb = 0
    for t in W:
        d = _richtung(t)
        if d is None or t[:, 2].max() > FUSS + 26:
            continue
        mp = shapely.Point(*t[:, :2].mean(0))
        if fp.buffer(-1.0).contains(mp):
            continue
        _tris(m, "1WALL_sap_hallen", "sa_blau", t, np.column_stack([t[:, :2] @ d / 4.0, -(t[:, 2] - FUSS) / 4.0]))
        nb += 1
    for t in R[~hoch]:
        _tris(m, "sap_hallen_dach", "sa_dunkel", t, t[:, :2] / 4.0)
    return m, dict(kasten_m2=round(fp.area), ecken=len(xy) - 1, mitte=mitte.round(1), achse=float(np.degrees(np.arctan2(ul[0], ul[1])) % 180),
                   rechteck=(float(np.linalg.norm(lang)), float(np.linalg.norm(quer))), hallenwaende=nb, hallendaecher=int((~hoch).sum()))


def build():
    import textures
    from build import to_ac
    from dds import dds_bc1
    from kn5 import KN5
    from PIL import Image
    m, info = modell()
    k = KN5("sap_arena")
    bilder = {"sa_foyer": _tex_foyer, "sa_paneel": _tex_paneel, "sa_blau": _tex_blau, "sa_dach": _tex_dach}
    flach = {"sa_hell": (226, 228, 228), "sa_blauglas": (26, 40, 78), "sa_dunkel": (62, 64, 68), "sa_rand": (206, 208, 210)}
    glanz = {"sa_foyer": 0.4, "sa_blauglas": 0.5, "sa_dach": 0.2, "sa_rand": 0.25, "sa_blau": 0.15}
    for (name, mat) in m.parts:
        if mat in k._mat_index:
            continue
        k.add_texture(f"{mat}.dds", dds_bc1(Image.fromarray(bilder[mat]())) if mat in bilder else textures.flat_dds(flach[mat]))
        k.add_material(mat, "ksPerPixel", {"ksAmbient": 0.25, "ksDiffuse": 0.5, "ksSpecular": glanz.get(mat, 0.05), "ksSpecularEXP": 40.0,
                                           "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": f"{mat}.dds"})
    ntri = 0
    for (name, mat), (P, T, U, _) in sorted(m.parts.items()):
        P = np.vstack(P)
        k.add_mesh(name, to_ac(P[:, 0], P[:, 1], P[:, 2]), np.vstack(T), mat, uv=np.vstack(U).astype(np.float32),
                   lod_out=LOD_OUT, cast_shadows=True)
        ntri += len(np.vstack(T))
    out = BUILD / "sap_arena.kn5"
    k.write(out)
    print(f"SAP Arena: {info}, {ntri} Dreiecke -> {out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    build()
