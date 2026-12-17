"""Schlosshof Heidelberg: Sandstein-Kopfsteinpflaster statt Asphaltoptik (schlosshof.kn5).
Der Hof steckt als befestigte Fläche in
data/osm/paved_extra.wkb und wird deshalb im Block 479_5472 als Fahrbahn (1ROAD, Asphalt) gebaut. Darüber liegt jetzt
3 cm höher ein Pflasternetz ohne Kollision (gefahren wird weiter auf der Fahrfläche darunter, Haftung unverändert).
Textur rein prozedural (keine Fotos).

    python schlosshof.py     -> build/schlosshof.kn5 (nach dem Blockbau 479_5472; Höhen aus dem Block-KN5)
"""
import numpy as np
import shapely

from config import BUILD

BLOCK = (479, 5472)
PUNKT = (479365.0, 5473125.0)          # mitten im Hof
DZ = 0.03
TW = 4.0                               # m je Texturkachel (32 Steine -> 12,5 cm)
LOD = 900.0
MAT = "sh_pflaster"


def flaeche():
    g = shapely.from_wkb((BUILD.parent / "data" / "osm" / "paved_extra.wkb").read_bytes())
    p = shapely.Point(PUNKT)
    import landmarks
    fp = shapely.from_wkb((BUILD.parent / "data" / "landmarks" / "schloss_heidelberg_hide.wkb").read_bytes())
    hof = shapely.union_all([[q for q in getattr(g, "geoms", [g]) if q.contains(p)][0], landmarks.innenhof(fp)])
    return max(getattr(hof, "geoms", [hof]), key=lambda q: q.area)       # befestigte Fläche + ganzer Innenhof


def _tex(S=512, n=32):
    import textures
    rng = np.random.default_rng(1609)
    img = np.full((S, S, 3), (122, 100, 88), float)                         # verwitterter roter Sandstein
    img += textures._noise(S, [(1.0, 6), (7, 5), (40, 3)], 93)[..., None]
    c = S // n
    for row in range(n):
        y0 = row * c
        sh = rng.integers(0, c)                                             # Reihen versetzt wie gesetztes Pflaster
        for col in range(-1, n + 1):
            x0 = col * c + sh
            ton = rng.uniform(-14, 14) + np.array([rng.uniform(-6, 6), 0, rng.uniform(-6, 2)])
            img[y0 + 1:y0 + c - 1, max(0, x0 + 1):max(0, min(S, x0 + c - 1))] += ton
            if 0 <= x0 < S:
                img[y0:y0 + c, x0:x0 + 1] *= 0.55
        img[y0:y0 + 1] *= 0.55
    return np.clip(img, 0, 255).astype(np.uint8)


def build():
    import zoo
    from build import to_ac
    from dds import dds_bc1
    from kn5 import KN5
    from PIL import Image
    hof = flaeche()
    boden = zoo.Boden(hof.buffer(5).bounds, BLOCK)
    m = zoo.Netz()
    zoo._drape(m, "schlosshof", MAT, hof, boden, DZ, TW, raster=2.0)
    k = KN5("schlosshof")
    k.add_texture(f"{MAT}.dds", dds_bc1(Image.fromarray(_tex())))
    k.add_material(MAT, "ksPerPixel", {"ksAmbient": 0.38, "ksDiffuse": 0.46, "ksSpecular": 0.04, "ksSpecularEXP": 25.0,
                                       "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": f"{MAT}.dds"})
    ntri = 0
    for (name, mat), (P, N, Uv, T, _) in sorted(m.parts.items()):
        P, N = np.vstack(P), np.vstack(N)
        k.add_mesh(f"{name}_{mat}", to_ac(P[:, 0], P[:, 1], P[:, 2]), np.vstack(T), mat,
                   normals=np.column_stack([N[:, 0], N[:, 2], -N[:, 1]]).astype(np.float32),
                   uv=np.vstack(Uv).astype(np.float32), lod_out=LOD, cast_shadows=False)
        ntri += len(np.vstack(T))
    out = BUILD / "schlosshof.kn5"
    k.write(out)
    print(f"Schlosshof: {hof.area:.0f} m², {ntri} Dreiecke -> {out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    build()
