"""Ziegeldächer statt Luftbild auf den Dächern.

Bisher trugen die LoD2-Dächer das senkrecht projizierte Luftbild (unscharf, auf steilen Flächen verzogen, mit
eingebrannten Schatten). Jetzt: je Gebäude die mittlere Luftbildfarbe der Dachflächen messen und die nächste von
wenigen Ziegelfarben wählen; geneigte Flächen bekommen eine Ziegeltextur, die an Traufe und Falllinie ausgerichtet
ist. Flache Flächen (< FLACH_GRAD) können keine Ziegel tragen und bekommen Kies/Bitumen/Gründach in der gemessenen
Helligkeit.

    build.add_buildings ruft flaechen() und material() auf.
    python daecher.py 477 5475     -> Zählung der Farben einer Kachel
"""
from functools import lru_cache

import numpy as np
from PIL import Image

from dds import dds_bc1

FLACH_GRAD = 9.0
KACHEL_M = 1.6            # m je Texturkachel (8 Ziegel breit, 8 Reihen)
FLACH_M = 4.0
# Name -> Farbe der Textur
ZIEGEL = {"rot": (160, 82, 60), "rotbraun": (138, 76, 58), "braun": (100, 70, 58),
          "anthrazit": (70, 72, 78), "grau": (122, 120, 116)}
FLACH = {"kies": (176, 174, 166), "grau": (132, 132, 130), "bitumen": (82, 84, 88), "gruen": (104, 118, 84)}


def _rauschen(S, seed, grob=6):
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1, (S, S))
    b = np.asarray(Image.fromarray(rng.normal(0, 1, (S // grob, S // grob)).astype(np.float32)).resize((S, S), Image.BICUBIC))
    return a * 0.35 + b


def _tex_ziegel(name, S=256):
    rng = np.random.default_rng(sum(map(ord, name)))
    img = np.empty((S, S, 3), np.float32)
    img[:] = ZIEGEL[name]
    n, h = 8, S // 8
    hell = np.ones((S, S), np.float32)
    x = np.arange(S)
    for r in range(n):
        y0 = r * h
        versatz = (h // 2) if r % 2 else 0
        spalte = ((x + versatz) // h) % n
        hell[y0:y0 + h] *= (1 + rng.normal(0, 0.07, n))[spalte][None, :]          # jeder Ziegel etwas anders
        hell[y0:y0 + h] *= (0.93 + 0.10 * np.sin(((x + versatz) % h) / h * np.pi))[None, :]   # leichte Wölbung
        hell[y0:y0 + h] *= np.linspace(0.90, 1.06, h)[:, None]                     # oben im Schatten des Ziegels darüber
        hell[y0:y0 + 3] *= 0.58                                                    # Überdeckungskante
        hell[y0:y0 + h, ((x + versatz) % h) < 1] *= 0.70                           # Stoßfuge
    hell *= 1 + 0.035 * _rauschen(S, 11 + len(name))
    img *= hell[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_flach(name, S=256):
    img = np.empty((S, S, 3), np.float32)
    img[:] = FLACH[name]
    img *= (1 + (0.07 if name in ("kies", "gruen") else 0.035) * _rauschen(S, 77 + len(name), 4))[..., None]
    if name in ("grau", "bitumen"):                                                # Bahnenstöße
        img[::64] *= 0.90
    return np.clip(img, 0, 255).astype(np.uint8)


@lru_cache(None)
def _dds(art, name):
    return dds_bc1(Image.fromarray(_tex_ziegel(name) if art == "ziegel" else _tex_flach(name)))


def material(k, kind):
    """kind = 'ziegel_rot' / 'flach_kies' …; legt Textur und Material an, -> Materialname."""
    art, name = kind.split("_", 1)
    mat = f"dach_{kind}"
    k.add_texture(f"{mat}.dds", _dds(art, name))
    k.add_material(mat, "ksPerPixel", {"ksAmbient": 0.42, "ksDiffuse": 0.45, "ksSpecular": 0.04, "ksSpecularEXP": 12.0,
                                       "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": f"{mat}.dds"})
    return mat


def _ziegelfarbe(rgb):
    r, g, b = rgb
    lum = 0.3 * r + 0.59 * g + 0.11 * b
    rot = (r - b) / max(lum, 1.0)
    if rot > 0.30:
        return "rot" if lum > 95 else "rotbraun"
    if rot > 0.16:
        return "rotbraun" if lum > 85 else "braun"
    if rot > 0.07 and lum < 100:
        return "braun"
    return "anthrazit" if lum < 105 else "grau"


def _flachfarbe(rgb):
    r, g, b = rgb
    lum = 0.3 * r + 0.59 * g + 0.11 * b
    if g > r * 1.06 and g > b * 1.12:
        return "gruen"
    return "kies" if lum > 150 else "grau" if lum > 100 else "bitumen"


def flaechen(Rf, bid, img, e0, n0):
    """Rf (n,3,3) UTM-Dachdreiecke, bid Gebäude je Dreieck, img Luftbild der Kachel (PIL oder None).
    -> (kind je Dreieck als Array von Namen, uv (n*3, 2), gemessene Farbe je Gebäude {bid: rgb})."""
    Rf = np.asarray(Rf, np.float64)
    nrm = np.cross(Rf[:, 1] - Rf[:, 0], Rf[:, 2] - Rf[:, 0])
    fl = np.linalg.norm(nrm, axis=1)
    nrm /= np.maximum(fl, 1e-9)[:, None]
    nrm[nrm[:, 2] < 0] *= -1
    flach = np.degrees(np.arccos(np.clip(nrm[:, 2], -1, 1))) < FLACH_GRAD
    # Luftbildfarbe am Schwerpunkt jedes Dreiecks
    c = Rf.mean(1)
    if img is not None:
        A = np.asarray(img)
        S = A.shape[0]
        px = np.clip(((c[:, 0] - e0) / 1000 * S).astype(int), 0, S - 1)
        py = np.clip(((n0 + 1000 - c[:, 1]) / 1000 * S).astype(int), 0, S - 1)
        farbe = A[py, px, :3].astype(np.float64)
    else:
        farbe = np.tile(np.array([150.0, 95.0, 80.0]), (len(Rf), 1))
    kind = np.empty(len(Rf), dtype="U16")
    gemessen = {}
    for g in np.unique(bid):
        s = bid == g
        for teil, wahl, art in ((s & ~flach, _ziegelfarbe, "ziegel"), (s & flach, _flachfarbe, "flach")):
            if not teil.any():
                continue
            w = fl[teil]
            rgb = (farbe[teil] * w[:, None]).sum(0) / max(w.sum(), 1e-9)
            kind[teil] = f"{art}_{wahl(rgb)}"
            if art == "ziegel":
                gemessen[int(g)] = rgb
    # Texturkoordinaten: geneigt -> u entlang der Traufe, v entlang der Falllinie; flach -> Lageplan
    ab = np.stack([nrm[:, 0] * nrm[:, 2], nrm[:, 1] * nrm[:, 2], -(nrm[:, 0] ** 2 + nrm[:, 1] ** 2)], 1)
    ab /= np.maximum(np.linalg.norm(ab, axis=1), 1e-9)[:, None]
    tr = np.cross(nrm, ab)
    p = Rf - np.array([e0, n0, Rf[:, :, 2].min() if len(Rf) else 0.0])
    u = np.einsum("nij,nj->ni", p, tr) / KACHEL_M
    v = np.einsum("nij,nj->ni", p, ab) / KACHEL_M
    u[flach] = p[flach][:, :, 0] / FLACH_M
    v[flach] = p[flach][:, :, 1] / FLACH_M
    return kind, np.stack([u.ravel(), v.ravel()], 1).astype(np.float32), gemessen


if __name__ == "__main__":
    import sys
    from collections import Counter
    import lod2, build
    ke, kn = int(sys.argv[1]), int(sys.argv[2])
    b = lod2.parse(ke, kn)
    kind, uv, gem = flaechen(b["roofs"], b["roof_bid"], build._dop_image(ke, kn), ke * 1000, kn * 1000)
    fl = np.linalg.norm(np.cross(b["roofs"][:, 1] - b["roofs"][:, 0], b["roofs"][:, 2] - b["roofs"][:, 0]), axis=1) / 2
    cnt = Counter()
    for kd, a in zip(kind, fl):
        cnt[kd] += a
    ges = sum(cnt.values())
    print(f"Kachel {ke}_{kn}: {len(gem)} Gebäude mit Ziegeldach, Dachfläche {ges:.0f} m²")
    for kd, a in cnt.most_common():
        print(f"  {kd:18s} {a / ges * 100:5.1f} %")
