"""EINE Neckar-Wasserfläche für die Karte mit Ost-Stufe 1 -> build/neckar_water.kn5.

- Altgebiet (Zellen E < 495): die Meshes der gesicherten Datei build/install_backups/vor_ost_stufe1/build/neckar_water.kn5
  werden Byte für Byte übernommen (gleiche Knoten) -> dort unverändert.
- Ost (E 495–507 / N 5470–5484): wie ost_neckar_water.py (Achse + OSM-Flächen aus build/ost/wdata), aber mit
  SPIEGELSTUFEN: Jeder Eckpunkt bekommt die Höhe des Blockwassers darunter (water_*-Meshes der Ost-Blöcke in
  build/kn5) + UEBER m; ohne Blockwasser darunter die des nächsten Eckpunkts mit Blockwasser (bis 60 m), sonst bleibt
  die DGM-Höhe. Damit folgt die Fläche an den Wehren Rockenau und Guttenbach der Stufe des Blockwassers statt einer
  schrägen Rampe (die Achse ist an den Wehren in kurze Parallelstücke zerlegt, das DGM dort unruhig).
Daten: LGL BW (dl-de/by-2-0), (c) OpenStreetMap-Mitwirkende (ODbL)

python neckar_water_gesamt.py
"""
import os

import numpy as np
import shapely

import build_neckar_water as BNW
from config import BUILD, OST_BLOCKS
from kn5 import KN5
from kn5_read import read

ALT = BUILD / "install_backups" / "vor_ost_stufe1" / "build" / "neckar_water.kn5"
WD = BUILD / "ost" / "wdata"
WB = BUILD / "ost" / "wbuild"
E0, E1 = min(e for e, _ in OST_BLOCKS), max(e for e, _ in OST_BLOCKS) + 2
N0, N1 = min(n for _, n in OST_BLOCKS), max(n for _, n in OST_BLOCKS) + 2
UEBER = 0.15        # m über dem Blockwasser (alte Überlagerung lag im Mittel 0,1–0,3 m darüber)


def _blockwasser():
    from config import ORIGIN_E, ORIGIN_N
    T = []
    for e, n in OST_BLOCKS:
        f = BUILD / "kn5" / f"block_{e}_{n}.kn5"
        for m in read(f)[2]:
            if m["name"].startswith("water_"):
                v = np.asarray(m["v"])
                P = np.column_stack([v[:, 0] + ORIGIN_E, ORIGIN_N - v[:, 2], v[:, 1] + 100.0])
                T.append(P[np.asarray(m["i"]).reshape(-1, 3).astype(int)])
    T = np.vstack(T)
    a = T[:, 1, :2] - T[:, 0, :2]
    b = T[:, 2, :2] - T[:, 0, :2]
    return T[np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 0.02]


def _z_unter(T, pts):
    from scipy.spatial import cKDTree
    cen = T[:, :, :2].mean(1)
    rad = np.max(np.linalg.norm(T[:, :, :2] - cen[:, None], axis=2), axis=1)
    tree = cKDTree(cen)
    R = float(rad.max())
    z = np.full(len(pts), np.nan)
    for j, p in enumerate(pts):
        for k in tree.query_ball_point(p, R):
            if np.hypot(*(p - cen[k])) > rad[k] + 1e-6:
                continue
            A, B, C = T[k, 0], T[k, 1], T[k, 2]
            v0, v1, v2 = C[:2] - A[:2], B[:2] - A[:2], p - A[:2]
            d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
            d20, d21 = v2 @ v0, v2 @ v1
            den = d00 * d11 - d01 * d01
            u = (d11 * d20 - d01 * d21) / den
            w = (d00 * d21 - d01 * d20) / den
            if u >= -1e-6 and w >= -1e-6 and u + w <= 1 + 1e-6:
                z[j] = A[2] * (1 - u - w) + C[2] * u + B[2] * w
                break
    return z


def stufen(mesh_o):
    """Ost-Eckpunkte auf Blockwasser + UEBER setzen (siehe Kopf). -> Statistik"""
    from config import ORIGIN_E, ORIGIN_N
    from scipy.spatial import cKDTree
    T = _blockwasser()
    stat = dict(eckpunkte=0, blockwasser=0, nachbar=0, dgm=0, max_aenderung=0.0)
    for m in mesh_o:
        v = np.array(m["v"], np.float32)
        pts = np.column_stack([v[:, 0] + ORIGIN_E, ORIGIN_N - v[:, 2]])
        z = _z_unter(T, pts)
        ok = np.isfinite(z)
        neu = v[:, 1].astype(np.float64).copy()
        neu[ok] = z[ok] + UEBER - 100.0
        if ok.any() and (~ok).any():
            d, i = cKDTree(pts[ok]).query(pts[~ok])
            near = d <= 60.0
            idx = np.where(~ok)[0]
            neu[idx[near]] = z[ok][i[near]] + UEBER - 100.0
            stat["nachbar"] += int(near.sum())
            stat["dgm"] += int((~near).sum())
        elif not ok.any():
            stat["dgm"] += len(v)
        stat["eckpunkte"] += len(v)
        stat["blockwasser"] += int(ok.sum())
        stat["max_aenderung"] = max(stat["max_aenderung"], float(np.max(np.abs(neu - v[:, 1]))))
        v[:, 1] = neu.astype(np.float32)
        m["v"] = v
    return stat


def main():
    # 1) Ost-Teil mit Spiegelstufen
    WB.mkdir(parents=True, exist_ok=True)
    BNW.E_MIN, BNW.E_MAX, BNW.N_MIN, BNW.N_MAX = E0, E1, N0, N1
    BNW.REGION = shapely.box(E0 * 1000, N0 * 1000, E1 * 1000, N1 * 1000)
    BNW.DATA, BNW.BUILD = WD, WB
    BNW.main()
    ost = WB / "neckar_water.kn5"
    # 2) zusammenführen: alte Knoten unverändert + Ost-Knoten
    tex_a, mats_a, mesh_a, _ = read(ALT)
    tex_o, mats_o, mesh_o, _ = read(ost)
    print("Spiegelstufen:", stufen(mesh_o))
    assert [m["name"] for m in mats_a] == ["water"] and [m["name"] for m in mats_o] == ["water"]
    k = KN5("neckar_water")
    for n, b in tex_a:
        k.add_texture(n, b)
    k.add_material("water", "ksPerPixel", {"ksAmbient": .45, "ksDiffuse": .45, "ksSpecular": .08,
                                           "ksSpecularEXP": 20., "ksEmissive": (0., 0., 0.), "ksAlphaRef": 0.},
                   {"txDiffuse": "neckar_water.dds"})
    alt_namen = set()
    for src, tag in ((mesh_a, "alt"), (mesh_o, "ost")):
        for m in src:
            if tag == "ost" and int(m["name"].split("_")[1]) < 495:
                continue                      # Ost-Datei hat nur E >= 495; Sicherheit
            if tag == "alt":
                alt_namen.add(m["name"])
            elif m["name"] in alt_namen:
                raise SystemExit(f"Namenskonflikt {m['name']}")
            v = np.asarray(m["v"], np.float32)
            k.nodes.append(KN5._mesh_bytes(m["name"], v[:, 0:3], v[:, 3:6], v[:, 6:8], v[:, 8:11],
                                           np.asarray(m["i"]).astype(np.int64), 0, m["cast_shadows"], m["visible"],
                                           m["transparent"], 0, m["lod_in"], m["lod_out"], m["renderable"]))
    tmp = BUILD / "neckar_water.kn5.tmp"
    k.write(tmp)
    os.replace(tmp, BUILD / "neckar_water.kn5")
    print(f"-> {BUILD / 'neckar_water.kn5'}: {len(mesh_a)} alte + {len(mesh_o)} Ost-Meshes")


if __name__ == "__main__":
    main()
