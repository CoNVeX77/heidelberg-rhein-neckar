"""EINE Neckar-Wasserfläche Altgebiet + Ost Stufe 1 + Ost Stufe 2 -> build/neckar_water.kn5
. Ausgangspunkt die Sicherung
build/install_backups/vor_ost_stufe2/build/neckar_water.kn5 (= Altgebiet + Stufe 1, neckar_water_gesamt.py):
- Altgebiet (Zellen E < 495): Meshes Byte für Byte übernommen.
- Stufe 1 (E >= 495, N >= 5470): Eckpunkte wie neckar_water_gesamt.stufen() neu auf das Blockwasser darunter (+UEBER) –
  ändert sich nur, wo sich das Blockwasser geändert hat (505_5470, feste Pegel am Wehr Guttenbach, neckar_pegel.py).
- Stufe 2 (E 501–508,75 / N 5460–5470): Fläche wie build/ost2/ost2_neckar_water.py (Achse + amtliche/OSM-Flächen aus
  build/ost2/wdata), Höhe = fester Pegel der Stauhaltung (neckar_pegel.OBEN/UNTEN, geteilt an der Wehrlinie) + UEBER.
  Damit verschwindet der Kolk-Einbruch (124,6 m) und die Stufe an der Naht N 5470 liegt am Wehr.
  Hinweis: Ein Dreieck, das über die Wehrlinie reicht, wird schräg (Eckpunkte teils oben, teils unten).
python neckar_water_gesamt2.py"""
import os

import numpy as np
import shapely

import build_neckar_water as BNW
import neckar_pegel as NP
import neckar_water_gesamt as NWG
from config import BUILD, ORIGIN_E, ORIGIN_N, OST_BLOCKS, OST_STUFE2
from kn5 import KN5
from kn5_read import read

ALT = BUILD / "install_backups" / "vor_ost_stufe2" / "build" / "neckar_water.kn5"
WD = BUILD / "ost2" / "wdata"
WB = BUILD / "ost2" / "wbuild_final"
UEBER = NWG.UEBER


def main():
    # Blockwasser jetzt aus Stufe 1 + Stufe 2 (build/kn5)
    NWG.OST_BLOCKS = list(OST_BLOCKS) + list(OST_STUFE2)
    tex_a, mats_a, mesh_a, _ = read(ALT)
    alt = [m for m in mesh_a if int(m["name"].split("_")[1]) < 495]
    st1 = [m for m in mesh_a if int(m["name"].split("_")[1]) >= 495]
    vor = {m["name"]: np.array(m["v"], np.float32)[:, 1].copy() for m in st1}
    s1 = NWG.stufen(st1)
    # Nur Eckpunkte über neu gebauten Blöcken (build/ost2/final_liste.txt) dürfen sich ändern; sonst alter Wert
    # (stufen() findet bei überlappendem Blockwasser je nach Suchreihenfolge ein anderes Dreieck, z. B. Wehr Neckargerach).
    neu_bl = [tuple(map(int, ln.split())) for ln in open(BUILD / "ost2" / "final_liste.txt") if ln.strip()]
    zurueck = festpegel = 0
    for m in st1:
        v = np.array(m["v"], np.float32)
        E, N = v[:, 0] + ORIGIN_E, ORIGIN_N - v[:, 2]
        im = np.zeros(len(v), bool)
        for e, n in neu_bl:
            im |= (E >= e * 1000) & (E <= e * 1000 + 2000) & (N >= n * 1000) & (N <= n * 1000 + 2000)
        im &= shapely.contains_xy(NP.RAHMEN.buffer(1.0), E, N)   # nur im Guttenbach-Rahmen neu
        zurueck += int((~im).sum())
        v[~im, 1] = vor[m["name"]][~im]
        # Guttenbach: im Korridor um den Neckar fester Pegel nach der Achsen-Zuordnung (wie das Blockwasser)
        kk = shapely.contains_xy(NP._achse()["k"], E, N) & im
        if kk.any():
            zp = NP.pegel_an(E[kk], N[kk])                    # Pegel des Teilstücks darunter/daneben (wie Blockwasser)
            ok = np.isfinite(zp)
            idx = np.where(kk)[0][ok]
            v[idx, 1] = zp[ok] + UEBER - 100.0
            festpegel += int(ok.sum())
        m["v"] = v
    print(f"Stufe 1: {zurueck} Eckpunkte außerhalb der 121 Blöcke auf altem Wert, {festpegel} im Guttenbach-Korridor fest")
    d1 = max(float(np.max(np.abs(np.asarray(m["v"])[:, 1] - vor[m["name"]]))) for m in st1)
    print("Stufe 1 neu auf Blockwasser:", s1, f"max Änderung {d1:.2f} m")
    # Stufe 2
    WB.mkdir(parents=True, exist_ok=True)
    BNW.E_MIN, BNW.E_MAX, BNW.N_MIN, BNW.N_MAX = 501, 509, 5460, 5470
    BNW.REGION = shapely.box(501000.0, 5460000.0, 508750.0, 5470000.0)
    BNW.DATA, BNW.BUILD = WD, WB
    BNW.main()
    _, _, mesh_2, _ = read(WB / "neckar_water.kn5")
    oben = unten = 0
    for m in mesh_2:
        v = np.array(m["v"], np.float32)
        P = np.column_stack([v[:, 0] + ORIGIN_E, ORIGIN_N - v[:, 2]])
        zp = NP.pegel_an(P[:, 0], P[:, 1])             # gleicher Pegel wie das Blockwasser-Teilstück darunter/daneben
        zp = np.where(np.isfinite(zp), zp, np.where(NP.oben(P[:, 0], P[:, 1]), NP.OBEN, NP.UNTEN))
        stromab = zp < NP.MITTE
        v[:, 1] = zp + UEBER - 100.0
        oben += int((~stromab).sum())
        unten += int(stromab.sum())
        m["v"] = v
    print(f"Stufe 2: {len(mesh_2)} Meshes, Eckpunkte oberhalb Wehr {oben} ({NP.OBEN + UEBER:.2f} m), unterhalb {unten} "
          f"({NP.UNTEN + UEBER:.2f} m)")
    k = KN5("neckar_water")
    for nm, b in tex_a:
        k.add_texture(nm, b)
    k.add_material("water", "ksPerPixel", {"ksAmbient": .45, "ksDiffuse": .45, "ksSpecular": .08,
                                           "ksSpecularEXP": 20., "ksEmissive": (0., 0., 0.), "ksAlphaRef": 0.},
                   {"txDiffuse": "neckar_water.dds"})
    namen = set()
    for m in alt + st1 + mesh_2:
        if m["name"] in namen:
            raise SystemExit(f"Namenskonflikt {m['name']}")
        namen.add(m["name"])
        v = np.asarray(m["v"], np.float32)
        k.nodes.append(KN5._mesh_bytes(m["name"], v[:, 0:3], v[:, 3:6], v[:, 6:8], v[:, 8:11],
                                       np.asarray(m["i"]).astype(np.int64), 0, m["cast_shadows"], m["visible"],
                                       m["transparent"], 0, m["lod_in"], m["lod_out"], m["renderable"]))
    tmp = BUILD / "neckar_water.kn5.tmp"
    k.write(tmp)
    os.replace(tmp, BUILD / "neckar_water.kn5")
    print(f"-> {BUILD / 'neckar_water.kn5'}: {len(alt)} Altgebiet + {len(st1)} Stufe 1 + {len(mesh_2)} Stufe 2 Meshes")


if __name__ == "__main__":
    main()
