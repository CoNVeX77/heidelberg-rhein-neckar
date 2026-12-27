"""Einheitlicher Asphalt auf fertigen Hockenheim-Modellen, ohne Höhen, Dreiecke oder Kollision anzufassen.

Neu gebaute Kurse bekommen den Belag direkt (hockenheim_venue.race_surface, hockenheim_gp, hockenheim_alt). Ein Neubau legt den
Kurs aber neu auf das Gelände und verschiebt die Fahrbahn stellenweise bis 14 cm. Für vorhandene Dateien deshalb nur:
- hhr_asphalt (Rand, Boxengasse): Textur, Normal-Map und Materialwerte wie die Fahrbahn hhr_race, Kachel 16 statt 4 m
- 1DIRT_hhr_runoff: Asphalt (Zonen 0, 2) bzw. Kies (1, 3) statt des gespiegelten Luftbilds hhr_dop_*

    python hockenheim_belag.py QUELLORDNER ZIELORDNER     alle Kursdateien aus QUELLORDNER, die es dort gibt
"""
import re
import struct
import sys
from pathlib import Path

import numpy as np

import kn5
import kn5_merge as km
from hd_pakete import _kopf, netze, pruefen

DATEIEN = ("hockenheim_course.kn5", "hockenheim_course_komplett.kn5", "hockenheim_alt_course.kn5",
           "hockenheim_alt_schik_course.kn5", "hockenheim_altkurs.kn5", "hockenheim_altkurs_schik.kn5")


def _material(name):
    """Materialblock genau so, wie ihn die Kursmodelle beim Neubau schreiben."""
    import tempfile
    k = kn5.KN5("x")
    k.add_material(name, "ksPerPixelNM",
                   {"ksAmbient": 0.44, "ksDiffuse": 0.46, "ksSpecular": 0.14, "ksSpecularEXP": 34.0,
                    "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                   {"txDiffuse": f"{name}.dds", "txNormal": "hhr_race_nm.dds"})
    with tempfile.TemporaryDirectory() as t:
        k.write(Path(t) / "x.kn5")
        return _teile((Path(t) / "x.kn5").read_bytes())[2][0][1]


def _teile(b):
    """-> Kopf, [(Textur, Daten)], [(Material, Bytes)], Anfang der Knoten."""
    r = _kopf(b)
    kopf, tex, mat = b[:r.o], [], []
    for _ in range(r.u("i")[0]):
        r.o += 4
        n = r.s()
        g = r.u("I")[0]
        tex.append((n, b[r.o:r.o + g]))
        r.o += g
    for _ in range(r.u("i")[0]):
        a = r.o
        n = r.s()
        r.s()
        r.o += 6
        for _ in range(r.u("I")[0]):
            r.s()
            r.o += 40
        for _ in range(r.u("I")[0]):
            r.s()
            r.o += 4
            r.s()
        mat.append((n, b[a:r.o]))
    return kopf, tex, mat, r.o


def belag(b, rand=None):
    """KN5-Bytes -> KN5-Bytes. rand: Diffustextur des Randbelags (sonst aus hockenheim_venue)."""
    if rand is None:
        import hockenheim_venue
        rand = hockenheim_venue.race_asphalt_textures()[2]
    kopf, tex, mat, o = _teile(b)
    namen = [n for n, _ in mat]
    pruefen({"hhr_race", "hhr_asphalt"} <= set(namen) and "hhr_race_nm.dds" in dict(tex), "Hockenheim-Materialien")
    if dict(mat)["hhr_asphalt"] == _material("hhr_asphalt"):
        pruefen(not any(n.startswith("hhr_dop_") for n in namen), "halb umgestellter Belag")
        return b
    bleibt = [n for n in namen if not n.startswith("hhr_dop_")]
    tex = [(n, rand if n == "hhr_asphalt.dds" else d) for n, d in tex if not n.startswith("hhr_dop_")]
    mat = [(n, _material(n) if n == "hhr_asphalt" else d) for n, d in mat if n in bleibt]
    neu = bytearray(b)
    for name, _, a, _ in netze(b):
        k = a + 16 + struct.unpack_from("<I", b, a + 4)[0]          # Punktzahl
        n = struct.unpack_from("<I", b, k)[0]
        m = k + 4 + n * 44
        f = m + 4 + 2 * struct.unpack_from("<I", b, m)[0]           # Fußzeile, beginnt mit dem Material
        alt = namen[struct.unpack_from("<I", b, f)[0]]
        ziel = alt
        v = np.frombuffer(neu, "<f4", n * 11, k + 4).reshape(-1, 11)
        if alt.startswith("hhr_dop_"):
            zone = int(re.fullmatch(r"1DIRT_hhr_runoff_(\d)_\d+_\d+", name).group(1))
            ziel = "hhr_gravel" if zone in (1, 3) else "hhr_asphalt"
            v[:, 6:8] = v[:, [0, 2]] / (3 if ziel == "hhr_gravel" else 16)
        elif alt == "hhr_asphalt":
            v[:, 6:8] /= 4
        struct.pack_into("<I", neu, f, bleibt.index(ziel))
    return b"".join([kopf, struct.pack("<i", len(tex)), *(struct.pack("<i", 1) + km._s(n) + struct.pack("<I", len(d)) + d for n, d in tex),
                     struct.pack("<i", len(mat)), *(d for _, d in mat), bytes(neu[o:])])


if __name__ == "__main__":
    q, z = map(Path, sys.argv[1:3])
    pruefen(q.resolve() != z.resolve(), "Quelle und Ziel müssen verschieden sein")
    z.mkdir(parents=True, exist_ok=True)
    for datei in DATEIEN:
        if (q / datei).is_file():
            alt = (q / datei).read_bytes()
            neu = belag(alt)
            pruefen(belag(neu) == neu, f"{datei}: zweiter Lauf ändert etwas")
            (z / datei).write_bytes(neu)
            print(f"{datei}: {len(alt)} -> {len(neu)} Bytes")
