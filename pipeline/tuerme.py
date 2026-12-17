"""Türme, Masten und Schornsteine als einfache Drehkörper.
-> „türme und schornsteine“.

Je Bauwerk: Position (WGS84 aus OSM/Wikipedia), Abschnitte (Höhe unten, Höhe oben, Radius unten, Radius oben, Material)
und Scheiben (Plattformen). Höhen in m über Gelände. Belegt sind meist nur Gesamthöhe und Lage; Zwischenmaße sind aus
Fotos geschätzt (siehe Kommentar je Turm). Ausgabe build/tuerme.kn5 (make_track lädt die Datei in allen Layouts, weil
die Türme weit sichtbar sein sollen). Der Schaft bis 12 m Höhe hat Kollision (1WALL_).

    python tuerme.py            -> build/tuerme.kn5 + Bericht
    python tuerme.py liste      nur Liste mit UTM-Lage und Geländehöhe

lod2_mask(): amtliche LoD2-Klötze an derselben Stelle entfallen (build.py).
"""
import sys

import numpy as np

from config import BUILD

SEG = 20                      # Ecken je Ring
SICHT = 9000.0                # m Sichtweite
MAT = {                       # Name: RGB
    "beton": (150, 150, 146), "beton_hell": (184, 184, 178), "stahl": (120, 124, 128), "weiss": (228, 228, 224),
    "rot": (196, 44, 36), "ziegel": (150, 84, 62), "sandstein": (196, 170, 120), "kupfer": (96, 150, 130),
    "dunkel": (70, 72, 76), "blau": (70, 110, 150),
}


def ringe(z0, z1, r, n=None, a="rot", b="weiss"):
    """Rot-weiß geringelter Zylinder -> Abschnitte."""
    n = n or max(2, int(round((z1 - z0) / 5.0)))
    h = (z1 - z0) / n
    return [(z0 + i * h, z0 + (i + 1) * h, r, r, a if i % 2 == 0 else b) for i in range(n)]


def teller(z, r, d=1.0, mat="beton", r_unten=None):
    """Plattform: unten schmaler (abgeschrägter Rand), oben flach."""
    return [(z - d, z, r_unten if r_unten is not None else r * 0.72, r, mat)]


# name: dict(pos=(Breite, Länge), teile=[(z0, z1, r0, r1, Material)], quelle=…)
TUERME = {}

# --- Königstuhl (Recherche 6.12.: Lage OSM-Wege 123528725 / 123530057 / 123530446; belegt: Höhen 82 / 102 / 80 m,
# SWR-Plattform 30 m, Telekom-Schaft Ø 7,5 m, 4 bzw. 7 Plattformen; alle Zwischenmaße aus Fotos geschätzt, ±15 %)
TUERME["fernsehturm_koenigstuhl"] = dict(pos=(49.40373, 8.72843), teile=(
    [(0, 22, 2.6, 2.4, "beton"), (22, 23.2, 2.4, 4.8, "beton"), (23.2, 28.5, 4.8, 4.8, "beton"),
     (28.5, 31.2, 2.2, 2.2, "dunkel"), (31.2, 32.0, 5.9, 5.9, "beton_hell"), (32.0, 33.5, 1.6, 1.6, "beton")]
    + ringe(33.5, 65, 1.1, 7) + ringe(65, 82, 0.6, 4)))
TUERME["fernmeldeturm_koenigstuhl"] = dict(pos=(49.40282, 8.73058), lod2_radius=13.0, teile=(
    [(0, 60, 3.75, 3.75, "beton")] + teller(36.5, 8.0, 1.6) + teller(43.5, 6.8, 1.2) + teller(50.5, 6.8, 1.2)
    + teller(58.0, 6.8, 1.2) + [(60, 76, 1.2, 1.0, "stahl")] + ringe(76, 102, 0.7, 6)))
TUERME["us_turm_koenigstuhl"] = dict(pos=(49.40237, 8.73287), teile=(
    [(0, 67, 3.0, 3.0, "beton_hell")]
    + [t for z in (32, 39, 45, 51, 57, 62) for t in teller(z, 5.8, 1.0, "beton_hell")] + teller(67, 5.2, 1.0, "beton_hell")
    + [(67, 71, 2.0, 2.0, "beton_hell"), (71, 80, 0.15, 0.15, "stahl")]))

# --- Mannheim (Recherche 6.12.). Fernmeldeturm: OSM-Weg 164048735; belegt (Wikipedia/VDE): 217,8 m, Betonschaft bis
# 166,2 m, Ø 13,3 m unten / 4,6 m oben, Korb ~121–139 m mit größtem Ø 30,1 m, Plattformen 145,4 / 153,2 / 160,4 m;
# Korbform und Plattform-Ø geschätzt.
TUERME["fernmeldeturm_mannheim"] = dict(pos=(49.4869345, 8.4921731), teile=(
    [(0, 166.2, 6.65, 2.3, "beton_hell"), (116, 124, 4.0, 15.05, "stahl"), (124, 130, 15.05, 15.05, "dunkel"),
     (130, 139, 10.7, 9.2, "stahl")] + teller(145.4, 5.5, 1.0, "beton_hell") + teller(153.2, 5.0, 1.0, "beton_hell")
    + teller(160.4, 4.5, 1.0, "beton_hell") + ringe(166.2, 217.8, 0.9, 10, "weiss", "rot")))
# Wasserturm Mannheim: seit 6.12. eigenes Modell mit Fassade (wasserturm.py), hier entfernt.
# Großkraftwerk (GKM) – Schornsteine: Lage OSM, Höhen belegt (180/200/200/180 m), Fuß-Ø aus OSM-Umriss,
# Kopf-Ø und Farbe geschätzt (Beton, oben dunkler Ring). Müllheizkraftwerk Friesenheimer Insel: 196 m (belegt).
for _n, _pos, _h, _r in (("gkm_kamin_6", (49.4456538, 8.4876405), 180, 6.8), ("gkm_kamin_7", (49.4435457, 8.5026325), 200, 6.9),
                          ("gkm_kamin_8", (49.4443864, 8.4981052), 200, 7.5), ("gkm_kamin_9", (49.4419020, 8.5058085), 180, 7.5),
                          ("mhkw_kamin", (49.5225056, 8.4539888), 196, 6.5)):
    TUERME[_n] = dict(pos=_pos, teile=[(0, _h - 6, _r, _r * 0.62, "beton_hell"), (_h - 6, _h, _r * 0.62, _r * 0.6, "dunkel")])

# --- Umland (Recherche 6.12., Lage OSM/Wikipedia; belegt jeweils die Gesamthöhe, Durchmesser/Farben meist geschätzt)
def _kamin(h, r, mat="beton_hell", kopf="dunkel"):
    return [(0, h - 5, r, r * 0.62, mat), (h - 5, h, r * 0.62, r * 0.6, kopf)]


# Heizkraftwerk Im Neuenheimer Feld: Hauptkamin 120 m (höchstes Bauwerk Heidelbergs), zweiter 55 m
TUERME["hkw_inf_kamin"] = dict(pos=(49.42156, 8.67284), teile=_kamin(120, 3.6))
TUERME["hkw_inf_kamin_klein"] = dict(pos=(49.42170, 8.67267), teile=_kamin(55, 1.8))
# Heizwerk Mitte (Kurfürsten-Anlage): Kamin 80 m, laut OSM gelb
TUERME["heizwerk_mitte_kamin"] = dict(pos=(49.40590, 8.68149), teile=_kamin(80, 2.6, "sandstein"))
# Zementwerk Leimen: Kamin 80 m
TUERME["zementwerk_leimen_kamin"] = dict(pos=(49.35801, 8.68788), teile=_kamin(80, 3.0))
# Energie- und Zukunftsspeicher Pfaffengrund: blauer Zylinder Ø 25 m, ~50 m, Krone bis 55 m (belegt); ohne Netzhülle/Treppe
TUERME["energiespeicher_pfaffengrund"] = dict(pos=(49.40593, 8.65102), lod2_radius=6.0, teile=[
    (0, 49, 12.5, 12.5, "blau"), (49, 50, 13.4, 13.4, "stahl"), (50, 55, 11.5, 9.5, "dunkel")])
# Pfaffengrundturm (Bahnstadt): 58 m, Stahlbeton; Form geschätzt
TUERME["pfaffengrundturm"] = dict(pos=(49.40461, 8.66342), teile=(
    [(0, 44, 2.0, 1.8, "beton")] + teller(36, 4.0, 0.8) + teller(41, 3.6, 0.8) + ringe(44, 58, 0.5, 4)))
# Fernmeldeturm Weißer Stein: 108 m, Typenturm, Beton (belegt); Plattformen geschätzt
TUERME["fernmeldeturm_weisser_stein"] = dict(pos=(49.45412, 8.72382), teile=(
    [(0, 78, 3.6, 2.6, "beton")] + teller(55, 7.5, 1.2) + teller(62, 7.0, 1.2) + teller(69, 6.0, 1.2) + ringe(78, 108, 0.8, 6)))
# Fernmeldeturm Waghäusel: 131 m, Typenturm FMT 6, weiß; Betriebsgeschoss 68–84 m, Plattformen 65 / 68 / 84 m (belegt)
TUERME["fernmeldeturm_waghaeusel"] = dict(pos=(49.23059, 8.49722), lod2_radius=12.0, teile=(
    [(0, 96, 4.2, 2.6, "weiss"), (68, 84, 6.5, 6.5, "weiss")] + teller(65, 9.0, 1.2, "weiss") + teller(68, 10.0, 1.0, "weiss")
    + teller(85, 9.0, 1.0, "weiss") + ringe(96, 131, 0.8, 7)))
# Sender Sinsheim (Dühren, an der A 6): 90 m, Typenturm FMT 10 (belegt); Form geschätzt
TUERME["sender_sinsheim"] = dict(pos=(49.24107, 8.85054), teile=(
    [(0, 66, 3.0, 2.2, "beton")] + teller(48, 6.0, 1.0) + teller(54, 5.5, 1.0) + teller(60, 5.0, 1.0) + ringe(66, 90, 0.7, 5)))
# Kernkraftwerk Philippsburg: Kamine 150 m und 100 m (Höhen in OSM geschätzt), hellgrau
TUERME["kkp_kamin_2"] = dict(pos=(49.25087, 8.43622), lod2_radius=6.0, teile=_kamin(150, 5.0))
TUERME["kkp_kamin_1"] = dict(pos=(49.25291, 8.43354), lod2_radius=5.0, teile=_kamin(100, 3.5))


def _utm():
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, 25832, always_xy=True)
    return {k: tr.transform(t["pos"][1], t["pos"][0]) for k, t in TUERME.items()}


def lod2_mask(ke, kn, c, radius=4.0):
    """True je LoD2-Gebäude (Zentren c), das durch einen Turm ersetzt wird. Geprüft 6.12.: an allen zehn Standorten
    liegt genau ein LoD2-Körper mit Zentrum < 1,5 m am Turm (51001_* bzw. 31001_21xx), der nächste ist ≥ 10 m weg."""
    m = np.zeros(len(c), bool)
    for k, (e, n) in _utm().items():
        if int(e // 1000) == ke and int(n // 1000) == kn:
            r = TUERME[k].get("lod2_radius", radius)
            m |= np.hypot(c[:, 0] - e, c[:, 1] - n) < r
    return m


def _stumpf(e, n, zg, z0, z1, r0, r1, deckel=True):
    """Kegelstumpf -> (P utm, N, UV, I). Mantel + ggf. Ringflächen oben/unten als Scheiben."""
    w = np.linspace(0, 2 * np.pi, SEG + 1)
    cs, sn = np.cos(w), np.sin(w)
    P, N, UV, I = [], [], [], []
    nz = (r0 - r1) / max(z1 - z0, 1e-6)
    for zz, rr, v in ((z0, r0, 0.0), (z1, r1, 1.0)):
        for j in range(SEG + 1):
            P.append((e + rr * cs[j], n + rr * sn[j], zg + zz))
            l = np.hypot(1.0, nz)
            N.append((cs[j] / l, sn[j] / l, nz / l))
            UV.append((j / SEG * 4, v))
    for j in range(SEG):
        a, b, c, d = j, j + 1, SEG + 1 + j + 1, SEG + 1 + j
        I += [(a, b, c), (a, c, d)]
    if deckel:
        for zz, rr, up in ((z1, r1, 1.0), (z0, r0, -1.0)):
            k0 = len(P)
            P.append((e, n, zg + zz)); N.append((0, 0, up)); UV.append((0.5, 0.5))
            for j in range(SEG + 1):
                P.append((e + rr * cs[j], n + rr * sn[j], zg + zz)); N.append((0, 0, up)); UV.append((0.5 + cs[j] / 2, 0.5 + sn[j] / 2))
            for j in range(SEG):
                I.append((k0, k0 + 1 + j, k0 + 2 + j) if up > 0 else (k0, k0 + 2 + j, k0 + 1 + j))
    return np.array(P, float), np.array(N, np.float32), np.array(UV, np.float32), np.array(I)


def build(nur_liste=False):
    import textures
    from build import to_ac
    from geo import sample
    from kn5 import KN5
    U = _utm()
    k = KN5("tuerme")
    pr = {"ksAmbient": 0.4, "ksDiffuse": 0.42, "ksSpecular": 0.04, "ksSpecularEXP": 10.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}
    for m, rgb in MAT.items():
        k.add_texture(f"tu_{m}.dds", textures.flat_dds(rgb))
        k.add_material(f"tu_{m}", "ksPerPixel", pr, {"txDiffuse": f"tu_{m}.dds"})
    for name, t in TUERME.items():
        e, n = U[name]
        r_fuss = max(q[2] for q in t["teile"] if q[0] <= 0.01)
        w = np.linspace(0, 2 * np.pi, 9)[:-1]
        zg = float(np.min(np.asarray(sample(e + r_fuss * np.cos(w), n + r_fuss * np.sin(w)), float))) - 0.5
        hoch = max(q[1] for q in t["teile"])
        print(f"{name}: E {e:.1f} N {n:.1f}, Gelände {zg + 0.5:.1f} m, Höhe {hoch:.0f} m, {len(t['teile'])} Teile")
        if nur_liste:
            continue
        nach = {}
        for z0, z1, r0, r1, mat in t["teile"]:
            P, N, UV, I = _stumpf(e, n, zg, z0 + (0.5 if z0 > 0 else 0.0), z1 + 0.5, r0, r1)
            g = nach.setdefault(mat, [[], [], [], [], 0])
            g[0].append(P); g[1].append(N); g[2].append(UV); g[3].append(I + g[4]); g[4] += len(P)
        for mat, (P, N, UV, I, _) in nach.items():
            P = np.vstack(P); N = np.vstack(N)
            A = to_ac(P[:, 0], P[:, 1], P[:, 2])
            NA = np.stack([N[:, 0], N[:, 2], -N[:, 1]], 1).astype(np.float32)
            II = np.vstack(I)
            k.add_mesh(f"tu_{name}_{mat}", A, np.vstack([II, II[:, ::-1]]), f"tu_{mat}", normals=NA, uv=np.vstack(UV), cast_shadows=True, lod_out=SICHT)
        # Kollision: Schaft am Fuß (unsichtbar unter dem sichtbaren Mantel)
        P, N, UV, I = _stumpf(e, n, zg, 0.0, min(12.0, hoch), r_fuss, r_fuss, deckel=False)
        k.add_mesh(f"1WALL_tu_{name}", to_ac(P[:, 0], P[:, 1], P[:, 2]), I, "tu_beton",
                   normals=np.stack([N[:, 0], N[:, 2], -N[:, 1]], 1).astype(np.float32), uv=UV, cast_shadows=False, lod_out=300.0)
    if nur_liste:
        return
    out = BUILD / "tuerme.kn5"
    k.write(out)
    print(f"-> {out} ({out.stat().st_size / 1e3:.0f} kB), {len(TUERME)} Bauwerke")


if __name__ == "__main__":
    build(nur_liste=sys.argv[1:] == ["liste"])
