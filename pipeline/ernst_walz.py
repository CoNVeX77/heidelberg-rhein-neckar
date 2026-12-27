"""Ernst-Walz-Brücke Heidelberg als eigenes Modell nach dem Vorbild der Theodor-Heuss-Brücke.

Abweichend vom Vorbild nur eine Treppe, auf der Ostseite zum Hauptbahnhof hin.

Kein eigener Entwurf: Dieses Modul lädt den Quelltext von theodor_heuss.py, tauscht die Maße aus und führt ihn unter
eigenem Namen aus (Netze `ewb_…`, Datei build/ernst_walz.kn5). Maße aus den Daten (Wegachsen, Oberflächenmodell DOM1,
Luftbild) – Achse s von Süd (Iqbal-Ufer) nach Nord (Berliner Straße), +q = Westen:
  - Länge 223,4 m, Überbau rund 28,4 m breit (Theodor-Heuss-Brücke 30,4 m), Deck 113,8 -> 114,8 -> 113,6 m
  - zwei Flusspfeiler bei s = 64 und 128 m (Pfeilerköpfe im Oberflächenmodell), Wandscheibe am Nordufer bei 186 m
  - Treppe nur auf der Ostseite am Nordufer (zur Uferwiese, Gelände 106,3 m); die Westseite hat durchgehendes Geländer
Nicht nachgemessen und deshalb vom Vorbild übernommen: Pfeilerform, Kanzeln, Geländer, Masten, Treppenform.
Ändert sich theodor_heuss.py an einer der unten genannten Stellen, bricht dieses Modul mit einer klaren Meldung ab.

    python ernst_walz.py            -> build/ernst_walz.kn5
Einbindung wie beim Vorbild: build.add_bridge (owns), lamps.bridge_placements, make_track (Kopie, ext_config, models).
"""
import pathlib

import numpy as np

_REPL = [
    ("WAYS = {39035878, 534193127, 79509567, 522802487, 254010816}", "WAYS = {24271761, 24808949}"),
    ("RAILS = {39035880, 188890285}", "RAILS = {24808950, 188863363}"),
    ("EAST = (39035878, 534193127)", "EAST = (24271761,)"),
    ("WEST = (254010816, 522802487, 79509567)", "WEST = (24808949,)"),
    ("""_A0, _B0 = np.array([477714.0, 5473250.0]), np.array([477680.0, 5473469.0])
_T0 = (_B0 - _A0) / np.linalg.norm(_B0 - _A0)
_N0 = np.array([-_T0[1], _T0[0]])
A = _A0 - 0.76 * _N0                                  # Brückenmitte am Südende (aus den Rändern im Luftbild)
_B = _A0 + 192.0 * _T0 + 1.22 * _N0
T = (_B - A) / np.linalg.norm(_B - A)
""", """A = np.array([476552.66, 5473047.61])                 # Mitte zwischen den Richtungsfahrbahnen am Südende
_B = np.array([476547.47, 5473270.99])
T = (_B - A) / np.linalg.norm(_B - A)
"""),
    ("S0, S1 = -1.0, 222.0", "S0, S1 = -1.0, 224.0"),
    ("PIERS = (37.75, 76.25, 114.8, 153.2)", "PIERS = (64.0, 128.0)"),
    ("WALL_N = (189.8, 191.0)", "WALL_N = (185.4, 186.6)"),
    ("STAIR_DS = {1: 0.0, -1: -2.0}", "STAIR_DS = {1: 0.0, -1: 0.0}"),
    ("F0, F1, NB = 191.8, 196.3, 198.8", "F0, F1, NB = 187.4, 191.9, 194.4"),
    ("QT, QL, QP0, QW, QF, QP1 = 16.5, 18.6, 31.6, 34.3, 35.4, 36.0", "QT, QL, QP0, QW, QF, QP1 = 15.5, 17.6, 30.6, 33.3, 34.4, 35.0"),
    ("ZP, ZS, PAR, CHEEK, LAND, SLABP = 111.75, 109.4, 1.1, 0.35, 1.4, 0.35",
     "ZP, ZS, PAR, CHEEK, LAND, SLABP = 111.9, 109.55, 1.1, 0.35, 1.4, 0.35"),
    ("HALF = 15.2\n", "HALF = 14.2\n"),
    ("KERB = {1: 9.9, -1: 10.3}", "KERB = {1: 9.8, -1: 9.8}"),
    ("GIRD, DEPTH, SLAB = 12.9, 2.25, 0.5", "GIRD, DEPTH, SLAB = 11.9, 2.6, 0.5"),
    ("RIBS = ((12.4, 1.0), (8.8, 0.6), (5.3, 0.6), (1.75, 0.6))", "RIBS = ((11.4, 1.0), (8.0, 0.6), (4.8, 0.6), (1.6, 0.6))"),
    ("RAIL_Q = (1.31, -2.02)", "RAIL_Q = (2.01, -0.99)"),
    ("MAST_Q = {1: 10.3, -1: 10.7}", "MAST_Q = {1: 10.25, -1: 10.25}"),
    ("    return F0 + STAIR_DS[sg], NB + STAIR_DS[sg]\n",
     "    return (F0 + STAIR_DS[sg], NB + STAIR_DS[sg]) if sg == -1 else (NB, NB)      # Treppe nur auf der Ostseite\n"),
    ("    return 186.9 + (q - 16.8) * 0.151\n", "    return 182.5 + (q - 15.8) * 0.151\n"),
    ("        if sg == 1:                                             # Ausfahrt zur Bismarckstraße: Bord weicht aus\n",
     "        if False:                                               # (keine Ausfahrt am Südende)\n"),
    ("np.maximum(strip_o, 12.75 if sg == 1 else 12.9)", "np.maximum(strip_o, 11.7)"),
    ("        land = ip == len(PIERS) - 1\n", "        land = False                                            # beide Pfeiler stehen im Fluss\n"),
    ("""    ENDS = {(S0, 1): (3.0, 13.6, 15.2, 0.20, 108.0), (S0, -1): (5.0, 10.3, 13.6, 0.20, 108.0),
            (S1, 1): (8.0, 9.9, 12.2, 0.0, 105.0), (S1, -1): (8.0, 10.3, 11.6, 0.0, 105.0)}
""", """    ENDS = {(S0, 1): (4.0, 9.8, 12.6, 0.10, 108.0), (S0, -1): (4.0, 9.8, 12.6, 0.10, 108.0),
            (S1, 1): (6.0, 9.8, 12.2, 0.0, 106.0), (S1, -1): (6.0, 9.8, 12.2, 0.0, 106.0)}
"""),
    ("        k_a = 13.0 if (se == S0 and sg == 1) else KERB[sg]\n", "        k_a = KERB[sg]\n"),
    ("    info = {sg: _stair(P, sg, zside[sg]) for sg in (1, -1)}\n", "    info = {sg: _stair(P, sg, zside[sg]) for sg in (-1,)}\n"),
    ("    groups = list(PIERS) + [193.5]", "    groups = [12.5, 37.5, 62.5, 87.5, 112.5, 137.5, 162.5, 189.1, 212.5]   # Masten etwa alle 25 m"),
    ("    for s_ in groups + [2.5, 221.5]:\n", "    for s_ in groups + [2.5, 223.0]:\n"),
]


# --------------------------------------------------------------------------------------------------------------------
# Aussehen nach fünf Fotos (Nordufer, Uferweg, Skatepark; nur als Vorlage, keine Fototextur):
#   - Überbau: grüner Stahl-Blechträger mit senkrechten Steifen unter einem hellen Betongesims (statt Betonkasten)
#   - Pfeiler: glatte Betonscheiben im Fluss, oben flach unter den Trägern (keine Wandpfeiler mit Kopf, Schiefer, Granit)
#   - keine Kanzeln, keine Pilzleuchten; Geländer überall hellgraues Stabgeländer; Masten hellgrau, etwa alle 25 m
#   - zwei rote Fahnen (ohne Aufdruck) am Nordende
#   - Nordufer: Wandscheibe und Betonschürze über dem Skatepark bunt bemalt (frei erfundenes Muster)
_GIRDER_OLD = """        b.strip(M_CONC, line(sv, sg * HALF, zf + 0.30), line(sv, sg * HALF, zf - 0.55), (0, sg, 0))
        b.strip(M_CONC, line(sv, sg * HALF, zf - 0.55), line(sv, sg * (HALF - 0.35), zf - 0.55), (0, 0, -1))
        b.strip(M_CONC, line(sv, sg * (HALF - 0.35), zf - 0.55), line(sv, sg * GIRD, zs(sv) - 0.80), (0, 0, -1))
        b.strip(M_CONC, line(sv, sg * GIRD, zs(sv) - 0.80), line(sv, sg * GIRD, zs(sv) - DEPTH), (0, sg, 0))
"""
_GIRDER_NEW = """        b.strip(M_CONC, line(sv, sg * HALF, zf + 0.30), line(sv, sg * HALF, zf - 0.30), (0, sg, 0))      # Gesims
        b.strip(M_CONC, line(sv, sg * HALF, zf - 0.30), line(sv, sg * (HALF - 0.25), zf - 0.30), (0, 0, -1))
        b.strip(M_UNDER, line(sv, sg * GIRD, zs(sv) - SLAB), line(sv, sg * (HALF - 0.7), zs(sv) - SLAB), (0, 0, -1))
        st, qw = P["thb_stahl"], sg * (HALF - 0.25)
        m = sv <= WALL_N[0] + 0.01                                # grüner Blechträger bis zur Wandscheibe Nord
        zb_ = zs(sv) - DEPTH
        st.strip(M_STEEL, line(sv[m], qw, zf[m] - 0.30), line(sv[m], qw, zb_[m]), (0, sg, 0))
        st.strip(M_STEEL, line(sv[m], qw + sg * 0.12, zb_[m]), line(sv[m], qw - sg * 0.45, zb_[m]), (0, 0, -1))
        st.strip(M_STEEL, line(sv[m], qw + sg * 0.12, zb_[m] + 0.06), line(sv[m], qw + sg * 0.12, zb_[m]), (0, sg, 0))
        st.strip(M_STEEL, line(sv[m], qw - sg * 0.45, zb_[m]), line(sv[m], qw - sg * 0.45, zs(sv[m]) - SLAB), (0, -sg, 0))
        for s_ in np.arange(S0 + 1.6, WALL_N[0] - 0.4, 2.7):     # Steifen
            z1, z0 = float(zside[sg](s_)) - 0.32, float(zs(s_)) - DEPTH + 0.06
            qa_, qb_ = sorted((qw, qw + sg * 0.08))
            st.box(M_STEEL, (s_ - 0.07, qa_, z0), (s_ + 0.07, qb_, z1), "xXyY")
        m = sv >= WALL_N[0] - 0.01                                # Betonschürze über dem Skatepark, bemalt
        zl = zf[m] - 3.4
        gs = P["thb_schuerze"]
        gs.strip(M_GRAF, line(sv[m], sg * HALF, zf[m] - 0.30), line(sv[m], sg * HALF, zl), (0, sg, 0))
        gs.strip(M_CONC, line(sv[m], sg * HALF, zl), line(sv[m], sg * (HALF - 0.35), zl), (0, 0, -1))
        gs.strip(M_CONC, line(sv[m], sg * (HALF - 0.35), zl), line(sv[m], sg * (HALF - 0.35), zs(sv[m]) - SLAB), (0, -sg, 0))
"""
_PIERS_NEW = """    # ---- Pfeiler: glatte Betonscheiben im Fluss (Ernst-Walz-Brücke, Fotos 2.12.) ----
    pier = P["thb_pfeiler"]
    QS, QH, TS, TH = 12.4, 12.4, 1.7, 1.7
    for ip, p in enumerate(PIERS):
        zt = float(zs(p))
        zp = zt - DEPTH - 0.25
        pier.box(M_PUTZ, (p - TS, -QS, 102.5), (p + TS, QS, zp), "xXyYZ")
        for qb in (-12.6, -11.4, -8.0, -4.8, -1.6, 1.6, 4.8, 8.0, 11.4, 12.6):   # Lager unter Trägern und Rippen
            if abs(qb) > 12.5:
                qb = np.sign(qb) * (HALF - 0.45)
            pier.box(M_CONC, (p - 0.45, qb - 0.35, zp), (p + 0.45, qb + 0.35, zt - DEPTH + 0.02), "xXyY")
"""
_REPL_FOTO = [
    ("M_FLAG_R, M_FLAG_W = \"thb_fahne_rot\", \"thb_fahne_weiss\"\n",
     "M_FLAG_R, M_FLAG_W = \"thb_fahne_rot\", \"thb_fahne_weiss\"\nM_STEEL, M_GRAF = \"thb_stahl\", \"thb_graffiti\"\n"),
    (_GIRDER_OLD, _GIRDER_NEW),
    ("        kz = P[\"thb_kanzel\"]\n        for sg in (1, -1):\n", "        kz = P[\"thb_kanzel\"]\n        for sg in ():\n"),
    ("        cuts = sorted([(p - 2.6, p + 2.6) for p in PIERS] + [stair_cut(sg)])",
     "        cuts = sorted([stair_cut(sg)])                          # keine Kanzeln"),
    ("PICKET_FROM = 78.85", "PICKET_FROM = -1e9"),
    ("    wl.box(M_PUTZ, (a, -HALF + 0.4, 105.5)", "    wl.box(M_GRAF, (a, -HALF + 0.4, 104.0)"),
    ("    for gi, s0_ in enumerate(groups):", "    for gi, s0_ in enumerate([205.0]):                          # nur am Nordende"),
    ("M_UNDER: ((104, 106, 104), 6, 0.05, False)", "M_UNDER: ((66, 74, 70), 6, 0.08, False)"),
    ("M_LGREEN: ((112, 152, 110), 2, 0.2, False)", "M_LGREEN: ((176, 179, 181), 2, 0.3, False)"),
    ("    rgba[..., :3] = (112, 152, 110)\n", "    rgba[..., :3] = (168, 171, 173)\n"),
    ("M_FLAG_W: ((232, 232, 228), 3, 0.02, False)}",
     "M_FLAG_W: ((232, 232, 228), 3, 0.02, False), M_STEEL: ((106, 142, 106), 3, 0.25, False)}"),
    ("                   {\"txDiffuse\": f\"{M_PICK}.dds\"}, alpha_tested=True)\n",
     "                   {\"txDiffuse\": f\"{M_PICK}.dds\"}, alpha_tested=True)\n"
     "    k.add_texture(f\"{M_GRAF}.dds\", _GRAFFITI())\n"
     "    k.add_material(M_GRAF, \"ksPerPixel\", {\"ksAmbient\": 0.45, \"ksDiffuse\": 0.45, \"ksSpecular\": 0.03, \"ksSpecularEXP\": 25.0,\n"
     "                                         \"ksEmissive\": (0.0, 0.0, 0.0), \"ksAlphaRef\": 0.0}, {\"txDiffuse\": f\"{M_GRAF}.dds\"})\n"),
    ("       M_STEP: (1.2, 1.2)}", "       M_STEP: (1.2, 1.2), M_GRAF: (7.0, 3.5)}"),
    ("za + (zb_ - za) * u + 0.30) for u in t], se == S1)", "za + (zb_ - za) * u + 0.30) for u in t], True)"),
]
_RE_FOTO = [(r"    for p in PIERS: +# zwei Pilzleuchten in jeder Kanzel\n", "    for p in ():                                                 # keine Pilzleuchten\n")]
_CUT_FOTO = ("    # ---- Wandpfeiler ----\n", "        # Kanzeln:", _PIERS_NEW + "        # Kanzeln:")


def graffiti_dds(S=512, seed=7):
    """Frei erfundene bunte Wandbemalung (Kurvenbänder mit Kontur auf Pastellflächen) – kein Abbild realer Graffiti."""
    from PIL import Image, ImageDraw, ImageFilter
    import textures
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (S, S), (214, 206, 200))
    d = ImageDraw.Draw(img)
    for _ in range(14):
        x, y = rng.uniform(-60, S, 2)
        w, h = rng.uniform(80, 220, 2)
        c = [(236, 160, 190), (150, 196, 120), (120, 170, 210), (196, 214, 120), (230, 230, 226)][rng.integers(5)]
        d.ellipse([x, y, x + w, y + h], fill=c)
    pal = [(70, 140, 60), (140, 200, 70), (40, 90, 50), (150, 110, 200), (60, 120, 200), (230, 90, 150), (250, 210, 60), (30, 30, 34)]
    for _ in range(26):
        p = np.cumsum(rng.normal(0, 60, (int(rng.integers(3, 6)), 2)), 0) + rng.uniform(0, S, 2)
        pts = []
        for tt in np.linspace(0, 1, 40):
            q = p.copy()
            while len(q) > 1:
                q = q[:-1] * (1 - tt) + q[1:] * tt
            pts.append(tuple(q[0]))
        wd = int(rng.integers(10, 30))
        c = pal[rng.integers(len(pal))]
        d.line(pts, fill=(25, 25, 28), width=wd + 6, joint="curve")
        d.line(pts, fill=c, width=wd, joint="curve")
        d.line(pts, fill=tuple(min(255, v + 70) for v in c), width=max(2, wd // 5), joint="curve")
    a = np.asarray(img.filter(ImageFilter.GaussianBlur(0.6))).astype(float) * (0.9 + 0.1 * rng.random((S, S, 1)))
    return textures.dds_bc1(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)))


def _load():
    import re
    src = pathlib.Path(__file__).with_name("theodor_heuss.py").read_text(encoding="utf-8")
    a0, a1, new = _CUT_FOTO
    i, j = src.find(a0), src.find(a1)
    if i < 0 or j < i or src.count(a0) != 1 or src.count(a1) != 1:
        raise SystemExit("ernst_walz.py: Pfeilerblock in theodor_heuss.py nicht gefunden – Vorlage geändert?")
    src = src[:i] + new + src[j + len(a1):]
    for a, b in _REPL + _REPL_FOTO:
        if a.startswith("        land = ip == len(PIERS)"):
            continue                                              # liegt im ersetzten Pfeilerblock
        if src.count(a) != 1:
            raise SystemExit(f"ernst_walz.py: Stelle in theodor_heuss.py nicht (eindeutig) gefunden – Vorlage geändert?\n  {a[:90]!r}")
        src = src.replace(a, b)
    for pat, b in _RE_FOTO:
        src, n = re.subn(pat, b, src)
        if n != 1:
            raise SystemExit(f"ernst_walz.py: Muster nicht eindeutig: {pat!r}")
    src = (src.replace("thb_", "ewb_").replace('KN5("theodor_heuss")', 'KN5("ernst_walz")')
           .replace('"theodor_heuss.kn5"', '"ernst_walz.kn5"').replace("Theodor-Heuss-Brücke", "Ernst-Walz-Brücke")
           .replace("theodor_heuss.py", "ernst_walz.py"))
    ns = {"__name__": "ernst_walz_modell", "__file__": __file__, "_GRAFFITI": graffiti_dds}
    exec(compile(src, "ernst_walz<theodor_heuss.py>", "exec"), ns)
    return ns


_M = _load()
WAYS, RAILS = _M["WAYS"], _M["RAILS"]
owns, model, build, ext_config, to_utm, to_local = (_M[k] for k in ("owns", "model", "build", "ext_config", "to_utm", "to_local"))

if __name__ == "__main__":
    build()
