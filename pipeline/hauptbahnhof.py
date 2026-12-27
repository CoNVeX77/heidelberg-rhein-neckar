"""Hauptbahnhof Heidelberg als eigenes Modell (hauptbahnhof.kn5).

Die Baukörper kommen weiter aus dem amtlichen LoD2 (Kachel 476/5472, Körper mit den Mitten in LOD2), damit Umriss und
Höhen stimmen; hier bekommen sie aber eigene Flächen statt der Zufallsfassade:
  - Schalterhalle (hoher Teil, Wände etwa Nord–Süd): Glasfelder zwischen hellen Pfeilern, unten Ladenstreifen
  - übrige hohe Wände (Kopfbau Nord) und die Flügel: helle Steinverkleidung mit Lochfenstern
  - Querbahnsteighalle (Dach 118,3 m, südlich N 5472400): rundum verglast mit dunklen Pfosten
dazu von Hand: durchgehendes Vordach vor der Ostseite der Halle und die Uhr (ohne Schrift). Das runde Treppenhaus
an der Südostecke steckt schon im LoD2 (kurze Wandstücke) und bekommt glatten hellen Stein.
Maße/Farben aus der Recherche vom 6.12. (OSM rel 33949, Fotos); keine Schriftzüge, keine Logos.

    python hauptbahnhof.py     -> build/hauptbahnhof.kn5
"""
import numpy as np

from config import BUILD

TILE = (476, 5472)
LOD2 = ((476470.5, 5472428.0), (476525.8, 5472385.3))    # Mitten der ersetzten LoD2-Körper (Empfangsgebäude, SO-Flügel)
Z0 = 107.4                                               # Vorplatz (Wandfuß im LoD2)
ZT = 126.6                                               # Traufe der Schalterhalle (Ostwand im LoD2)
HALLE_S, HALLE_N = (476498.8, 5472423.5), (476494.5, 5472475.9)   # Ostwand der Schalterhalle (LoD2), 52,6 m
HALLE_W = (476470.5, 5472435.1)                          # Punkt auf der Westwand (Innenhofseite)
LOD_OUT = 2500.0
PFEILER = 1.8                                            # Pfeilerbreite der Schalterhalle (m)


def lod2_mask(ke, kn, c):
    """LoD2-Gebäude, die dieses Modell ersetzt – Aufruf aus build.add_buildings."""
    m = np.zeros(len(c), bool)
    if (ke, kn) == TILE:
        for e, n in LOD2:
            m |= (np.abs(c[:, 0] - e) < 1.0) & (np.abs(c[:, 1] - n) < 1.0)
    return m


# ---------------------------------------------------------------- Texturen (alle selbst gezeichnet)
def _rausch(h, w, seed, amp):
    return np.random.default_rng(seed).normal(0, amp, (h, w, 1)).astype(np.float32)


def _tex_halle(W=256, H=512):
    """Ein Feld der Schalterhalle: halber Pfeiler links und rechts, dazwischen Glas mit bronzenen Sprossen;
    unten Ladenstreifen (4 m), oben Kante der Dachplatte. Bild = ein Feld breit, ganze Wandhöhe hoch."""
    img = np.empty((H, W, 3), np.float32)
    g = np.linspace(1.15, 0.8, H)[:, None, None]
    img[:] = np.array([90, 110, 120]) * g
    pf = int(W * 0.115)                                                   # halber Pfeiler
    y_lad = int(H * (1 - 4.0 / (ZT - Z0)))                                # Oberkante Ladenstreifen
    y_top = int(H * 0.045)
    spr = (112, 88, 62)
    for x in np.linspace(pf, W - pf, 5).astype(int):                      # 4 Scheiben nebeneinander
        img[y_top:y_lad, max(0, x - 2):x + 2] = spr
    for y in np.linspace(y_top, y_lad, 5).astype(int):                    # 4 Reihen
        img[max(0, y - 2):y + 2, pf:W - pf] = spr
    img[y_lad:, pf:W - pf] = (46, 50, 54)                                 # zurückgesetzter Ladenstreifen
    for x in np.linspace(pf, W - pf, 4).astype(int):
        img[y_lad + 6:, max(0, x - 3):x + 3] = (120, 116, 108)
    img[y_lad + 10:y_lad + 60, pf + 8:W - pf - 8] *= 1.5                  # helle Schaufenster
    img[:, :pf] = (200, 198, 190)
    img[:, W - pf:] = (200, 198, 190)
    img[:y_top] = (182, 174, 159)
    img += _rausch(H, W, 3, 3)
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_stein(S=512):
    """Helle Steinverkleidung, ein Geschoss (3,6 m) x 4,5 m, zwei Lochfenster."""
    img = np.empty((S, S, 3), np.float32)
    img[:] = (215, 210, 200)
    img += _rausch(S, S, 5, 4)
    for x in np.linspace(0, S, 4, endpoint=False).astype(int):            # Plattenfugen
        img[:, x:x + 2] *= 0.9
    for y in (0, S // 2):
        img[y:y + 2] *= 0.9
    for i in range(2):
        xa, xb = int(S * (i + 0.2) / 2), int(S * (i + 0.8) / 2)
        ya, yb = int(S * 0.2), int(S * 0.72)
        img[ya - 5:yb + 5, xa - 5:xb + 5] = (150, 146, 138)
        img[ya:yb, xa:xb] = np.array([58, 72, 84]) * np.linspace(1.1, 0.75, yb - ya)[:, None, None]
        img[ya:yb, (xa + xb) // 2 - 2:(xa + xb) // 2 + 2] = (150, 146, 138)
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_glasband(S=512):
    """Querbahnsteighalle: Glas mit dunkel graublauen Pfosten, 3 m breit x 3,6 m hoch."""
    img = np.empty((S, S, 3), np.float32)
    img[:] = np.array([96, 118, 130]) * np.linspace(1.12, 0.8, S)[:, None, None]
    for x in np.linspace(0, S, 2, endpoint=False).astype(int):
        img[:, max(0, x - 6):x + 6] = (52, 60, 72)
    img[:, S - 6:] = (52, 60, 72)
    for y in (0, int(S * 0.62)):
        img[y:y + 8] = (52, 60, 72)
    img += _rausch(S, S, 9, 3)
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_uhr(S=256):
    """Zifferblatt ohne Ziffern/Schrift: weiß, 12 Striche, zwei Zeiger."""
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (S, S), (60, 60, 60))
    d = ImageDraw.Draw(im)
    c = S / 2
    d.ellipse([4, 4, S - 4, S - 4], fill=(40, 40, 40))
    d.ellipse([14, 14, S - 14, S - 14], fill=(238, 236, 228))
    for i in range(12):
        a = np.radians(30 * i)
        d.line([c + np.sin(a) * S * 0.36, c - np.cos(a) * S * 0.36, c + np.sin(a) * S * 0.43, c - np.cos(a) * S * 0.43], fill=(20, 20, 20), width=7)
    for a, r, w in ((np.radians(305), 0.24, 9), (np.radians(60), 0.36, 6)):       # zehn nach zehn
        d.line([c, c, c + np.sin(a) * S * r, c - np.cos(a) * S * r], fill=(20, 20, 20), width=w)
    return np.asarray(im)


# ---------------------------------------------------------------- Geometrie
def _tris(m, name, mat, P, U):
    """Dreiecke (n,3,3) mit UV (n,3,2) beidseitig in das Netz legen."""
    Pl, Tl, Ul, n = m.parts.setdefault((name, mat), ([], [], [], [0]))
    P = np.asarray(P, float).reshape(-1, 3)
    k = len(P) // 3
    idx = np.arange(3 * k).reshape(k, 3) + n[0]
    U = np.asarray(U, float).reshape(-1, 3, 2)
    U = (U - np.floor(U.min(axis=1, keepdims=True))).reshape(-1, 2)    # ganze Kacheln abziehen: Weltkoordinaten sind für float32 zu grob
    Pl += [P, P]                                           # Rückseite mit eigenen Eckpunkten, sonst heben sich die Normalen auf
    Ul += [U, U]
    Tl.append(np.vstack([idx, idx[:, ::-1] + 3 * k]))
    n[0] += 6 * k


def _richtung(tri):
    """Waagerechte Laufrichtung einer Wand (Einheitsvektor, x >= 0) aus der Dreiecksnormalen."""
    nrm = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    d = np.array([-nrm[1], nrm[0]])
    L = np.linalg.norm(d)
    if L < 1e-9:
        return None
    d /= L
    if d[0] < -1e-6 or (abs(d[0]) <= 1e-6 and d[1] < 0):
        d = -d
    return d


def modell():
    import lod2
    from feuerwache import Netz
    b = lod2.parse(*TILE)
    c = np.asarray(b["centers"])
    ids = np.flatnonzero(lod2_mask(*TILE, c))
    assert len(ids) == len(LOD2), f"LoD2-Körper des Bahnhofs nicht gefunden: {ids}"
    m = Netz()
    W = np.concatenate([b["walls"][b["wall_bid"] == i] for i in ids])
    R = np.concatenate([b["roofs"][b["roof_bid"] == i] for i in ids])
    # --- Wände nach Art sortieren; Schalterhalle = Dreiecke auf der Ost- bzw. Westwand zwischen den Hallenenden
    ps, pn = np.array(HALLE_S), np.array(HALLE_N)
    dh = (pn - ps) / np.linalg.norm(pn - ps)                               # nach Norden
    nach_ost = np.array([dh[1], -dh[0]])
    s0, s1 = float(ps @ dh), float(pn @ dh)
    q_ost, q_west = float(ps @ nach_ost), float(np.array(HALLE_W) @ nach_ost)
    art = []
    for t in W:
        d = _richtung(t)
        if d is None:
            art.append(None)
            continue
        top = t[:, 2].max()
        q, s = t[:, :2] @ nach_ost, t[:, :2] @ dh
        lang = float(np.ptp(t[:, :2] @ d))
        auf_wand = (np.abs(q - q_ost).max() < 0.4 or np.abs(q - q_west).max() < 0.4) and s.min() > s0 - 0.5 and s.max() < s1 + 0.5
        if top > 120 and auf_wand:
            art.append("hb_halle")
        elif top > 120 and lang < 0.8:
            art.append("hb_turm")                                          # rundes Treppenhaus
        elif top > 120 or t[:, 1].mean() > 5472400 or t[:, 0].mean() > 476490:
            art.append("hb_stein")
        elif abs(top - 118.3) < 0.08:
            art.append("hb_glasband")
        else:
            art.append("hb_stein")
    nfeld = 7
    feld = (s1 - s0 - PFEILER) / nfeld
    u_hall = lambda p: (p[:, :2] @ dh - s0 - PFEILER / 2) / feld
    zahl = {}
    for t, a in zip(W, art):
        if a is None:
            continue
        zahl[a] = zahl.get(a, 0) + 1
        if a == "hb_halle":
            uv = np.column_stack([u_hall(t), -(np.clip(t[:, 2], Z0, ZT) - Z0) / (ZT - Z0) * 0.998 - 0.001])
            _tris(m, "1WALL_hbf_halle", a, t, uv)
        else:
            d = _richtung(t)
            tw, th = (3.0, 3.6) if a == "hb_glasband" else (4.5, 3.6)
            uv = np.column_stack([t[:, :2] @ d / tw, -(t[:, 2] - Z0) / th])
            _tris(m, "1WALL_hbf_bau", a, t, uv)
    # --- Dächer
    for t in R:
        quer = abs(t[:, 2].mean() - 118.3) < 0.08 and t[:, 1].mean() < 5472400 and t[:, 0].mean() < 476490
        _tris(m, "hbf_dach", "hb_dach_hell" if quer else "hb_dach", t, t[:, :2] / 4.0)
    # --- Vordach vor der Ostseite der Halle (ganze Länge), mit Stirnkante
    a0, a1 = ps, pn
    zv = Z0 + 4.2
    m.platte("hbf_vordach", "hb_vordach", [a0, a0 + nach_ost * 3.5, a1 + nach_ost * 3.5, a1], zv, 3.0)
    m.wand("hbf_vordach", "hb_vordach", a0 + nach_ost * 3.5, a1 + nach_ost * 3.5, zv - 0.35, zv, 3.0, 3.0)
    # --- Uhr im vierten Feld von Süden
    mitte = a0 + dh * (PFEILER / 2 + (min(4, nfeld) - 0.5) * feld) + nach_ost * 0.25
    zu, ru = Z0 + 14.5, 1.7
    w = np.linspace(0, 2 * np.pi, 25)
    ring = np.array([[*(mitte + dh * np.cos(a) * ru), zu + np.sin(a) * ru] for a in w])
    uvr = np.column_stack([0.5 + 0.5 * np.cos(w), 0.5 - 0.5 * np.sin(w)])
    mp, muv = np.array([*mitte, zu]), np.array([0.5, 0.5])
    _tris(m, "hbf_uhr", "hb_uhr", [[mp, ring[i], ring[i + 1]] for i in range(24)], [[muv, uvr[i], uvr[i + 1]] for i in range(24)])
    info = dict(felder=nfeld, feld=feld, laenge=s1 - s0, zahl=zahl, vordach=(a0, a1), uhr=(mitte, zu))
    return m, info


def build():
    import textures
    from build import to_ac
    from dds import dds_bc1
    from kn5 import KN5
    from PIL import Image
    m, info = modell()
    k = KN5("hauptbahnhof")
    bilder = {"hb_halle": _tex_halle, "hb_stein": _tex_stein, "hb_glasband": _tex_glasband, "hb_uhr": _tex_uhr}
    flach = {"hb_dach": (118, 118, 114), "hb_dach_hell": (186, 188, 186), "hb_vordach": (182, 174, 159),
             "hb_turm": (215, 210, 200), "hb_glas": (44, 54, 62)}
    glanz = {"hb_halle": 0.35, "hb_glasband": 0.4, "hb_glas": 0.5, "hb_stein": 0.08}
    for (name, mat) in m.parts:
        if mat in k._mat_index:
            continue
        k.add_texture(f"{mat}.dds", dds_bc1(Image.fromarray(bilder[mat]())) if mat in bilder else textures.flat_dds(flach[mat]))
        k.add_material(mat, "ksPerPixel", {"ksAmbient": 0.22, "ksDiffuse": 0.55, "ksSpecular": glanz.get(mat, 0.05),
                                           "ksSpecularEXP": 40.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                       {"txDiffuse": f"{mat}.dds"})
    ntri = 0
    for (name, mat), (P, T, U, _) in sorted(m.parts.items()):
        P = np.vstack(P)
        k.add_mesh(name, to_ac(P[:, 0], P[:, 1], P[:, 2]), np.vstack(T), mat, uv=np.vstack(U).astype(np.float32),
                   lod_out=LOD_OUT, cast_shadows=True)
        ntri += len(np.vstack(T))
    out = BUILD / "hauptbahnhof.kn5"
    k.write(out)
    print(f"Hauptbahnhof: Halle {info['laenge']:.1f} m mit {info['felder']} Feldern zu {info['feld']:.2f} m, Wände {info['zahl']}, "
          f"{ntri} Dreiecke -> {out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    build()
