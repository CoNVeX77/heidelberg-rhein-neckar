"""Sandsteinbauten als eigene Modelle (sandsteinbau.kn5): Stadthalle und Universitätsbibliothek Heidelberg.

Wie beim Hauptbahnhof bleibt der Baukörper das amtliche LoD2 (Umriss, Mansard-/Walmdächer, Gauben stimmen dort schon);
ersetzt wird die Zufallsfassade: roter Neckartäler Sandstein mit Sockel, Rechteckfenstern unten, hohen Rundbogenfenstern
oben und Gesimsen, Schieferdächer statt Ziegel. Dazu von Hand die steilen Turmhauben, die im LoD2 gekappt sind.
Daten: build/perf/recherche/stadthalle.txt und ub.txt (OSM, Fotos; Höhen der Hauben geschätzt). Keine Wappen/Schrift.

BAUTEN: name -> dict(tile, lod2=[Mitten der ersetzten LoD2-Körper], fuss, traufe, rgb=Sandstein, geschosse,
                     hauben=[(E, N, halbe Breite, Azimut°, z Fuß, z Spitze)], kegel=[(E, N, Radius, z Fuß, z Spitze)])

    python sandsteinbau.py     -> build/sandsteinbau.kn5
"""
import numpy as np

from config import BUILD

BAUTEN = {
    "stadthalle": dict(
        tile=(478, 5473), lod2=[(478269.2, 5473333.2)], fuss=107.8, traufe=119.6, rgb=(172, 100, 84), geschosse=2,
        # Eckpavillons West (OSM ways 1188109621/22) und Ost: steile Schieferpyramiden, Spitze ~25 m über Straße (Schätzung)
        hauben=[(478220.3, 5473339.3, 3.6, 77, 124.0, 132.0), (478225.8, 5473315.3, 3.6, 77, 124.0, 132.0),
                (478284.0, 5473355.2, 3.6, 77, 124.0, 132.0), (478290.6, 5473329.4, 3.6, 77, 124.0, 132.0)],
        kegel=[]),
    # UB (OSM rel 162528): zwei LoD2-Körper (Süd-/Ostflügel und Nord-/Westflügel); Eckturm Südost mit Schieferkegel,
    # im LoD2 bei 137,3 m gekappt – Kegel und Laterne von Hand (Gesamthöhe ~40 m, Schätzung aus Fotos)
    "universitaetsbibliothek": dict(
        tile=(478, 5473), lod2=[(478670.5, 5473052.5), (478657.2, 5473092.8)], fuss=116.6, traufe=133.4, rgb=(170, 92, 78), geschosse=4,
        hauben=[], kegel=[(478687.5, 5473043.3, 5.2, 136.8, 150.0), (478687.5, 5473043.3, 1.3, 149.0, 155.5)]),
    # weitere Sandsteinbauten der Altstadt (Lage/Farbe pipeline/altstadt.py), nur Fassade/Dach
    "haus_zum_ritter": dict(tile=(478, 5473), lod2=[(478900.8, 5473260.8)], fuss=113.6, traufe=127.9, rgb=(175, 95, 85), geschosse=4, hauben=[], kegel=[]),
    "palais_morass": dict(tile=(478, 5473), lod2=[(478451.9, 5473268.9)], fuss=110.5, traufe=120.9, rgb=(180, 72, 64), geschosse=2, hauben=[], kegel=[]),
    "hexenturm": dict(tile=(478, 5473), lod2=[(478725.7, 5473070.9)], fuss=117.0, traufe=143.2, rgb=(150, 82, 72), geschosse=5, hauben=[], kegel=[]),
    # (Umrisse OSM way 230597543,
    # rel 2560347, way 87436457, way 87425203 -> LoD2-Körper per Flächenüberdeckung; Farben aus altstadt.py / geschätzt)
    "marstall": dict(tile=(478, 5473), lod2=[(478616.5, 5473415.0), (478561.5, 5473397.3), (478510.9, 5473388.5)], fuss=108.4, traufe=118.0,
                     rgb=(160, 88, 74), geschosse=2, dach="ziegel", hauben=[], kegel=[]),
    "neue_universitaet": dict(tile=(478, 5473), lod2=[(478721.0, 5473091.5)], fuss=115.5, traufe=131.2, rgb=(230, 226, 215), putz=True,
                              glied=(200, 196, 184), geschosse=4, hauben=[], kegel=[]),
    # Karlstor: Triumphbogen aus hellem rötlichem Sandstein, keine Fenster -> nur Quader, auch obenauf
    "karlstor": dict(tile=(479, 5473), lod2=[(479551.0, 5473533.4)], fuss=113.4, traufe=126.0, rgb=(200, 152, 130), geschosse=0, dach="stein", tor=(5.0, 8.5),
                     hauben=[], kegel=[]),
    # Alter Karlstorbahnhof (Am Karlstor 1): Putzbau mit Sandsteingliederung, zwei Geschosse
    "karlstorbahnhof": dict(tile=(479, 5473), lod2=[(479639.2, 5473607.7)], fuss=113.3, traufe=121.2, rgb=(228, 210, 172), putz=True,
                            glied=(170, 102, 88), geschosse=2, hauben=[], kegel=[]),
}
LOD_OUT = 2500.0
SCHIEFER = (62, 65, 74)


def lod2_mask(ke, kn, c):
    """LoD2-Gebäude, die dieses Modell ersetzt – Aufruf aus build.add_buildings."""
    m = np.zeros(len(c), bool)
    for b in BAUTEN.values():
        if (ke, kn) == b["tile"]:
            for e, n in b["lod2"]:
                m |= (np.abs(c[:, 0] - e) < 1.0) & (np.abs(c[:, 1] - n) < 1.0)
    return m


def bloecke():
    """Baublöcke (2 km, E ungerade / N gerade), in denen ein Bau steht – für make_track."""
    return {(b["tile"][0] if b["tile"][0] % 2 else b["tile"][0] - 1, b["tile"][1] // 2 * 2) for b in BAUTEN.values()}


# ---------------------------------------------------------------- Texturen
def _quader(H, W, rgb, mpp_y, seed, lage=0.42):
    """Sandsteinquader: Lagerfugen alle `lage` m, versetzte Stoßfugen, leichte Farbunterschiede je Stein."""
    r = np.random.default_rng(seed)
    img = np.empty((H, W, 3), np.float32)
    img[:] = rgb
    n = max(1, int(round(H * mpp_y / lage)))
    ys = np.linspace(0, H, n + 1).astype(int)
    for i in range(n):
        xs = np.unique(np.concatenate([[0], (np.arange(1, 5) * W / 4 + (W / 8 if i % 2 else 0)).astype(int) % W, [W]]))
        for xa, xb in zip(xs[:-1], xs[1:]):
            img[ys[i]:ys[i + 1], xa:xb] *= r.uniform(0.9, 1.08)
            img[ys[i]:ys[i + 1], xa:xa + 1] *= 0.78
        img[ys[i]:ys[i] + 1] *= 0.75
    img += r.normal(0, 4, (H, W, 1))
    return img


def _putz(H, W, rgb, seed):
    """Glatter Putz mit leichtem Korn."""
    img = np.empty((H, W, 3), np.float32)
    img[:] = rgb
    return img + np.random.default_rng(seed).normal(0, 3, (H, W, 1))


def _tex_fassade(rgb, hoehe, geschosse=2, W=256, H=1024, seed=1, putz=False, glied=None):
    """Eine Fensterachse (4 m breit) über die ganze Wandhöhe: Sockel, Rechteckfenster, Gesims, Rundbogenfenster, Traufgesims.
    Bildzeile 0 = Traufe."""
    mpp = hoehe / H
    img = _putz(H, W, rgb, seed) if putz else _quader(H, W, rgb, mpp, seed)
    y = lambda z: int(round(H - z / mpp))                                 # Höhe über Fuß -> Bildzeile
    x = lambda u: int(round(u / 4.0 * W))
    hell, dunkel = (np.array(glied, float), np.array(glied) * 0.8) if glied else (np.array(rgb) * 1.12, np.array(rgb) * 0.8)
    glas, rahmen = np.array([44, 54, 64]), np.array([222, 216, 200])
    img[y(1.2):] *= 0.86                                                  # Sockel
    img[y(1.2) - 3:y(1.2)] = hell
    zg = 1.2 + (hoehe - 1.2 - 0.8) * (0.42 if geschosse == 2 else 0.28)    # Gurtgesims
    img[y(zg + 0.35):y(zg)] = hell
    img[y(zg):y(zg) + 2] = dunkel
    img[:y(hoehe - 0.8)] = hell                                           # Traufgesims
    img[y(hoehe - 0.8):y(hoehe - 0.8) + 3] = dunkel
    img[:4] = dunkel

    def fenster(z0, z1, b, bogen):
        xa, xb = x(2.0 - b / 2), x(2.0 + b / 2)
        ya, yb = y(z1), y(z0)
        rw = xb - xa
        gw = max(3, int(0.22 / 4.0 * W))                                  # Gewände
        yy, xx = np.mgrid[0:H, 0:W]
        if bogen:
            rr = rw / 2 * (mpp * W / 4.0)                                 # Radius in Bildzeilen (Pixel sind nicht quadratisch)
            rad = (b / 2) / mpp
            yc = ya + rad
            innen = ((yy >= yc) & (yy < yb) & (xx >= xa) & (xx < xb)) | (((xx - (xa + xb) / 2) / (rw / 2)) ** 2 + ((yy - yc) / rad) ** 2 <= 1) & (yy < yc)
            aussen = ((yy >= yc) & (yy < yb + 4) & (xx >= xa - gw) & (xx < xb + gw)) | (((xx - (xa + xb) / 2) / (rw / 2 + gw)) ** 2 + ((yy - yc) / (rad + gw * 4.0 / W / mpp)) ** 2 <= 1) & (yy < yc)
        else:
            innen = (yy >= ya) & (yy < yb) & (xx >= xa) & (xx < xb)
            aussen = (yy >= ya - 5) & (yy < yb + 4) & (xx >= xa - gw) & (xx < xb + gw)
        img[aussen] = hell
        img[innen] = glas * np.linspace(1.15, 0.8, H)[yy[innen] - yy[innen].min()][:, None] if innen.any() else glas
        mit = (xa + xb) // 2
        spr = innen & ((np.abs(xx - mit) < 2) | (np.abs(yy - (ya + (yb - ya) * 0.38)) < 2))
        img[spr] = rahmen

    fenster(2.1, zg - 0.7, 1.5, False)
    if geschosse == 2:
        fenster(zg + 1.2, hoehe - 1.6, 1.9, True)
    else:                                                                 # mehrere Reihen (Magazingeschosse)
        zs = np.linspace(zg + 0.9, hoehe - 1.0, geschosse)
        for za, zb in zip(zs[:-1], zs[1:]):
            fenster(za, zb - 0.9, 1.5, False)
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_schiefer(S=256):
    r = np.random.default_rng(4)
    img = np.empty((S, S, 3), np.float32)
    img[:] = SCHIEFER
    for i, ya in enumerate(range(0, S, 16)):
        for xa in range((8 if i % 2 else 0) - 16, S, 16):
            img[ya:ya + 16, max(0, xa):xa + 16] *= r.uniform(0.86, 1.1)
        img[ya:ya + 2] *= 0.7
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- Geometrie
def haut(m, name, W, R, fuss, hoehe, mat_wand, mat_quader, tw=4.0, mat_dach=None):
    """LoD2-Wände und -Dächer eines Körpers mit eigener Fassade (eine Achse = tw m, ganze Wandhöhe) und Schiefer belegen."""
    from hauptbahnhof import _richtung, _tris
    nw = nk = 0
    # Dreiecke je Wandebene sammeln (LoD2-Wände sind fein zerlegt): Länge und Unterkante gelten für die ganze Ebene
    eben = {}
    for j, t in enumerate(W):
        d = _richtung(t)
        if d is None:
            continue
        q = float(t[0, :2] @ np.array([d[1], -d[0]]))
        eben.setdefault((round(np.degrees(np.arctan2(d[0], d[1])) / 3), round(q / 0.4)), []).append((j, d))
    for gruppe in eben.values():
        d = gruppe[0][1]
        pts = np.concatenate([W[j] for j, _ in gruppe])
        lang, zmin = float(np.ptp(pts[:, :2] @ d)), float(pts[:, 2].min())
        klein = lang < 2.2 or zmin > fuss + hoehe - 2.0               # Gauben, Kamine, Giebelstücke: nur Quader
        for j, _ in gruppe:
            t = W[j]
            if klein:
                _tris(m, f"1WALL_{name}", mat_quader, t, np.column_stack([t[:, :2] @ d / 2.0, -(t[:, 2] - fuss) / 2.0]))
                nk += 1
            else:
                _tris(m, f"1WALL_{name}", mat_wand, t, np.column_stack([t[:, :2] @ d / tw, -(t[:, 2] - fuss) / hoehe]))
                nw += 1
    nrm = np.cross(R[:, 1] - R[:, 0], R[:, 2] - R[:, 0])
    flach = np.abs(nrm[:, 2]) / np.maximum(np.linalg.norm(nrm, axis=1), 1e-9) > 0.97
    for t, fl in zip(R, flach):
        # Schiefer: u waagerecht entlang der Traufe, v nach Höhe -> Reihen liegen waagerecht
        n2 = np.cross(t[1] - t[0], t[2] - t[0])[:2]
        dd = np.array([-n2[1], n2[0]]) / max(np.linalg.norm(n2), 1e-9)
        uv = t[:, :2] / 3.0 if fl else np.column_stack([t[:, :2] @ dd / 2.0, -t[:, 2] / 1.4])
        _tris(m, f"{name}_dach", mat_dach or ("ss_metall" if fl else "ss_schiefer"), t, uv)
    return dict(waende=nw, klein=nk, daecher=len(R), flach=int(flach.sum()))


def modell():
    import lod2
    from feuerwache import Netz
    from hauptbahnhof import _richtung, _tris
    m = Netz()
    info = {}
    for name, bau in BAUTEN.items():
        b = lod2.parse(*bau["tile"])
        c = np.asarray(b["centers"])
        ids = [i for e, n in bau["lod2"] for i in np.flatnonzero((np.abs(c[:, 0] - e) < 1.0) & (np.abs(c[:, 1] - n) < 1.0))]
        assert len(ids) == len(bau["lod2"]), f"{name}: LoD2-Körper nicht gefunden ({ids})"
        W = np.concatenate([b["walls"][b["wall_bid"] == i] for i in ids])
        R = np.concatenate([b["roofs"][b["roof_bid"] == i] for i in ids])
        fuss, hoehe = bau["fuss"], bau["traufe"] - bau["fuss"]
        dach = {"stein": "ss_quader_" + name, "ziegel": "ss_ziegel"}.get(bau.get("dach"))
        info[name] = haut(m, "ss_" + name, W, R, fuss, hoehe, ("ss_wand_" if bau["geschosse"] else "ss_quader_") + name, "ss_quader_" + name, mat_dach=dach)
        if bau.get("tor"):                                                  # Durchfahrt als dunkler Rundbogen auf den zwei längsten Wänden
            tb, th = bau["tor"]
            import shapely
            rr = np.asarray(shapely.MultiPoint(W[:, :, :2].reshape(-1, 2)).minimum_rotated_rectangle.exterior.coords)[:4]
            k1, k2 = rr[1] - rr[0], rr[2] - rr[1]
            lang, kurz = (k1, k2) if np.linalg.norm(k1) > np.linalg.norm(k2) else (k2, k1)
            d, ax = lang / np.linalg.norm(lang), kurz / np.linalg.norm(kurz)      # d: entlang der Torfront, ax: Durchfahrtsrichtung
            mitte = rr.mean(0)
            for sgn in (1.0, -1.0):
                nrm = ax * sgn
                # äußerste Wand, die parallel zur Front liegt und die Mitte überdeckt
                q = None
                for tri in W:
                    dd = _richtung(tri)
                    if dd is None or abs(dd @ d) < 0.96:
                        continue
                    s = (tri[:, :2] - mitte) @ d
                    if s.min() < tb / 2 and s.max() > -tb / 2 and tri[:, 2].min() < fuss + 2.0:
                        qq = float((tri[:, :2] - mitte).mean(0) @ nrm)
                        q = qq if q is None else max(q, qq)
                if q is None:
                    continue
                pm = mitte + nrm * (q + 0.12)
                zk = fuss + th - tb / 2
                w = np.linspace(0, np.pi, 13)
                rand = [[*(pm - d * tb / 2), fuss - 0.3]] + [[*(pm - d * np.cos(a) * tb / 2), zk + np.sin(a) * tb / 2] for a in w] + [[*(pm + d * tb / 2), fuss - 0.3]]
                mp = [*pm, zk]
                _tris(m, f"ss_{name}_tor", "ss_dunkel", [[mp, rand[i], rand[i + 1]] for i in range(len(rand) - 1)], np.zeros((len(rand) - 1, 3, 2)))
        for e, n, hb, az, z0, z1 in bau["hauben"]:
            a = np.radians(az)
            u, v = np.array([np.sin(a), np.cos(a)]), np.array([np.cos(a), -np.sin(a)])
            eck = [np.array([e, n]) + u * su * hb + v * sv * hb for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            sp = np.array([e, n, z1])
            for i in range(4):
                p, q = eck[i], eck[(i + 1) % 4]
                _tris(m, f"ss_{name}_dach", "ss_schiefer", [[[*p, z0], [*q, z0], sp]], [[[0, 0], [2 * hb / 2.0, 0], [hb / 2.0, -(z1 - z0) / 1.4]]])
            _tris(m, f"ss_{name}_dach", "ss_metall", [[[e - 0.15, n, z1 - 0.4], [e + 0.15, n, z1 - 0.4], [e, n, z1 + 1.6]],
                                                       [[e, n - 0.15, z1 - 0.4], [e, n + 0.15, z1 - 0.4], [e, n, z1 + 1.6]]], np.zeros((2, 3, 2)))
        for e, n, r, z0, z1 in bau["kegel"]:
            w = np.linspace(0, 2 * np.pi, 17)
            for i in range(16):
                p = [e + np.cos(w[i]) * r, n + np.sin(w[i]) * r, z0]
                q = [e + np.cos(w[i + 1]) * r, n + np.sin(w[i + 1]) * r, z0]
                _tris(m, f"ss_{name}_dach", "ss_schiefer", [[p, q, [e, n, z1]]], [[[i * 0.5, 0], [i * 0.5 + 0.5, 0], [i * 0.5 + 0.25, -(z1 - z0) / 1.4]]])
    return m, info


def build():
    import textures
    from build import to_ac
    from dds import dds_bc1
    from kn5 import KN5
    from PIL import Image
    m, info = modell()
    k = KN5("sandsteinbau")
    bilder = {"ss_schiefer": _tex_schiefer}
    for name, bau in BAUTEN.items():
        bilder["ss_wand_" + name] = lambda bau=bau: _tex_fassade(bau["rgb"], bau["traufe"] - bau["fuss"], bau["geschosse"] or 2, putz=bau.get("putz", False), glied=bau.get("glied"))
        bilder["ss_quader_" + name] = lambda bau=bau: np.clip(_putz(256, 256, np.array(bau["rgb"], float), 7) if bau.get("putz") else _quader(256, 256, np.array(bau["rgb"], float), 2.0 / 256, 7), 0, 255).astype(np.uint8)
    flach = {"ss_metall": (112, 122, 116), "ss_ziegel": (150, 80, 62), "ss_dunkel": (38, 34, 32)}
    for (name, mat) in m.parts:
        if mat in k._mat_index:
            continue
        k.add_texture(f"{mat}.dds", dds_bc1(Image.fromarray(bilder[mat]())) if mat in bilder else textures.flat_dds(flach[mat]))
        k.add_material(mat, "ksPerPixel", {"ksAmbient": 0.22, "ksDiffuse": 0.55, "ksSpecular": 0.12 if mat == "ss_metall" else 0.04,
                                           "ksSpecularEXP": 30.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                       {"txDiffuse": f"{mat}.dds"})
    ntri = 0
    for (name, mat), (P, T, U, _) in sorted(m.parts.items()):
        P = np.vstack(P)
        k.add_mesh(name, to_ac(P[:, 0], P[:, 1], P[:, 2]), np.vstack(T), mat, uv=np.vstack(U).astype(np.float32),
                   lod_out=LOD_OUT, cast_shadows=True)
        ntri += len(np.vstack(T))
    out = BUILD / "sandsteinbau.kn5"
    k.write(out)
    print(f"Sandsteinbauten: {info}, {ntri} Dreiecke -> {out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    build()
