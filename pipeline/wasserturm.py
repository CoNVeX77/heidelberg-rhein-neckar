"""Wasserturm Mannheim, schönere Fassung (wasserturm.kn5).
Ersetzt den einfarbigen Drehkörper aus tuerme.py.

Aufbau (Recherche 6.12.: 60 m hoch, Ø 19 m; Zwischenmaße aus Fotos geschätzt): Terrassensockel 0–5 m, Schaft aus
gelbem Sandstein mit 12 Achsen (Pilaster, Rundbogenfenster in zwei Reihen, gequaderter Fuß) bis 31 m, Gesims,
Behältergeschoss mit Fensterkranz bis 40 m, Kranzgesims, kupfergrünes Kegeldach bis 50 m, Laterne, Spitze bis 60 m.
Zum Friedrichsplatz (Osten) und zur Stadt (Westen) je eine Freitreppe auf den Sockel. Keine Figur, kein Wappen.

    python wasserturm.py     -> build/wasserturm.kn5
"""
import numpy as np

from config import BUILD

POS = (462016.0, 5481398.6)          # UTM32 (49.4840396 N, 8.4755828 E)
TILE, LOD2 = (462, 5481), (462017.2, 5481398.8)
ACHSEN = 12
SAND = (206, 182, 138)
KUPFER = (104, 150, 132)
LOD_OUT = 6000.0


def lod2_mask(ke, kn, c):
    """LoD2-Körper des Turms (wird durch dieses Modell ersetzt) – Aufruf aus build.add_buildings."""
    if (ke, kn) != TILE:
        return np.zeros(len(c), bool)
    return (np.abs(c[:, 0] - LOD2[0]) < 4.0) & (np.abs(c[:, 1] - LOD2[1]) < 4.0)


def _grund(S, H, mpp_y, seed, lage=0.5):
    from sandsteinbau import _quader
    return _quader(H, S, np.array(SAND, float), mpp_y, seed, lage)


def _tex_schaft(W=256, H=1024, hoehe=26.0):
    """Eine Achse des Schafts (~5 m breit, 26 m hoch): Pilaster an den Rändern, gequaderter Fuß, zwei Rundbogenfenster."""
    mpp = hoehe / H
    img = _grund(W, H, mpp, 21)
    yy, xx = np.mgrid[0:H, 0:W]
    z, u = (H - yy) * mpp, xx / W * 5.0
    sand = np.array(SAND, float)
    pil = np.abs(u - 2.5) > 2.05                                          # Pilaster (halbe links und rechts)
    img[pil] = sand * 1.08
    img[pil & (np.abs(np.abs(u - 2.5) - 2.05) < 0.05)] = sand * 0.7
    fuss = z < 6.0                                                        # Rustika: kräftige Fugen
    img[fuss & (np.mod(z, 0.75) < 0.07)] = sand * 0.62
    img[(z >= 6.0) & (z < 6.5)] = sand * 1.1
    img[(z >= 5.93) & (z < 6.0)] = sand * 0.65
    for z0, z1, b in ((8.2, 14.5, 1.3), (17.0, 23.0, 1.3)):
        zk = z1 - b / 2
        a = ((z >= z0 - 0.3) & (z < zk) & (np.abs(u - 2.5) < b / 2 + 0.3)) | ((((u - 2.5) / (b / 2 + 0.3)) ** 2 + ((z - zk) / (b / 2 + 0.3)) ** 2 <= 1) & (z >= zk))
        i = ((z >= z0) & (z < zk) & (np.abs(u - 2.5) < b / 2)) | ((((u - 2.5) / (b / 2)) ** 2 + ((z - zk) / (b / 2)) ** 2 <= 1) & (z >= zk))
        img[a] = sand * 1.1
        img[i] = (46, 52, 60)
        img[i & ((np.abs(u - 2.5) < 0.04) | (np.mod(z - z0, 1.5) < 0.05))] = (150, 140, 120)
        img[(z >= z0 - 0.6) & (z < z0 - 0.3) & (np.abs(u - 2.5) < b / 2 + 0.5)] = sand * 0.8      # Sohlbank
    img[z >= hoehe - 0.7] = sand * 1.1
    img[(z >= hoehe - 0.78) & (z < hoehe - 0.7)] = sand * 0.65
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_behaelter(W=256, H=512, hoehe=9.0):
    """Eine Achse des Behältergeschosses (9 m hoch): Lisenen, ein Rundbogenfenster, Fries."""
    mpp = hoehe / H
    img = _grund(W, H, mpp, 22)
    yy, xx = np.mgrid[0:H, 0:W]
    z, u = (H - yy) * mpp, xx / W * 5.0
    sand = np.array(SAND, float)
    img[np.abs(u - 2.5) > 2.1] = sand * 1.08
    zk = 5.6
    a = ((z >= 1.9) & (z < zk) & (np.abs(u - 2.5) < 1.15)) | ((((u - 2.5) / 1.15) ** 2 + ((z - zk) / 1.15) ** 2 <= 1) & (z >= zk))
    i = ((z >= 2.2) & (z < zk) & (np.abs(u - 2.5) < 0.85)) | ((((u - 2.5) / 0.85) ** 2 + ((z - zk) / 0.85) ** 2 <= 1) & (z >= zk))
    img[a] = sand * 1.1
    img[i] = (46, 52, 60)
    img[i & ((np.abs(u - 2.5) < 0.04) | (np.abs(z - 4.0) < 0.04))] = (150, 140, 120)
    img[(z >= 7.6) & (z < 8.3) & (np.mod(u, 0.5) < 0.25)] = sand * 0.82     # Zahnfries
    img[z >= 8.3] = sand * 1.1
    img[z < 0.5] = sand * 1.1
    return np.clip(img, 0, 255).astype(np.uint8)


def _tex_kupfer(S=256):
    r = np.random.default_rng(8)
    img = np.empty((S, S, 3), np.float32)
    img[:] = KUPFER
    img *= r.uniform(0.92, 1.06, (1, S, 1))
    img[:, ::32] *= 0.7                                                    # Stehfalze
    img += r.normal(0, 3, (S, S, 1))
    return np.clip(img, 0, 255).astype(np.uint8)


def _ring(m, name, mat, zg, z0, z1, r0, r1, u_rep, v0=0.0, v1=-1.0, nseg=48):
    """Kegelstumpf um die Turmachse; Textur u_rep-mal um den Umfang, v von v0 (unten) bis v1 (oben)."""
    e, n = POS
    w = np.linspace(0, 2 * np.pi, nseg + 1)
    for i in range(nseg):
        c0, s0, c1, s1 = np.cos(w[i]), np.sin(w[i]), np.cos(w[i + 1]), np.sin(w[i + 1])
        ua, ub = i / nseg * u_rep, (i + 1) / nseg * u_rep
        m.quad(name, mat, [[e + c0 * r0, n + s0 * r0, zg + z0], [e + c1 * r0, n + s1 * r0, zg + z0],
                           [e + c1 * r1, n + s1 * r1, zg + z1], [e + c0 * r1, n + s0 * r1, zg + z1]],
               [[ua, v0], [ub, v0], [ub, v1], [ua, v1]])


def modell(zg=None):
    from feuerwache import Netz
    e, n = POS
    if zg is None:
        from geo import sample
        w = np.linspace(0, 2 * np.pi, 9)[:-1]
        zg = float(np.min(np.asarray(sample(e + 13 * np.cos(w), n + 13 * np.sin(w)), float)))
    m = Netz()
    um = lambda r: 2 * np.pi * r
    # Terrassensockel mit Brüstung
    _ring(m, "1WALL_wt_sockel", "wt_quader", zg, -0.6, 5.0, 12.5, 12.5, um(12.5) / 3.0, 0.0, -5.6 / 3.0)
    _ring(m, "wt_sockel", "wt_quader", zg, 5.0, 5.0, 12.5, 9.4, um(12.5) / 3.0, 0.0, -1.0)            # Terrasse
    _ring(m, "wt_sockel", "wt_hell", zg, 5.0, 5.9, 12.5, 12.5, 1.0)
    _ring(m, "wt_sockel", "wt_hell", zg, 5.9, 5.9, 12.5, 12.1, 1.0)
    _ring(m, "wt_sockel", "wt_hell", zg, 5.9, 5.0, 12.1, 12.1, 1.0)
    # Freitreppen nach Osten und Westen (je 6 m breit, 10 Stufen)
    for ri in (1.0, -1.0):
        for k in range(10):
            x0, x1 = 12.3 + (9 - k) * 0.7, 12.3 + (10 - k) * 0.7
            zo = (k + 1) * 0.5
            eck = [[e + ri * x0, n - 3.0], [e + ri * x1, n - 3.0], [e + ri * x1, n + 3.0], [e + ri * x0, n + 3.0]]
            if ri < 0:
                eck = eck[::-1]
            m.kasten("1WALL_wt_treppe", "wt_quader", eck, zg - 0.6, zg + zo, 3.0, 3.0, dach=("wt_hell", 3.0))
    # Schaft, Gesims, Behältergeschoss, Kranzgesims
    _ring(m, "1WALL_wt_schaft", "wt_schaft", zg, 5.0, 31.0, 9.5, 9.5, ACHSEN)
    for z0, z1, r0, r1 in ((31.0, 31.5, 9.5, 10.3), (31.5, 32.0, 10.3, 10.3), (32.0, 32.0, 10.3, 9.6)):
        _ring(m, "wt_gesims", "wt_hell", zg, z0, z1, r0, r1, 1.0)
    _ring(m, "wt_schaft_oben", "wt_behaelter", zg, 32.0, 41.0, 9.6, 9.6, ACHSEN)
    for z0, z1, r0, r1 in ((41.0, 41.6, 9.6, 10.7), (41.6, 42.2, 10.7, 10.7), (42.2, 42.2, 10.7, 10.0)):
        _ring(m, "wt_gesims", "wt_hell", zg, z0, z1, r0, r1, 1.0)
    # Kupferdach (leicht geschweift), Laterne, Haube, Spitze
    for z0, z1, r0, r1 in ((42.2, 44.5, 10.0, 8.2), (44.5, 48.0, 8.2, 5.0), (48.0, 50.5, 5.0, 3.2), (50.5, 50.5, 3.2, 2.5)):
        _ring(m, "wt_dach", "wt_kupfer", zg, z0, z1, r0, r1, 24, 0.0, -(z1 - z0 + abs(r0 - r1)) / 3.0)
    _ring(m, "wt_laterne", "wt_hell", zg, 50.5, 54.0, 2.5, 2.5, 8.0)
    _ring(m, "wt_laterne", "wt_dunkel", zg, 51.2, 53.3, 2.53, 2.53, 1.0, nseg=8)
    for z0, z1, r0, r1 in ((54.0, 54.3, 2.5, 3.0), (54.3, 56.0, 3.0, 1.6), (56.0, 57.4, 1.6, 0.45), (57.4, 60.0, 0.45, 0.05)):
        _ring(m, "wt_dach", "wt_kupfer", zg, z0, z1, r0, r1, 8, 0.0, -1.0)
    return m, dict(gelaende=zg, hoehe=60.0)


def build():
    import textures
    from build import to_ac
    from dds import dds_bc1
    from kn5 import KN5
    from PIL import Image
    m, info = modell()
    k = KN5("wasserturm")
    bilder = {"wt_schaft": _tex_schaft, "wt_behaelter": _tex_behaelter, "wt_kupfer": _tex_kupfer,
              "wt_quader": lambda: np.clip(_grund(256, 256, 3.0 / 256, 23, 0.6), 0, 255).astype(np.uint8)}
    flach = {"wt_hell": tuple(int(v * 1.08) for v in SAND), "wt_dunkel": (40, 46, 54)}
    for (name, mat) in m.parts:
        if mat in k._mat_index:
            continue
        k.add_texture(f"{mat}.dds", dds_bc1(Image.fromarray(bilder[mat]())) if mat in bilder else textures.flat_dds(flach[mat]))
        k.add_material(mat, "ksPerPixel", {"ksAmbient": 0.25, "ksDiffuse": 0.5, "ksSpecular": 0.1 if mat == "wt_kupfer" else 0.04,
                                           "ksSpecularEXP": 30.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": f"{mat}.dds"})
    ntri = 0
    for (name, mat), (P, T, U, _) in sorted(m.parts.items()):
        P = np.vstack(P)
        k.add_mesh(name, to_ac(P[:, 0], P[:, 1], P[:, 2]), np.vstack(T), mat, uv=np.vstack(U).astype(np.float32),
                   lod_out=LOD_OUT, cast_shadows=True)
        ntri += len(np.vstack(T))
    out = BUILD / "wasserturm.kn5"
    k.write(out)
    print(f"Wasserturm Mannheim: Gelände {info['gelaende']:.1f} m, {ntri} Dreiecke -> {out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    build()
