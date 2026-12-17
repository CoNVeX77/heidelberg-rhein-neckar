"""Nachbearbeitung des Schloss-Scans in build/landmarks.kn5.

-> „Ja, mach das“ (Farbe, Textur, mitgescannte Bäume).
Der Scan (LAD BW, eine 8192er Textur) ist in voller Auflösung eingebaut; verbessert wird:
  - Farbe: die Scan-Textur ist grau-braun (bedeckter Himmel), im Spiel wirkte das Schloss blass-flieder statt
    sandsteinrot -> Weißabgleich warm, Sättigung, etwas Kontrast und Schärfe (Konstanten unten)
  - Kodierung: Textur direkt aus dem Quell-JPG (nicht aus der schon komprimierten DDS), BC1 mit nachgeführten
    Endpunkten (kleinster quadratischer Fehler je Block) – gleiche Dateigröße, weniger Klötzchen
  - Bäume: grüne, nicht flache Stücke des Scans (Kronen am Rand, leuchteten nachts mit) entfallen

    python schloss_qualitaet.py        build/landmarks_roh.kn5 -> build/landmarks.kn5
    python schloss_qualitaet.py probe  nur Vorher/Nachher-Ausschnitt -> build/perf/schloss_farbe.jpg
landmarks_roh.kn5 = Ergebnis von `landmarks.py build`. NACH JEDEM `landmarks.py build`: landmarks.kn5 nach
landmarks_roh.kn5 kopieren und dieses Skript laufen lassen (sonst ist das Schloss wieder im Rohzustand).
"""
import sys

import numpy as np
from PIL import Image, ImageFilter

import dds
import kn5_read
from config import BUILD
from kn5 import KN5

NAME = "schloss_heidelberg"
ROH = BUILD / "landmarks_roh.kn5"
OUT = BUILD / "landmarks.kn5"
QUELLE = BUILD.parent / "import" / "sketchfab" / NAME / "src" / "tex_u1_v1.jpg"
# im Spiel wirkte der Sandstein fliederfarben-grau (Farbton 303°,
# Sättigung 0,10 gemessen), im Video rotbraun (22°, 0,46) -> wärmer, deutlich satter, Mitten nicht mehr aufhellen.
# Vorher: WEISS (1.10, 1.00, 0.90), SATT 1.35, GAMMA 0.92 (Textur-Median rötlicher Pixel 15°/0,26 -> jetzt 20°/0,59).
WEISS = (1.18, 0.95, 0.82)       # Weißabgleich R, G, B (1. Versuch 1.20/0.98/0.78, SATT 1.8: im Spiel zu orange)
SATT = 1.55                      # Sättigung
GAMMA = 1.06                     # < 1 hellt die Mitten auf
LICHT = {"ksAmbient": 0.45, "ksDiffuse": 0.42}   # nur Schloss: weniger blaues Umgebungslicht (vorher 0.55 / 0.4)
SCHARF = (1.2, 60)               # Unscharfmaske: Radius px, Stärke %
GRUEN = (0.97, 1.05)             # grün, wenn G > R·a und G > B·b
BAUM_MIN_M2, BAUM_FLACH = 1.5, 0.7   # Stück ab dieser Fläche weg, wenn weniger als dieser Anteil waagrecht ist
# Randstücke des Scans (Gartenmauer im Süden, Vorwerk im Norden): dort sind die Bäume im Schatten graublau statt grün.
# In diesen z-Streifen fällt alles Dunkle, nicht Rötliche weg (R < G·a und Helligkeit < b); der Sandstein bleibt.
RAND_Z = [(-4040.0, -3990.0), (-4290.0, -4235.0)]
RAND_FARBE = (1.10, 95.0)
Image.MAX_IMAGE_PIXELS = None


def farbe(img):
    a = np.asarray(img.convert("RGB"), np.float32) / 255.0
    a = a * np.array(WEISS, np.float32)
    g = a @ np.array([0.299, 0.587, 0.114], np.float32)
    a = g[..., None] + (a - g[..., None]) * SATT
    a = np.clip(a, 0, 1) ** GAMMA
    out = Image.fromarray((a * 255 + 0.5).astype(np.uint8))
    return out.filter(ImageFilter.UnsharpMask(radius=SCHARF[0], percent=SCHARF[1], threshold=2))


def _bc1_fein(rgb, runden=2, teil=1 << 18):
    """BC1 wie dds.bc1_encode, danach Endpunkte je Block nachgeführt (kleinste Quadrate), stückweise wegen Speicher."""
    h, w, _ = rgb.shape
    B = rgb.reshape(h // 4, 4, w // 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 3)
    out = np.empty((len(B), 2), np.uint32)
    W0 = np.array([1.0, 0.0, 2 / 3, 1 / 3], np.float32)              # Gewicht von c0 je Auswahl

    def wahl(bl, c0, c1):
        p0, p1 = dds._from565(c0), dds._from565(c1)
        pal = np.stack([p0, p1, (2 * p0 + p1) / 3, (p0 + 2 * p1) / 3], 1)
        d = ((bl[:, :, None, :] - pal[:, None, :, :]) ** 2).sum(-1)
        sel = d.argmin(-1)
        return sel, np.take_along_axis(d, sel[..., None], 2)[..., 0].sum(1)

    for s in range(0, len(B), teil):
        bl = B[s:s + teil].astype(np.float32)
        mean = bl.mean(1, keepdims=True)
        cen = bl - mean
        axis = bl.max(1) - bl.min(1)
        axis[:, 0] = np.where((cen[..., 0] * cen[..., 1]).sum(1) < 0, -axis[:, 0], axis[:, 0])
        axis[:, 2] = np.where((cen[..., 1] * cen[..., 2]).sum(1) < 0, -axis[:, 2], axis[:, 2])
        nrm = np.linalg.norm(axis, axis=1, keepdims=True)
        nrm[nrm == 0] = 1
        axis /= nrm
        proj = (cen * axis[:, None, :]).sum(2)
        c0 = dds._to565(np.clip(mean[:, 0] + axis * proj.max(1, keepdims=True) + 0.5, 0, 255))
        c1 = dds._to565(np.clip(mean[:, 0] + axis * proj.min(1, keepdims=True) + 0.5, 0, 255))
        sel, err = wahl(bl, c0, c1)
        for _ in range(runden):
            a = W0[sel]                                              # N,16
            b = 1 - a
            aa, bb, ab = (a * a).sum(1), (b * b).sum(1), (a * b).sum(1)
            det = aa * bb - ab * ab
            ok = det > 1e-6
            ax, bx = (a[..., None] * bl).sum(1), (b[..., None] * bl).sum(1)
            dn = np.where(ok, det, 1)[:, None]
            n0 = dds._to565(np.clip((ax * bb[:, None] - bx * ab[:, None]) / dn + 0.5, 0, 255))
            n1 = dds._to565(np.clip((bx * aa[:, None] - ax * ab[:, None]) / dn + 0.5, 0, 255))
            s2, e2 = wahl(bl, n0, n1)
            besser = ok & (e2 < err)
            c0, c1 = np.where(besser, n0, c0), np.where(besser, n1, c1)
            sel, err = np.where(besser[:, None], s2, sel), np.where(besser, e2, err)
        swap = c0 < c1                                              # 4-Farben-Modus: c0 > c1; Auswahl mittauschen
        c0, c1 = np.where(swap, c1, c0), np.where(swap, c0, c1)
        sel = np.where(swap[:, None], np.array([1, 0, 3, 2])[sel], sel).astype(np.uint32)
        sel[c0 == c1] = 0
        out[s:s + teil, 0] = c0.astype(np.uint32) | (c1.astype(np.uint32) << 16)
        out[s:s + teil, 1] = (sel << (2 * np.arange(16, dtype=np.uint32))).sum(1).astype(np.uint32)
    return out.astype("<u4").tobytes()


def dds_fein(img):
    alt = dds.bc1_encode
    dds.bc1_encode = _bc1_fein
    try:
        return dds.dds_bc1(img)
    finally:
        dds.bc1_encode = alt


# Feinzone (landmarks.FEINZONE, Netze *_fein): dort hängt Laub oft an Mauern -> zusätzlich je Dreieck alles, was
# nicht rötlich ist (G > R·a) oder dunkel und nicht rötlich (Helligkeit < b und R < G·1.08), danach Splitter < c Dreiecke.
FEIN = (1.04, 45.0, 60)                 # gemessen 9.12.: Mauern R/G Median 1,05, Feinzone 0,80 (meist Laub)


def fein_laub(P, T, c, fein):
    """-> Maske der Feinzonen-Dreiecke, die als Laub/Schattenlaub wegfallen."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    hell = c @ np.array([0.3, 0.59, 0.11], np.float32)
    weg = fein & ((c[:, 1] > c[:, 0] * FEIN[0]) | ((hell < FEIN[1]) & (c[:, 0] < c[:, 1] * 1.08)))
    rest = np.flatnonzero(fein & ~weg)
    _, vid = np.unique(np.round(P / 0.02).astype(np.int64), axis=0, return_inverse=True)
    tv = vid.ravel()[T[rest]]
    M = coo_matrix((np.ones(tv.size, np.int32), (tv.ravel(), np.repeat(np.arange(len(rest)), 3)))).tocsr()
    nc, lab = connected_components(M.T @ M, directed=False)
    klein = np.bincount(lab, minlength=nc) < FEIN[2]
    weg[rest[klein[lab]]] = True
    print(f"Feinzone: {weg.sum()} von {fein.sum()} Dreiecken als Laub/Splitter entfernt")
    return weg


def baeume(P, T, U, tex, fein=None):
    """-> Maske der Dreiecke, die bleiben. P AC-Koordinaten (y oben), tex = verkleinerte Quelltextur (float)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = tex.shape[0]
    px = np.clip((U[T].mean(1) * n).astype(int), 0, n - 1)
    c = tex[px[:, 1], px[:, 0]]
    gruen = (c[:, 1] > c[:, 0] * GRUEN[0]) & (c[:, 1] > c[:, 2] * GRUEN[1])
    nr = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    A = np.linalg.norm(nr, axis=1) / 2
    flach = np.abs(nr[:, 1]) > 0.8 * np.maximum(2 * A, 1e-9)
    _, vid = np.unique(np.round(P / 0.02).astype(np.int64), axis=0, return_inverse=True)
    gi = np.flatnonzero(gruen)
    tv = vid.ravel()[T[gi]]
    M = coo_matrix((np.ones(tv.size, np.int32), (tv.ravel(), np.repeat(np.arange(len(gi)), 3)))).tocsr()
    nc, lab = connected_components(M.T @ M, directed=False)
    fl = np.bincount(lab, weights=A[gi], minlength=nc)
    ff = np.bincount(lab, weights=A[gi] * flach[gi], minlength=nc) / np.maximum(fl, 1e-9)
    weg = (fl >= BAUM_MIN_M2) & (ff < BAUM_FLACH)
    bleibt = np.ones(len(T), bool)
    bleibt[gi[weg[lab]]] = False
    z = P[T][:, :, 2].mean(1)
    rand = np.zeros(len(T), bool)
    for z0, z1 in RAND_Z:
        rand |= (z > z0) & (z < z1)
    rand &= (c[:, 0] < c[:, 1] * RAND_FARBE[0]) & (c @ np.array([0.3, 0.59, 0.11], np.float32) < RAND_FARBE[1])
    print(f"Rand: {(rand & bleibt).sum()} Dreiecke / {A[rand & bleibt].sum():.0f} m² dunkles Laub entfernt")
    bleibt &= ~rand
    if fein is not None and fein.any():
        bleibt &= ~fein_laub(P, T, c, fein)
    print(f"Bäume: {(~bleibt).sum()} Dreiecke / {A[~bleibt].sum():.0f} m² in {weg.sum()} Stücken entfernt "
          f"(grün insgesamt {A[gi].sum():.0f} m²)")
    return bleibt


def main():
    tex, mats, meshes, _ = kn5_read.read(ROH)
    src = Image.open(QUELLE).convert("RGB")
    klein = np.asarray(src.resize((2048, 2048), Image.BOX), np.float32)
    k = KN5("landmarks")
    for n, d in tex:
        if n.startswith(f"lm_{NAME}_"):
            assert n == f"lm_{NAME}_0.dds", n                       # der Scan hat genau eine Textur
            d = dds_fein(farbe(src))
        k.add_texture(n, d)
    for m in mats:
        werte = {"ksAmbient": 0.55, "ksDiffuse": 0.4, "ksSpecular": 0.0, "ksSpecularEXP": 1.0,
                 "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}
        if m["name"].startswith(f"lm_{NAME}_"):
            werte.update(LICHT)
        k.add_material(m["name"], m["shader"], werte, dict(m["tex"]))
    sch = [m for m in meshes if mats[m["mat"]]["name"].startswith(f"lm_{NAME}_")]
    P = np.concatenate([m["v"][:, :3] for m in sch]).astype(np.float64)
    U = np.concatenate([m["v"][:, 6:8] for m in sch])
    off = np.cumsum([0] + [len(m["v"]) for m in sch])
    T = np.concatenate([m["i"].astype(np.int64) + o for m, o in zip(sch, off)])
    fein = np.concatenate([np.full(len(m["i"]), "_fein" in m["name"]) for m in sch])
    bleibt = baeume(P, T, U, klein, fein)
    tn = np.cumsum([0] + [len(m["i"]) for m in sch])
    j = 0
    for m in meshes:
        tri = m["i"].astype(np.int64)
        if m in sch:
            tri = tri[bleibt[tn[j]:tn[j + 1]]]
            j += 1
        k.add_mesh(m["name"], m["v"][:, :3], tri, mats[m["mat"]]["name"], normals=m["v"][:, 3:6], uv=m["v"][:, 6:8],
                   lod_in=m["lod_in"], lod_out=m["lod_out"], cast_shadows=m["cast_shadows"])
    k.write(OUT)
    print(f"-> {OUT} ({OUT.stat().st_size / 1e6:.1f} MB; roh {ROH.stat().st_size / 1e6:.1f} MB)")


def probe():
    src = Image.open(QUELLE).convert("RGB")
    a = src.crop((4200, 4400, 5400, 5300))
    o = Image.new("RGB", (2400, 900))
    o.paste(a, (0, 0))
    o.paste(farbe(a), (1200, 0))
    o.save(BUILD / "perf" / "schloss_farbe.jpg", quality=90)
    print("->", BUILD / "perf" / "schloss_farbe.jpg")


if __name__ == "__main__":
    probe() if sys.argv[1:] == ["probe"] else main()
