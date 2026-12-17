"""Fotogrammetrie-Modelle (LAD BW, Sketchfab, CC BY-NC 4.0) als Landmarken einbauen.

Ablauf je Landmarke:
  1. OBJ laden (lokale Meter, Y oben, ohne Georeferenz)
  2. grob einpassen: Drehung/Spiegelung per Gittersuche, Verschiebung per Kreuzkorrelation des
     Höhenbilds (Modell-Oberfläche) gegen DOM1
  3. fein einpassen: Ähnlichkeitstransformation (Verschiebung, Drehung, Neigung, Maßstab) mit robuster
     Ausgleichung der Höhenabweichung nach oben zeigender Flächen gegen DOM1
  4. zuschneiden (Gebäude-Grundrisse LoD2 + Rand), Boden des Scans entfernen
  5. build/landmarks.kn5 schreiben; Ausschluss-Polygone für die LoD2-Optik nach data/landmarks/

python landmarks.py align NAME     -> data/landmarks/NAME_transform.json (+ Prüfwerte)
python landmarks.py build          -> build/landmarks.kn5 aus allen eingepassten Landmarken
"""
import json
import sys
from pathlib import Path

import numpy as np
import shapely
from PIL import Image
from scipy import ndimage, optimize, signal

from config import BUILD, DATA, ORIGIN_E, ORIGIN_N
from geo import sample

IMPORT = BUILD.parent / "import" / "sketchfab"
OUT = DATA / "landmarks"
BASE_H = 100.0

# Name -> (Ordner, ungefähres Zentrum UTM, Quellvermerk)
SITES = {
    "schloss_heidelberg": ("schloss_heidelberg", (479348, 5473141), "Schloss Heidelberg"),
    "michaelskloster": ("michaelskloster", (478745, 5474722), "Michaelskloster, Heidelberg"),
    "schloss_schwetzingen": ("schloss_schwetzingen", (468777, 5470256), "Schloss Schwetzingen"),
    "dilsberg": ("dilsberg", (488514, 5471847), "Mittelalterliche Stadtanlage, Dilsberg"),
    "eremitage_waghaeusel": ("eremitage_waghaeusel", (464233, 5455638), "Eremitage Waghäusel"),
}
# Der Schloss-Scan hat um die Gebäude eine fein
# aufgelöste Zone (Terrassen, Altan, Stückgarten, Futtermauern, Graben). Bisher blieb nur Grundriss + 4 m, den Rest
# zeichnete das Geländemodell (schwarze, verzogene Hänge). In der Feinzone bleiben jetzt zusätzlich steile Flächen
# (Mauern) und Flächen, die über dem DGM liegen (Terrassen, Brüstungen); Bodenflächen auf DGM-Höhe nicht (Gelände
# bleibt Fahrfläche). Feinzone = 5-m-Zellen mit mittlerer Dreiecksfläche < Schwelle (m²). Eigene Sichtweite.
FEINZONE = {"schloss_heidelberg": 0.6}
FEIN_LOD = 1500.0

# Abweichende Rohdaten: Hochachse z (neuere RealityCapture-Exporte), Maßstabssuche, Suchradius
OPTS = {
    "schloss_schwetzingen": dict(up="z", scales=(14, 15, 16, 17, 18, 19, 20, 22), search=300),
    "dilsberg": dict(search=500),
    "eremitage_waghaeusel": dict(up="z", scales=(8, 9, 10, 11, 12, 13, 14, 16), search=400),
}


# ---------------------------------------------------------------- OBJ
def load_obj(folder):
    src = next((IMPORT / folder / "src").glob("*.obj"))
    V, VT, F = [], [], []
    mats, cur, FM = {}, 0, []
    for ln in open(src, encoding="utf-8", errors="ignore"):
        if ln.startswith("v "):
            V.append(ln.split()[1:4])
        elif ln.startswith("vt "):
            VT.append(ln.split()[1:3])
        elif ln.startswith("f "):
            p = [q.split("/") for q in ln.split()[1:4]]
            F.append([int(q[0]) for q in p] + [int(q[1]) for q in p])
            FM.append(cur)
        elif ln.startswith("usemtl"):
            cur = mats.setdefault(ln.split(maxsplit=1)[1].strip(), len(mats))
    F = np.array(F, np.int64)
    fv, ft = F[:, :3] - 1, F[:, 3:] - 1
    # Texturen je Material aus der .mtl
    mtl = {}
    for mf in (IMPORT / folder / "src").glob("*.mtl"):
        name = None
        for ln in open(mf, encoding="utf-8", errors="ignore"):
            if ln.startswith("newmtl"):
                name = ln.split(maxsplit=1)[1].strip()
            elif ln.strip().startswith("map_Kd") and name:
                mtl[name] = IMPORT / folder / "src" / ln.split(maxsplit=1)[1].strip()
    tex = {i: mtl.get(n) for n, i in mats.items()} or {0: next((IMPORT / folder / "src").glob("*.jp*g"))}
    V = np.array(V, np.float64)
    if OPTS.get(folder, {}).get("up") == "z":             # (x, y, z_oben) -> (x, y_oben, z)
        V = np.stack([V[:, 0], V[:, 2], -V[:, 1]], 1)
    return dict(v=V, vt=np.array(VT, np.float64), fv=fv, ft=ft,
                fm=np.array(FM, np.int64), tex=tex)


def to_world(p, T):
    """lokal (x, y_oben, z) -> UTM (E, N, H) mit Parametern T."""
    s, th, ax, ay = T["scale"], np.radians(T["rot"]), np.radians(T["tilt_x"]), np.radians(T["tilt_y"])
    x, up, z = p[:, 0], p[:, 1], p[:, 2]
    h = -z if not T["mirror"] else z                       # lokale Horizontale (x, h)
    c, si = np.cos(th), np.sin(th)
    e = c * x - si * h
    n = si * x + c * h
    u = up + ax * e + ay * n                               # kleine Neigung (rad, linear)
    return np.stack([T["e0"] + s * e, T["n0"] + s * n, T["h0"] + s * u], 1)


# ---------------------------------------------------------------- Einpassen
def _dom(e0, n0, half):
    xs = np.arange(e0 - half, e0 + half) + 0.5
    ys = np.arange(n0 + half, n0 - half, -1) - 0.5
    X, Y = np.meshgrid(xs, ys)
    return sample(X.ravel(), Y.ravel(), src="dom", nan=True).reshape(X.shape), xs, ys


def _dsm(e, n, h, x0, y1, W, H):
    """Rasterisiert Punkte (max Höhe je 1-m-Zelle) in ein Gitter mit Ursprung (x0, oben y1)."""
    c = np.floor(e - x0).astype(int)
    r = np.floor(y1 - n).astype(int)
    ok = (c >= 0) & (c < W) & (r >= 0) & (r < H)
    g = np.full((H, W), -np.inf)
    np.maximum.at(g, (r[ok], c[ok]), h[ok])
    g[np.isinf(g)] = np.nan
    return g


def _hp(a, sigma=15):
    """Hochpass (Gebäude/Kanten) mit NaN-Behandlung."""
    m = np.isfinite(a)
    a0 = np.where(m, a, 0.0)
    w = ndimage.gaussian_filter(m.astype(float), sigma)
    lp = ndimage.gaussian_filter(a0, sigma) / np.maximum(w, 1e-6)
    return np.where(m, a - lp, 0.0), m.astype(float)


def coarse(obj, center, search=150, scales=(1.0,)):
    pts = obj["v"]
    sub = pts[np.random.default_rng(0).choice(len(pts), min(len(pts), 200000), replace=False)]
    half = int(search + np.ptp(pts[:, [0, 2]], 0).max() * max(scales) / 2 + 40)
    dom, xs, ys = _dom(center[0], center[1], half)
    D, Dm = _hp(dom)
    best = None
    for scale, mirror, rot in [(sc, m, r) for sc in scales for m in (False, True) for r in np.arange(0, 360, 3.0)]:
        if True:
            T = dict(scale=scale, rot=rot, tilt_x=0, tilt_y=0, mirror=mirror, e0=0.0, n0=0.0, h0=0.0)
            w = to_world(sub, T)
            x0, y1 = np.floor(w[:, 0].min()), np.ceil(w[:, 1].max())
            Wd, Hd = int(np.ceil(w[:, 0].max() - x0)) + 1, int(np.ceil(y1 - w[:, 1].min())) + 1
            M, Mm = _hp(_dsm(w[:, 0], w[:, 1], w[:, 2], x0, y1, Wd, Hd))
            # maskierte normierte Kreuzkorrelation
            num = signal.fftconvolve(D, M[::-1, ::-1], "valid")
            nrm = np.sqrt(signal.fftconvolve(D * D, Mm[::-1, ::-1], "valid") * (M * M).sum()) + 1e-9
            ncc = num / nrm
            k = np.unravel_index(np.argmax(ncc), ncc.shape)
            if best is None or ncc[k] > best[0]:
                # Gitterzelle k entspricht Verschiebung des Modellrasters auf das DOM-Raster
                de = xs[0] - 0.5 + k[1] - x0
                dn = ys[0] + 0.5 - k[0] - y1
                best = (float(ncc[k]), rot, mirror, de, dn, scale)
    score, rot, mirror, de, dn, scale = best
    T = dict(scale=float(scale), rot=float(rot), tilt_x=0.0, tilt_y=0.0, mirror=bool(mirror), e0=float(de),
             n0=float(dn), h0=0.0)
    w = to_world(sub, T)
    z = sample(w[:, 0], w[:, 1], src="dom", nan=True)
    T["h0"] = float(np.nanmedian(z - w[:, 2]))
    return T, score


def _up_points(obj, n=60000):
    v, f = obj["v"], obj["fv"]
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    nrm = np.cross(b - a, c - a)
    area = np.linalg.norm(nrm, axis=1) / 2
    up = nrm[:, 1] / np.maximum(2 * area, 1e-12)
    sel = np.where((np.abs(up) > 0.9) & (area > 0))[0]
    rng = np.random.default_rng(1)
    sel = rng.choice(sel, min(n, len(sel)), replace=False, p=area[sel] / area[sel].sum())
    return (a[sel] + b[sel] + c[sel]) / 3


def fine(obj, T):
    P = _up_points(obj)
    keys = ("e0", "n0", "h0", "rot", "tilt_x", "tilt_y", "scale")

    def res(x):
        t = dict(T, **dict(zip(keys, x)))
        w = to_world(P, t)
        z = sample(w[:, 0], w[:, 1], src="dom", nan=True)
        r = w[:, 2] - z
        return np.where(np.isfinite(r), r, 3.0)

    x0 = [T[k] for k in keys]
    lo = [x0[0] - 50, x0[1] - 50, x0[2] - 50, x0[3] - 10, -3, -3, x0[6] * 0.8]
    hi = [x0[0] + 50, x0[1] + 50, x0[2] + 50, x0[3] + 10, 3, 3, x0[6] * 1.25]
    sol = optimize.least_squares(res, x0, loss="soft_l1", f_scale=0.5, bounds=(lo, hi),
                                 x_scale=[1, 1, 1, 0.5, 0.2, 0.2, 0.01 * x0[6]], diff_step=1e-4)
    T2 = dict(T, **dict(zip(keys, map(float, sol.x))))
    r = res(sol.x)
    return T2, dict(median_abs=float(np.median(np.abs(r))), p90_abs=float(np.percentile(np.abs(r), 90)),
                    inlier_05=float(np.mean(np.abs(r) < 0.5)))


def align(name):
    folder, center, _ = SITES[name]
    obj = load_obj(folder)
    print(f"{name}: {len(obj['v'])} Vertices, {len(obj['fv'])} Dreiecke, "
          f"Ausdehnung {np.ptp(obj['v'], 0).round(1)}", flush=True)
    o = OPTS.get(name, {})
    T, score = coarse(obj, center, o.get("search", 150), o.get("scales", (1.0,)))
    print(f"grob: Drehung {T['rot']:.0f}°, gespiegelt {T['mirror']}, Maßstab {T['scale']}, NCC {score:.2f}, "
          f"Mitte E {T['e0']:.0f} N {T['n0']:.0f}", flush=True)
    for _ in range(2):
        T, q = fine(obj, T)
        print(f"fein: Drehung {T['rot']:.2f}°, Maßstab {T['scale']:.4f}, Neigung {T['tilt_x']:.4f}/"
              f"{T['tilt_y']:.4f}, Höhenabw. Median {q['median_abs']:.2f} m, 90% {q['p90_abs']:.2f} m, "
              f"<0,5 m {q['inlier_05']:.0%}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}_transform.json").write_text(json.dumps(dict(T, quality=q, ncc=score), indent=2))
    return T


def coverage(W, cell=2.0, erode=10.0):
    """Fläche, die der Scan sauber abdeckt (Raster der Vertices, Löcher gefüllt, Rand abgezogen)."""
    x0, y0 = W[:, 0].min(), W[:, 1].min()
    c = ((W[:, 0] - x0) / cell).astype(int)
    r = ((W[:, 1] - y0) / cell).astype(int)
    g = np.zeros((r.max() + 1, c.max() + 1), bool)
    g[r, c] = True
    g = ndimage.binary_closing(g, iterations=2)
    g = ndimage.binary_fill_holes(g)
    g = ndimage.binary_erosion(g, iterations=int(erode / cell))
    rr, cc = np.nonzero(g)
    boxes = shapely.box(x0 + cc * cell, y0 + rr * cell, x0 + (cc + 1) * cell, y0 + (rr + 1) * cell)
    return shapely.union_all(boxes)


def footprints(cov):
    """LoD2-Gebäude vollständig innerhalb der Scan-Abdeckung -> (Grundriss-Vereinigung, [(Kachel, bid)])."""
    from collections import defaultdict
    x0, y0, x1, y1 = cov.bounds
    polys, ids = [], []
    for ke in range(int(x0 // 1000), int(x1 // 1000) + 1):
        for kn in range(int(y0 // 1000), int(y1 // 1000) + 1):
            f = DATA / "lod2_npz" / f"{ke}_{kn}_v3.npz"
            if not f.exists():
                continue
            z = np.load(f, allow_pickle=True)
            per = defaultdict(list)
            for tri, b in zip(z["roofs"], z["roof_bid"]):
                p = shapely.Polygon(tri[:, :2])
                if p.area > 0.01:
                    per[int(b)].append(p.buffer(0.05))
            for b, ps in per.items():
                fp = shapely.union_all(ps)
                if str(z["func"][b]).startswith("53001"):
                    continue
                if cov.contains(fp):
                    polys.append(fp)
                    ids.append(((ke, kn), b))
    return shapely.union_all(polys) if polys else shapely.Polygon(), ids


def prepare(name, buffer=4.0):
    """Eingepasstes Modell zuschneiden -> dict(pos UTM, uv, idx, tex, hide-Polygon)."""
    folder, _, _ = SITES[name]
    T = json.loads((OUT / f"{name}_transform.json").read_text())
    obj = load_obj(folder)
    W = to_world(obj["v"], T)
    cov = coverage(W)
    fp, ids = footprints(cov)
    keep_area = fp.buffer(buffer).intersection(cov)
    fv = obj["fv"]
    a, b, c = W[fv[:, 0]], W[fv[:, 1]], W[fv[:, 2]]
    cen = (a + b + c) / 3
    nrm = np.cross(b - a, c - a)
    up = nrm[:, 2] / np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)
    inside = shapely.contains_xy(keep_area, cen[:, 0], cen[:, 1])
    dgm = sample(cen[:, 0], cen[:, 1])
    ground = (up > 0.7) & (np.abs(cen[:, 2] - dgm) < 1.5) & ~shapely.contains_xy(fp, cen[:, 0], cen[:, 1])
    sel = inside & ~ground
    zus = np.zeros(len(fv), bool)
    if name in FEINZONE:
        zone = feinzone(cen, np.linalg.norm(nrm, axis=1) / 2, FEINZONE[name])
        dz = cen[:, 2] - dgm
        zus = (shapely.contains_xy(zone, cen[:, 0], cen[:, 1]) & ~sel & np.isfinite(dz)
               & ((np.abs(up) < 0.5) | ((up >= 0.5) & (dz > 0.4)))
               & ~shapely.contains_xy(innenhof(fp), cen[:, 0], cen[:, 1]))     # im Hof nur Laubreste -> Pflaster
        print(f"  Feinzone {zone.area:.0f} m²: {zus.sum()} Dreiecke (Mauern/Terrassen) zusätzlich", flush=True)
        sel |= zus
    # lose Reste (abgeschnittene Baumkronen u. ä.) entfernen: Zusammenhangskomponenten < 1500 Dreiecke
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    t = np.where(sel)[0]
    e = np.concatenate([fv[t][:, [0, 1]], fv[t][:, [1, 2]]])
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(W), len(W)))
    _, lab = connected_components(g, directed=False)
    tl = lab[fv[t, 0]]
    cnt = np.bincount(tl)
    small = cnt[tl] < np.where(zus[t], 300, 1500)          # Mauerstücke der Feinzone hängen oft nur lose zusammen
    sel[t[small]] = False
    print(f"  {small.sum()} Dreiecke in {np.sum((cnt > 0) & (cnt < 1500))} losen Teilen entfernt", flush=True)
    print(f"{name}: Abdeckung {cov.area:.0f} m², {len(ids)} LoD2-Gebäude ersetzt ({fp.area:.0f} m²), "
          f"{sel.sum()} von {len(fv)} Dreiecken behalten ({ground.sum()} Boden entfernt)", flush=True)
    # Ecken mit (Vertex, UV)-Paaren entdoppeln
    corner = np.stack([fv[sel], obj["ft"][sel]], 2).reshape(-1, 2)
    uniq, inv = np.unique(corner, axis=0, return_inverse=True)
    pos = W[uniq[:, 0]]
    uv = obj["vt"][uniq[:, 1]].copy()
    uv[:, 1] = 1.0 - uv[:, 1]
    mats = obj["fm"][sel]
    return dict(pos=pos, uv=uv, idx=inv.reshape(-1, 3), mats=mats, tex=obj["tex"], hide=fp, ids=ids, zus=zus[sel])


def innenhof(fp):
    """Größte von Gebäuden umschlossene Fläche (Schlosshof) aus den Grundrissen (auch schlosshof.py)."""
    g = fp.buffer(8).buffer(-6)
    hull = shapely.union_all([shapely.Polygon(q.exterior) for q in getattr(g, "geoms", [g])])
    inn = hull.difference(fp.buffer(0.5))
    return max(getattr(inn, "geoms", [inn]), key=lambda q: q.area)


def feinzone(cen, area, schwelle, zelle=5.0):
    """Fein aufgelöster Bereich des Scans (größtes zusammenhängendes Stück, Löcher gefüllt) als UTM-Vieleck."""
    from rasterio import features as rfeat, transform as rtf
    e0, n1 = np.floor(cen[:, 0].min() / zelle) * zelle, np.ceil(cen[:, 1].max() / zelle) * zelle
    ix = ((cen[:, 0] - e0) // zelle).astype(int)
    iy = ((n1 - cen[:, 1]) // zelle).astype(int)
    S = np.zeros((iy.max() + 1, ix.max() + 1))
    C = np.zeros_like(S)
    np.add.at(S, (iy, ix), area)
    np.add.at(C, (iy, ix), 1)
    m = (C > 0) & (S / np.maximum(C, 1) < schwelle)
    m = ndimage.binary_fill_holes(ndimage.binary_closing(m, iterations=2))
    lab, n = ndimage.label(m)
    m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return shapely.union_all([shapely.geometry.shape(g) for g, _ in
                              rfeat.shapes(m.astype(np.uint8), mask=m, transform=rtf.from_origin(e0, n1, zelle, zelle))])


def build(names):
    from dds import dds_bc1
    from kn5 import KN5
    k = KN5("landmarks")
    hides = []
    for name in names:
        d = prepare(name)
        P = np.stack([d["pos"][:, 0] - ORIGIN_E, d["pos"][:, 2] - BASE_H, -(d["pos"][:, 1] - ORIGIN_N)], 1)
        for mi, tex in d["tex"].items():
            if not (d["mats"] == mi).any():
                continue
            tname = f"lm_{name}_{mi}.dds"
            img = Image.open(tex).convert("RGB")
            k.add_texture(tname, dds_bc1(img))
            mname = f"lm_{name}_{mi}"
            k.add_material(mname, "ksPerPixel",
                           {"ksAmbient": 0.55, "ksDiffuse": 0.4, "ksSpecular": 0.0, "ksSpecularEXP": 1.0,
                            "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": tname})
            for suf, wahl, lod in (("", ~d["zus"], 6000.0), ("_fein", d["zus"], FEIN_LOD)):
                tri = d["idx"][(d["mats"] == mi) & wahl]
                if len(tri) == 0:
                    continue
                used = np.unique(tri)
                remap = np.full(len(P), -1, np.int64)
                remap[used] = np.arange(len(used))
                # Dreiecke räumlich sortieren -> kompakte 65k-Teilstücke
                cen = P[tri].mean(1)
                order = np.lexsort((np.floor(cen[:, 2] / 60), np.floor(cen[:, 0] / 60)))
                k.add_mesh(f"lm_{name}_{mi}{suf}", P[used], remap[tri[order]], mname,
                           uv=d["uv"][used].astype(np.float32), lod_out=lod)
        hides.append(d["hide"])
        (OUT / f"{name}_hide.wkb").write_bytes(shapely.to_wkb(d["hide"]))
        # exakte LoD2-Gebäude, deren Optik build.py ausblendet (Kollision bleibt)
        (OUT / f"{name}_ids.json").write_text(json.dumps([[ke, kn, b] for (ke, kn), b in d["ids"]]))
    out = BUILD / "landmarks.kn5"
    k.write(out)
    print(f"-> {out} ({out.stat().st_size / 1e6:.1f} MB)")


def credits():
    return "3D-Scans: LAD BW (Landesamt für Denkmalpflege), CC BY-NC 4.0: " + ", ".join(
        SITES[n][2] for n in SITES if (OUT / f"{n}_hide.wkb").exists()) + "."


if __name__ == "__main__":
    if sys.argv[1] == "align":
        align(sys.argv[2])
    elif sys.argv[1] == "build":
        build(sys.argv[2:] or [n for n in SITES if (OUT / f"{n}_transform.json").exists()])
