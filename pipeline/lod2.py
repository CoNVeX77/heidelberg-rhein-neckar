"""LoD2-CityGML (LGL) -> Dreiecke für Wände und Dächer, gecacht als npz."""
import io
import zipfile

import mapbox_earcut as earcut
import numpy as np
from lxml import etree

from config import DATA, LOD2_DIR

CACHE = DATA / "lod2_npz"
NS_B = "http://www.opengis.net/citygml/building/1.0"
NS_G = "http://www.opengis.net/gml"
POS = f"{{{NS_G}}}posList"


def _zip_for(ke, kn):
    e2 = ke if ke % 2 == 1 else ke - 1
    n2 = kn if kn % 2 == 0 else kn - 1
    return LOD2_DIR / f"LoD2_32_{e2}_{n2}_2_bw.zip", f"LoD2_32_{ke}_{kn}_1_BW.gml"


def _datas(ke, kn):
    """GML-Inhalte der Kachel: zuerst BW (LGL), danach Nachbarländer.
    Reihenfolge ist wichtig – die Gebäudenummern der BW-Gebäude bleiben so unverändert."""
    out = []
    zp, inner = _zip_for(ke, kn)
    for z_path, name in ((zp, inner), (LOD2_DIR.parent / "lod2_nachbar" / f"LoD2_32_{ke}_{kn}_1_NB.zip",
                                       f"LoD2_32_{ke}_{kn}_1_NB.gml")):
        if not z_path.exists():
            continue
        with zipfile.ZipFile(z_path) as z:
            names = [n for n in z.namelist() if n.endswith(name)]
            if names:
                out.append(z.read(names[0]))
    return out


def _tris(coords):
    """Ring (Nx3, geschlossen) -> Dreiecke (Mx3x3)."""
    c = coords[:-1] if np.allclose(coords[0], coords[-1]) else coords
    if len(c) < 3:
        return np.zeros((0, 3, 3))
    if len(c) == 3:
        return c[None]
    n = np.cross(c, np.roll(c, -1, axis=0)).sum(0)          # Newell-Normale: robust auch bei konkaven Ringen
    if not np.any(n):
        return np.zeros((0, 3, 3))
    ax = int(np.argmax(np.abs(n)))
    keep = [i for i in range(3) if i != ax]
    p2 = c[:, keep].astype(np.float64)
    if n[ax] < 0:
        p2 = p2[:, ::-1]
    idx = earcut.triangulate_float64(p2, np.array([len(p2)], np.uint32)).reshape(-1, 3)
    tri = c[idx]
    # AC zeichnet nur Vorderseiten: jedes Dreieck muss wie das Polygon (CityGML: Normale nach außen) zeigen
    tn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = tn @ n < 0
    tri[flip] = tri[flip][:, ::-1]
    return tri


def parse(ke, kn):
    """-> dict(walls=(N,3,3), wall_bid=(N,), roofs=(M,3,3), roof_bid=(M,), centers=(B,2))"""
    CACHE.mkdir(parents=True, exist_ok=True)
    cp = CACHE / f"{ke}_{kn}_v3.npz"       # v3: Dreiecksausrichtung korrigiert
    if cp.exists():
        d = np.load(cp)
        return {k: d[k] for k in d.files}
    zp, inner = _zip_for(ke, kn)
    empty = dict(walls=np.zeros((0, 3, 3)), wall_bid=np.zeros(0, int),
                 roofs=np.zeros((0, 3, 3)), roof_bid=np.zeros(0, int), centers=np.zeros((0, 2)),
                 func=np.zeros(0, "U12"))
    datas = _datas(ke, kn)
    if not datas:
        return empty
    walls, wbid, roofs, rbid, centers, funcs = [], [], [], [], [], []
    bid = 0
    for _, el in (ev for data in datas for ev in etree.iterparse(io.BytesIO(data), tag=f"{{{NS_B}}}Building", huge_tree=True)):
        if el.getparent() is not None and el.getparent().tag == f"{{{NS_B}}}consistsOfBuildingPart":
            continue
        fe = el.find(f"{{{NS_B}}}function")
        if fe is None:
            fe = next(el.iter(f"{{{NS_B}}}function"), None)
        func = fe.text.strip() if fe is not None and fe.text else ""
        pts_all = []
        for kind, out, ob in (("WallSurface", walls, wbid), ("RoofSurface", roofs, rbid)):
            for surf in el.iter(f"{{{NS_B}}}{kind}"):
                for pl in surf.iter(POS):
                    a = np.array(pl.text.split(), np.float64).reshape(-1, 3)
                    t = _tris(a)
                    if len(t):
                        out.append(t)
                        ob.append(np.full(len(t), bid))
                        pts_all.append(a[:, :2])
        if pts_all:
            centers.append(np.vstack(pts_all).mean(0))
            funcs.append(func)
            bid += 1
        el.clear()
    res = dict(
        walls=np.vstack(walls) if walls else empty["walls"],
        wall_bid=np.concatenate(wbid) if wbid else empty["wall_bid"],
        roofs=np.vstack(roofs) if roofs else empty["roofs"],
        roof_bid=np.concatenate(rbid) if rbid else empty["roof_bid"],
        centers=np.array(centers) if centers else empty["centers"],
        func=np.array(funcs, "U12") if funcs else empty["func"],
    )
    np.savez(cp, **res)
    return res


def closures(ke, kn):
    """ClosureSurface (Trenn-/Brandwände zwischen Gebäuden und Gebäudeteilen) -> dict(walls, wall_bid).

    Gebäudenummern (bid) exakt wie parse(), damit alle bid-basierten Daten (Farben, Landmarken) gültig bleiben.
    Eigener Cache, der v2-Cache bleibt unverändert.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    cp = CACHE / f"{ke}_{kn}_cl3.npz"
    if cp.exists():
        d = np.load(cp)
        return {k: d[k] for k in d.files}
    empty = dict(walls=np.zeros((0, 3, 3)), wall_bid=np.zeros(0, int))
    datas = _datas(ke, kn)
    if not datas:
        return empty
    walls, wbid = [], []
    bid = 0
    for _, el in (ev for data in datas for ev in etree.iterparse(io.BytesIO(data), tag=f"{{{NS_B}}}Building", huge_tree=True)):
        if el.getparent() is not None and el.getparent().tag == f"{{{NS_B}}}consistsOfBuildingPart":
            continue
        counted = False
        for kind in ("WallSurface", "RoofSurface"):           # gleiche Zählregel wie parse()
            for surf in el.iter(f"{{{NS_B}}}{kind}"):
                for pl in surf.iter(POS):
                    if len(_tris(np.array(pl.text.split(), np.float64).reshape(-1, 3))):
                        counted = True
                        break
                if counted:
                    break
            if counted:
                break
        if counted:
            for surf in el.iter(f"{{{NS_B}}}ClosureSurface"):
                for pl in surf.iter(POS):
                    t = _tris(np.array(pl.text.split(), np.float64).reshape(-1, 3))
                    if len(t):
                        walls.append(t)
                        wbid.append(np.full(len(t), bid))
            bid += 1
        el.clear()
    W = np.vstack(walls) if walls else empty["walls"]
    B = np.concatenate(wbid) if wbid else empty["wall_bid"]
    if len(W):
        W, B = _orient_closures(W, B, parse(ke, kn)["roofs"])
    res = dict(walls=W, wall_bid=B)
    np.savez(cp, **res)
    return res


def _orient_closures(W, B, roofs, probe=1.0, tol=0.3):
    """Trennwände zur Seite mit dem niedrigeren Nachbardach drehen; beidseitig verdeckte verwerfen.

    CityGML orientiert ClosureSurfaces uneinheitlich (~50 % zeigen nach innen -> in AC unsichtbar).
    """
    import shapely
    tree = shapely.STRtree(shapely.polygons(roofs[:, :, :2])) if len(roofs) else None
    n = np.cross(W[:, 1] - W[:, 0], W[:, 2] - W[:, 0])
    n[:, 2] = 0
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-6
    n[ok] /= ln[ok, None]
    cen = W.mean(1)
    top = W[:, :, 2].max(1)

    def height_at(pts):
        h = np.full(len(pts), -1e9)
        if tree is None:
            return h
        pi, ri = tree.query(shapely.points(pts), predicate="intersects")
        if len(pi) == 0:
            return h
        a, b, c = roofs[ri, 0], roofs[ri, 1], roofs[ri, 2]
        x, y = pts[pi, 0], pts[pi, 1]
        d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        good = np.abs(d) > 1e-9
        d = np.where(good, d, 1.0)
        l1 = ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / d
        l2 = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / d
        z = l1 * a[:, 2] + l2 * b[:, 2] + (1 - l1 - l2) * c[:, 2]
        np.maximum.at(h, pi[good], z[good])
        return h
    za = height_at(cen[:, :2] + n[:, :2] * probe)
    zb = height_at(cen[:, :2] - n[:, :2] * probe)
    hidden = ok & (za >= top - tol) & (zb >= top - tol)
    flip = ok & (zb < za)                      # Rückseite ist freier -> umdrehen
    W = W.copy()
    W[flip] = W[flip][:, ::-1]
    keep = ok & ~hidden
    return W[keep], B[keep]


if __name__ == "__main__":
    import sys
    import time
    t = time.time()
    r = parse(int(sys.argv[1]), int(sys.argv[2]))
    print({k: v.shape for k, v in r.items()}, f"{time.time()-t:.1f}s")
