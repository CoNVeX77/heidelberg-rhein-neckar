"""Tankstellen (Zapfsäulen, Markenblende, ggf. Dach) und Bahnsteige -> build/sites.kn5

Tankstellen: data/osm/fuel_sites.pkl (paved.py). Vorhandene LoD2-Überdachungen (51009_1610) baut build.py offen
mit Stützen; hier kommen Zapfinseln darunter und eine Blende in Markenfarbe dazu. Ohne LoD2-Dach: einfaches
Standarddach 14 × 8 m. Bahnsteige: OSM-Flächen (railway/public_transport=platform) als erhöhte Platten.

python sites.py   (nach dem Blockbau, braucht die LoD2-Caches v3)
"""
import pickle

import mapbox_earcut as earcut
import numpy as np
import shapely

import lod2
import textures
from config import BUILD, OSM_DIR
from geo import sample
from kn5 import KN5
from roads import load_roads

BRANDS = {"aral": (0, 92, 170), "shell": (250, 205, 20), "esso": (215, 35, 45), "total": (225, 45, 40),
          "jet": (250, 220, 30), "agip": (250, 210, 30), "eni": (250, 210, 30), "avia": (215, 35, 45),
          "hem": (20, 110, 70), "omv": (0, 80, 160), "bft": (30, 60, 140), "star": (215, 35, 40),
          "": (225, 225, 225)}
LOD = 500.0
# True -> tankstellen.py (Zapfsäulen mit
# Form, Inseln parallel zur Durchfahrt, Leuchtfelder, Preismast, Rastanlagen A 5/A 6 …); False -> alter Stil, erzeugt
# build/sites.kn5 byteweise wie vorher.
SCHOEN = True
ALT_BEHALTEN = True


def brand_color(b):
    b = (b or "").lower()
    for key, col in BRANDS.items():
        if key and key in b:
            return key, col
    return "neutral", BRANDS[""]


class Acc:
    def __init__(self):
        self.V, self.T, self.n = [], [], 0

    def add(self, V, T):
        self.V.append(np.asarray(V, float))
        self.T.append(np.asarray(T, int) + self.n)
        self.n += len(V)

    def flush(self, k, name, mat, to_ac, lod=LOD, **kw):
        if not self.V:
            return
        V, T = np.vstack(self.V), np.vstack(self.T)
        k.add_mesh(name, to_ac(V[:, 0], V[:, 1], V[:, 2]), T, mat, lod_out=lod, group=name, **kw)


def obox(acc, c, t, hl, hw, z0, z1):
    """orientierter Quader (Mittelpunkt c, Längsachse t), Flächen nach außen."""
    c, t = np.asarray(c, float), np.asarray(t, float)
    r = np.array([t[1], -t[0]])
    P = np.array([np.r_[c + t * a * hl + r * b * hw, z] for z in (z0, z1) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    T = np.array([(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
                  (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)])
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    flip = (fn * (P[T].mean(1) - P.mean(0))).sum(1) < 0
    T[flip] = T[flip][:, ::-1]
    acc.add(P, T)


def band(acc, ring, z0, z1):
    """senkrechtes Band um einen geschlossenen Ring (beidseitig sichtbar)."""
    ring = np.asarray(ring, float)
    n = len(ring)
    V = np.vstack([np.column_stack([ring, np.full(n, z0)]), np.column_stack([ring, np.full(n, z1)])])
    T = []
    for i in range(n):
        j = (i + 1) % n
        T += [(i, j, n + j), (i, n + j, n + i), (n + j, j, i), (n + i, n + j, i)]
    acc.add(V, T)


def _canopy_from_lod2(g):
    """größte LoD2-Überdachung in der Tankstellenfläche -> (Rechteck 4x2, Unterkante, Boden) oder None."""
    x0, y0, x1, y1 = g.bounds
    best = None
    area_g = g.buffer(6)
    for ke in range(int(x0 // 1000), int(x1 // 1000) + 1):
        for kn in range(int(y0 // 1000), int(y1 // 1000) + 1):
            b = lod2.parse(ke, kn)
            if len(b["centers"]) == 0:
                continue
            fu = b["func"].astype(str)
            for i in np.where(fu == "51009_1610")[0]:
                if not shapely.contains_xy(area_g, b["centers"][i, 0], b["centers"][i, 1]):
                    continue
                rr = b["roofs"][b["roof_bid"] == i]
                if len(rr) == 0:
                    continue
                fp = shapely.union_all([shapely.Polygon(t[:, :2]).buffer(0.05) for t in rr])
                if fp.area < 30:
                    continue
                if best is None or fp.area > best[0]:
                    wz = b["walls"][b["wall_bid"] == i][:, :, 2]
                    ground = float(wz.min()) if len(wz) else float(rr[:, :, 2].min()) - 5.0
                    best = (fp.area, np.array(fp.minimum_rotated_rectangle.exterior.coords)[:4],
                            float(rr[:, :, 2].min()), float(rr[:, :, 2].max()), ground)
    return best


def _earcut(poly):
    rings = [np.array(poly.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in poly.interiors]
    pts = np.vstack(rings)
    ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
    return pts, earcut.triangulate_float64(pts, ends).reshape(-1, 3)


def _quality_tris(poly, max_area=20.0):
    """Ohrenschnitt erzeugte bei langen, verwinkelten Bahnsteigen bis 260 m lange Splitter-Dreiecke
    (Physikfläche 1ROAD_bahnsteig; Autos wurden dort hochgeschleudert). Jetzt Qualitäts-
    triangulierung mit Flächen-/Winkelgrenze; nur Dreiecke im Polygon."""
    import triangle as tr
    rings = [np.array(poly.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in poly.interiors]
    pts, segs, off = [], [], 0
    for r in rings:
        n = len(r)
        pts.append(r)
        segs.append(np.column_stack([np.arange(n), (np.arange(n) + 1) % n]) + off)
        off += n
    d = {"vertices": np.vstack(pts), "segments": np.vstack(segs)}
    holes = [np.array(shapely.Polygon(r).representative_point().coords[0]) for r in rings[1:]]
    if holes:
        d["holes"] = np.array(holes)
    t = tr.triangulate(d, f"pq25a{max_area}")
    V, T = t["vertices"], t["triangles"]
    c = V[T].mean(1)
    keep = shapely.contains_xy(poly, c[:, 0], c[:, 1])
    return V, T[keep]


def platform_clearance(roads):
    """Road footprints by level, including the driving surface at way ends."""
    layers = {}
    for road in roads:
        if road["tunnel"]:
            continue
        footprint = road["line"].buffer(road["w"] / 2 + 0.12, quad_segs=4)
        layers.setdefault(int(road.get("layer") or 0), []).append(footprint)
    return {level: shapely.STRtree(shapes) for level, shapes in layers.items()}


def main(out=BUILD / "sites.kn5"):
    from build import to_ac
    roads = {int(r["id"]): r for r in load_roads()}
    k = KN5("sites")
    k.add_texture("concrete.dds", textures.concrete_dds())
    mats = {"site_concrete": (150, 150, 146), "site_pump": (232, 232, 228), "site_dark": (40, 42, 46),
            "site_roof": (238, 238, 236)}
    cols = {}
    for name, col in mats.items():
        k.add_texture(f"{name}.dds", textures.flat_dds(col))
        k.add_material(name, "ksPerPixel", {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.1,
                                            "ksSpecularEXP": 20.0, "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                       {"txDiffuse": f"{name}.dds"})
    base, pumps, dark, roof, cols_acc = Acc(), Acc(), Acc(), Acc(), Acc()
    fascia = {}
    sites = pickle.load(open(OSM_DIR / "fuel_sites.pkl", "rb")) if (OSM_DIR / "fuel_sites.pkl").exists() else []
    # nur Tankstellen im aktiven Kartengebiet (Nord-Erweiterung erst mit AC_NORD=1)
    from config import in_map
    sites = [s for s in sites if bool(in_map(*shapely.from_wkb(s["wkb"]).centroid.coords[0]))]
    n_lod2 = n_gen = 0
    # Zapfinseln und Dachstützen standen auf Durchfahrten (service-Wege unter dem
    # Dach) – mit Kollision. Insel quer verschieben, bis sie neben der Fahrbahn steht; findet sich kein Platz, entfällt sie.
    fahr = platform_clearance(roads.values()).get(0)
    n_shift = n_drop = 0

    def belegt(c, ax, hl, hw):
        if fahr is None:
            return False
        q_ = np.array([ax[1], -ax[0]])
        poly = shapely.Polygon([c + ax * a * hl + q_ * b * hw for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        return len(fahr.query(poly, predicate="intersects")) > 0
    schoen_stat = None
    if SCHOEN:
        import tankstellen

        def add_brand_material(key, col):
            k.add_texture(f"site_brand_{key}.dds", textures.flat_dds(col))
            k.add_material(f"site_brand_{key}", "ksPerPixel",
                           {"ksAmbient": 0.5, "ksDiffuse": 0.45, "ksSpecular": 0.2, "ksSpecularEXP": 25.0,
                            "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": f"site_brand_{key}.dds"})
        bab = tankstellen.autobahn_tankstellen(sites, list(roads.values()))
        schoen_stat = tankstellen.bauen(k, sites + bab, roads, to_ac, fahr, brand_color,
                                        {kk: v for kk, v in BRANDS.items() if kk} | {"neutral": BRANDS[""]},
                                        add_brand_material)
        schoen_stat["autobahn_neu"] = len(bab)
        # Stationen ohne Platz für ein neues Dach (LoD2-Klotz aus Dach und
        # Shop) bleiben im alten Stil stehen, statt ganz zu entfallen. ALT_BEHALTEN = False -> sie entfallen.
        kein_platz = {p_[0] for p_ in tankstellen.PROTO if p_[2] == "kein_platz"}
        sites_alt = [s for s in sites if s["id"] in kein_platz] if ALT_BEHALTEN else []
        schoen_stat["alt_behalten"] = len(sites_alt)
    else:
        sites_alt = sites
    for s in sites_alt:
        g = shapely.from_wkb(s["wkb"])
        key, col = brand_color(s["brand"])
        if key not in fascia:
            fascia[key] = Acc()
            k.add_texture(f"site_brand_{key}.dds", textures.flat_dds(col))
            k.add_material(f"site_brand_{key}", "ksPerPixel",
                           {"ksAmbient": 0.5, "ksDiffuse": 0.45, "ksSpecular": 0.2, "ksSpecularEXP": 25.0,
                            "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}, {"txDiffuse": f"site_brand_{key}.dds"})
        can = _canopy_from_lod2(g)
        if can is not None:
            _, rect, zlo, zhi, ground = can
            n_lod2 += 1
        else:                                               # Standarddach längs zur nächsten Straße
            c = np.array(s["xy"], float)
            r = roads.get(s["road"])
            if r is not None:
                sp = r["line"].project(shapely.Point(*c))
                a, b = r["line"].interpolate(max(0, sp - 2)), r["line"].interpolate(min(r["line"].length, sp + 2))
                t = np.array([b.x - a.x, b.y - a.y])
                t /= max(np.linalg.norm(t), 1e-9)
            else:
                t = np.array([1.0, 0.0])
            q = np.array([t[1], -t[0]])
            rect = np.array([c + t * 7 + q * 4, c - t * 7 + q * 4, c - t * 7 - q * 4, c + t * 7 - q * 4])
            ground = float(sample([c[0]], [c[1]])[0])
            zlo, zhi = ground + 4.8, ground + 5.3
            # Dachplatte + 4 Stützen
            V = np.vstack([np.column_stack([rect, np.full(4, zhi)]), np.column_stack([rect, np.full(4, zlo)])])
            T = [(0, 1, 2), (0, 2, 3), (2, 1, 0), (3, 2, 0), (4, 6, 5), (4, 7, 6), (5, 6, 4), (6, 7, 4)]
            roof.add(V, T)
            cen = rect.mean(0)
            for p in rect:
                d = cen - p
                for ein in (0.8, 1.6, 2.4, 3.2):                # Stütze nicht in einer Fahrbahn: weiter nach innen
                    pc = p + d / np.linalg.norm(d) * ein
                    if not belegt(pc, t, 0.3, 0.3):
                        obox(cols_acc, pc, t, 0.14, 0.14, ground - 0.5, zlo)
                        n_shift += ein > 0.8
                        break
                else:
                    n_drop += 1
            n_gen += 1
        # Markenblende rund ums Dach
        cen = rect.mean(0)
        ring = [p + (p - cen) / max(np.linalg.norm(p - cen), 1e-6) * 0.08 for p in rect]
        band(fascia[key], ring, zlo - 0.05, max(zhi, zlo + 0.6) + 0.1)
        # Zapfinseln entlang der Längsachse
        e1, e2 = rect[1] - rect[0], rect[2] - rect[1]
        ax, L = (e1, np.linalg.norm(e1)) if np.linalg.norm(e1) >= np.linalg.norm(e2) else (e2, np.linalg.norm(e2))
        ax = ax / max(L, 1e-9)
        n_isl = int(np.clip(round(L / 7.0), 1, 4))
        gz = float(sample([cen[0]], [cen[1]])[0])
        for i in range(n_isl):
            c = cen + ax * (i - (n_isl - 1) / 2) * min(7.0, (L - 4.0) / max(n_isl, 1))
            if belegt(c, ax, 1.85, 0.7):
                qa = np.array([ax[1], -ax[0]])
                for dq in (0.6, -0.6, 1.2, -1.2, 1.8, -1.8, 2.4, -2.4, 3.0, -3.0, 3.6, -3.6, 4.2, -4.2):
                    if not belegt(c + qa * dq, ax, 1.85, 0.7):
                        c = c + qa * dq
                        n_shift += 1
                        break
                else:
                    n_drop += 1
                    continue
            obox(base, c, ax, 1.7, 0.55, gz - 0.3, gz + 0.14)
            for o in (-0.8, 0.8):
                obox(pumps, c + ax * o, ax, 0.28, 0.2, gz + 0.14, gz + 1.75)
                obox(dark, c + ax * o, ax, 0.285, 0.205, gz + 1.15, gz + 1.5)

    if not SCHOEN:
        print(f"Tankstellen: {n_shift} Zapfinseln/Stützen aus einer Fahrbahn verschoben, {n_drop} ohne Platz weggelassen")
    # Bahnsteige
    A = pickle.load(open(OSM_DIR / "areas.pkl", "rb"))
    clearance = platform_clearance(roads.values())
    ptop, pside = Acc(), Acc()
    n_plat = 0
    for rec in A.get("platform", []):
        if rec.get("layer", "").startswith("-") or rec.get("covered") == "yes":
            continue
        g = shapely.from_wkb(rec["wkb"])
        # Platform vertices are placed on DGM terrain even for elevated OSM
        # records. Protect both the generated ground level and the tagged level.
        for level in sorted({0, int(rec.get("layer") or 0)}):
            tree = clearance.get(level)
            if tree is None:
                continue
            hits = tree.query(g, predicate="intersects")
            if len(hits):
                g = shapely.make_valid(g).difference(shapely.union_all(tree.geometries.take(hits)))
        for poly in getattr(g, "geoms", [g]):
            if poly.geom_type != "Polygon" or poly.area < 15:
                continue
            poly = shapely.segmentize(poly.simplify(0.05), 6.0)
            h = 0.76 if poly.area > 600 else 0.28
            try:
                pts, tri = _quality_tris(poly)
            except Exception:
                continue
            if len(tri) == 0:
                continue
            z = sample(pts[:, 0], pts[:, 1], nan=True)
            if not np.all(np.isfinite(z)):
                continue
            V = np.column_stack([pts, z + h])
            fn = np.cross(V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]])
            tri = np.where((fn[:, 2] < 0)[:, None], tri[:, ::-1], tri)
            ptop.add(V, tri)
            for ring in [poly.exterior] + list(poly.interiors):
                rc = np.array(ring.coords)[:-1]
                zr = sample(rc[:, 0], rc[:, 1])
                n = len(rc)
                Vs = np.vstack([np.column_stack([rc, zr - 0.3]), np.column_stack([rc, zr + h])])
                Ts = []
                for i in range(n):
                    j = (i + 1) % n
                    Ts += [(i, j, n + j), (i, n + j, n + i), (n + j, j, i), (n + i, n + j, i)]
                pside.add(Vs, Ts)
            n_plat += 1

    if not SCHOEN:
        base.flush(k, "site_base", "site_concrete", to_ac, cast_shadows=False)
        pumps.flush(k, "1WALL_pump", "site_pump", to_ac, cast_shadows=True)
        dark.flush(k, "site_pumpface", "site_dark", to_ac, cast_shadows=False)
        roof.flush(k, "site_roof", "site_roof", to_ac, cast_shadows=True)
        cols_acc.flush(k, "1WALL_fuelcol", "site_concrete", to_ac, cast_shadows=True)
        for key, acc in fascia.items():
            acc.flush(k, f"site_fascia_{key}", f"site_brand_{key}", to_ac, lod=900.0, cast_shadows=False)
    else:
        base.flush(k, "site_base_alt", "site_concrete", to_ac, cast_shadows=False)
        pumps.flush(k, "1WALL_pumpalt", "site_pump", to_ac, cast_shadows=True)
        dark.flush(k, "site_pumpface_alt", "site_dark", to_ac, cast_shadows=False)
        roof.flush(k, "site_roof_alt", "site_roof", to_ac, cast_shadows=True)
        cols_acc.flush(k, "1WALL_fuelcolalt", "site_concrete", to_ac, cast_shadows=True)
        for key, acc in fascia.items():
            acc.flush(k, f"site_fascia_alt_{key}", f"site_brand_{key}", to_ac, lod=900.0, cast_shadows=False)
        print("Tankstellen (schön):", schoen_stat)
    ptop.flush(k, "1ROAD_bahnsteig", "site_concrete", to_ac, cast_shadows=False)
    pside.flush(k, "1WALL_bahnsteig", "site_concrete", to_ac, cast_shadows=False)
    k.write(out)
    print(f"{len(sites)} Tankstellen ({n_lod2} mit LoD2-Dach, {n_gen} mit Standarddach), {n_plat} Bahnsteige "
          f"-> {out} ({out.stat().st_size / 1e6:.1f} MB)")


def ext_config():
    """CSP-Abschnitte für make_track.write_ext_config: Leuchtfelder der Tankstellen nachts (nur im neuen Stil)."""
    if not SCHOEN:
        return ""
    import tankstellen
    return tankstellen.ext_config()


if __name__ == "__main__":
    main()
