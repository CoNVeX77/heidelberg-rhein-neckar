"""Baut build/trees.kn5: alle Bäume der Karte, Atlas einmal, Meshes je 2-km-Block (Sichtweite 750 m)."""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import shapely
from rasterio import features
from rasterio import transform as rtf
from shapely.geometry import box

from config import BUILD, E_MAX, E_MIN, N_MAX, N_MIN, tiles_2km

_W = {}


def _init():
    from roads import load_roads
    from shapely.strtree import STRtree
    roads = load_roads()
    _W["roads"], _W["tree"] = roads, STRtree([r["line"] for r in roads])


def _tile(t):
    import lod2
    import trees
    from build import to_ac
    from roads import ground_polygon
    ke, kn = t
    tb = box(ke * 1000, kn * 1000, ke * 1000 + 1000, kn * 1000 + 1000)
    cand = [_W["roads"][i] for i in _W["tree"].query(tb.buffer(150))]
    # Fahrbahnen inkl. Brücken (Bäume nie auf Brückendecks), ohne Tunnel (Wald über Tunneln bleibt)
    vis = [r for r in cand if not r.get("tunnel")]
    R = (shapely.union_all([shapely.buffer(r["line"], r["w"] / 2) for r in vis]).intersection(tb.buffer(130))
         if vis else None)
    import build
    tf = rtf.from_origin(ke * 1000, kn * 1000 + 1000, 1, 1)
    tmask = None                               # Feld-/Waldwege: nur Sperrfläche, kein "Straßennähe"-Gebiet
    ttree, tlines, _ = build._tracks()
    if ttree is not None:
        ti = ttree.query(tb.buffer(10))
        if len(ti):
            trk = shapely.union_all([shapely.buffer(tlines[i], 1.3) for i in ti]).intersection(tb)
            if not trk.is_empty:
                tmask = features.rasterize([trk], out_shape=(1000, 1000), transform=tf).astype(bool)
    for nm in ("stift_paved.wkb", "peterstal_paved.wkb", "feuerwache_paved.wkb",
               "rast_paved.wkb", "steinsberg_frei.wkb", "burgen_frei.wkb") + __import__("ns_burgen").frei_dateien():                                         # Rastanlagen (rastanlagen.py)          # keine Bäume auf Parkplätzen/Wendeflächen
        zp = BUILD.parent / "data" / "osm" / nm
        if zp.exists():
            zg = shapely.from_wkb(zp.read_bytes()).buffer(2).intersection(tb)
            if not zg.is_empty:
                zm = features.rasterize([zg], out_shape=(1000, 1000), transform=tf).astype(bool)
                tmask = zm if tmask is None else (tmask | zm)
    import ns_burgen                                               # keine Bäume im Neckar bei Neckarsteinach (nur mit Schalter)
    wf = ns_burgen.wasser_frei(tb)
    if not wf.is_empty:
        wm = features.rasterize([wf], out_shape=(1000, 1000), transform=tf).astype(bool)
        tmask = wm if tmask is None else (tmask | wm)
    import schleuse_guttenbach as SG                               # Schleusenkammern Guttenbach baumfrei
    sg = SG.flaeche().buffer(1.0).intersection(tb) if SG.AKTIV else shapely.Polygon()   # (nDOM über leerer Kammer)
    if not sg.is_empty:
        sm = features.rasterize([sg], out_shape=(1000, 1000), transform=tf).astype(bool)
        tmask = sm if tmask is None else (tmask | sm)
    import schleusen                                               # übrige Neckar-Schleusen-
    sk = schleusen.flaeche().buffer(1.0).intersection(tb)          # kammern baumfrei (nDOM-Bäume über den Kammern, vorher
    if not sk.is_empty:                                            # hinter der LoD2-Ringmauer)
        km = features.rasterize([sk], out_shape=(1000, 1000), transform=tf).astype(bool)
        tmask = km if tmask is None else (tmask | km)
    import rallye                                                  # Rallye-Strecken breiter baumfrei (rallye.py)
    rf = rallye.frei_flaeche()
    if rf is not None:
        rg = rf.intersection(tb)
        if not rg.is_empty:
            rm = features.rasterize([rg], out_shape=(1000, 1000), transform=tf).astype(bool)
            tmask = rm if tmask is None else (tmask | rm)
    import feldparkplatz                                           # Parkplatz im Handschuhsheimer Feld baumfrei
    fg = feldparkplatz.frei_flaeche().intersection(tb)
    if not fg.is_empty:
        fm = features.rasterize([fg], out_shape=(1000, 1000), transform=tf).astype(bool)
        tmask = fm if tmask is None else (tmask | fm)
    import sportzentrum                                            # Tartanbahn Sportzentrum Nord baumfrei
    sg = sportzentrum.frei_flaeche().intersection(tb)
    if not sg.is_empty:
        sm = features.rasterize([sg], out_shape=(1000, 1000), transform=tf).astype(bool)
        tmask = sm if tmask is None else (tmask | sm)
    sh = BUILD.parent / "data" / "landmarks" / "schloss_heidelberg_hide.wkb"
    if sh.exists():                                                # keine Bäume in Ruinen und Hof des Schlosses
        sg = shapely.from_wkb(sh.read_bytes()).buffer(8).buffer(-6)  # Gebäude zusammenschließen (+2 m), Hof füllen
        sg = shapely.union_all([shapely.Polygon(q.exterior) for q in getattr(sg, "geoms", [sg])]).intersection(tb)
        if not sg.is_empty:
            sm = features.rasterize([sg], out_shape=(1000, 1000), transform=tf).astype(bool)
            tmask = sm if tmask is None else (tmask | sm)
    import weisser_stein                                           # Gipfel baumfrei
    wsg = weisser_stein.frei_flaeche()
    if not wsg.is_empty and wsg.intersects(tb):
        wsm = features.rasterize([wsg.intersection(tb)], out_shape=(1000, 1000), transform=tf).astype(bool)
        tmask = wsm if tmask is None else (tmask | wsm)
    import bismarck_spawns                                         # Startplätze Bismarckplatz baumfrei
    bf = bismarck_spawns.frei_flaeche()
    if bf is not None:
        bg = bf.intersection(tb)
        if not bg.is_empty:
            bm = features.rasterize([bg], out_shape=(1000, 1000), transform=tf).astype(bool)
            tmask = bm if tmask is None else (tmask | bm)
    dp = BUILD.parent / "data" / "osm" / "drift_paved.wkb"         # keine Bäume auf dem Drift-Gelände
    if dp.exists():
        dg = shapely.from_wkb(dp.read_bytes()).buffer(3).intersection(tb)
        if not dg.is_empty:
            dm = features.rasterize([dg], out_shape=(1000, 1000), transform=tf).astype(bool)
            tmask = dm if tmask is None else (tmask | dm)
    # GP-Fahrbahn, Randsteine,
    # Boxengasse, Kies und Auslauf aus hockenheim_course.kn5 (+2 m) – die Fläche liegt nicht im Straßennetz
    hb = BUILD.parent / "data" / "osm" / "hockenheim_baumfrei.wkb"
    if hb.exists():
        hg = shapely.from_wkb(hb.read_bytes()).intersection(tb)
        if not hg.is_empty:
            hm = features.rasterize([hg], out_shape=(1000, 1000), transform=tf).astype(bool)
            tmask = hm if tmask is None else (tmask | hm)
    mask = (features.rasterize([R], out_shape=(1000, 1000), transform=tf).astype(bool)
            if R is not None and not R.is_empty else np.zeros((1000, 1000), bool))
    roofs = lod2.parse(ke, kn)["roofs"][:, :, :2]
    rclear = None                              # Abstand zur Fahrbahn über die Kachelgrenze hinweg (Rand RP m)
    if R is not None and not R.is_empty:
        from scipy import ndimage
        RP = 20
        mp = features.rasterize([R], out_shape=(1000 + 2 * RP, 1000 + 2 * RP),
                                transform=rtf.from_origin(ke * 1000 - RP, kn * 1000 + 1000 + RP, 1, 1)).astype(bool)
        if mp.any():
            rclear = ndimage.distance_transform_edt(~mp)[RP:-RP, RP:-RP]
    g = trees.tile_geometry(ke, kn, mask, roofs, to_ac, tmask, rclear)
    return t, g


def main():
    from kn5 import KN5
    import trees
    ext = "ext" in sys.argv                    # `python build_trees.py 8 ext` -> nur Erweiterungsblöcke
    from config import EXTRA_BLOCKS            # (Bonfeld/A 6) in eigene Datei trees_ext.kn5, trees.kn5 bleibt unberührt
    if ext:
        tiles = [(ke + de, kn + dn) for ke, kn in EXTRA_BLOCKS for de in (0, 1) for dn in (0, 1)]
    else:
        tiles = [(e, n) for e, n in ((ke + de, kn + dn) for ke, kn in tiles_2km(False) for de in (0, 1) for dn in (0, 1))
                 if E_MIN <= e < E_MAX and N_MIN <= n < N_MAX]
    k = KN5("trees_ext" if ext else "trees")
    if ext:                                    # Kronen nicht über den Ost-/Nordrand hinaus
        import ost_kante
        ost_kante.kappen(k)
    trees.material(k)
    water_mask = None
    if ext:
        import hd_neckar36
        water_kn5 = BUILD / 'neckar_water.kn5'
        if water_kn5.is_file():
            water_mask = hd_neckar36.river(water_kn5)
        else:
            print("P36: Neckar-Wasserfläche fehlt. Die Prüfung der B37-Baumstandorte entfällt.")
    t0, total = time.time(), 0
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 8, initializer=_init) as ex:
        for i, ((ke, kn), g) in enumerate(ex.map(_tile, tiles, chunksize=4), 1):
            if g is not None:
                if water_mask is not None and 504 <= ke <= 507 and 5467 <= kn <= 5468:
                    g = hd_neckar36.filter_tile(g, water_mask)
                    if g is None:
                        continue
                P, I, N, UV, n = g
                e2 = ke if ke % 2 == 1 else ke - 1
                n2 = kn if kn % 2 == 0 else kn - 1
                for mat, P2, I2, N2, UV2 in trees.aufteilen(P, I, N, UV):      # Höhenstufen (Wintermodus)
                    k.add_mesh(f"trees_{ke}_{kn}" + mat[5:], P2, I2, mat, normals=N2, uv=UV2, lod_out=1000.0,   # 750 -> 1000
                               group=f"trees_{e2}_{n2}")
                total += n
            if i % 100 == 0:
                print(f"{i}/{len(tiles)} Kacheln, {total:,} Bäume, {time.time()-t0:.0f}s", flush=True)
    out = BUILD / ("trees_ext.kn5" if ext else "trees.kn5")
    k.write(out)
    print(f"{total:,} Bäume -> {out} ({out.stat().st_size/1e6:.0f} MB)")


if __name__ == "__main__":
    main()
