"""Stützmauern aus OpenStreetMap als Geländekante im Blockbau.

Anlass: Fotos von der Neuenheimer Landstraße (referenz/2026-12-01_neuenheim, 16–22): bergseitig steht direkt
hinter dem Gehweg eine 3–8 m hohe Mauer aus rotem Sandstein, darüber liegen die Terrassen mit den Häusern. Im Modell
verschmierte das geglättete Geländenetz diese Stufe zu einer 6 m breiten Rasenböschung.

Jetzt: `barrier=retaining_wall` aus OSM wird je Stützpunkt an die Stufe im Geländemodell (DGM1, ungeglättet) geschoben;
ein 0,6 m breiter Streifen entlang der Mauer wird Teil der Triangulierung (wie Feldwege). Seine talseitigen Punkte
bekommen die Höhe unten, die bergseitigen die Höhe oben; freies Gelände daneben wird auf die jeweilige Ebene gezogen.
Der Streifen selbst ist die Mauer: Netz `1WALL_mauer_…` (fest, Sandstein-Textur).

    python stuetzmauern.py scan      # OSM-Extrakt -> data/osm/stuetzmauern.pkl (ganze Karte, einige Minuten)
    python stuetzmauern.py liste     # Mauern im aktiven Gebiet: Länge, Stufenhöhe, betroffene Blöcke

Gebaut wird nur im Gebiet AKTIV (Pilot: Neuenheimer Landstraße, Block 477_5472). Erweitern: AKTIV vergrößern,
betroffene Blöcke neu bauen (`liste` nennt sie). Daten: (c) OpenStreetMap-Mitwirkende, ODbL; Höhen LGL BW.
"""
import pickle
import sys

import numpy as np
import shapely

from config import E_MIN, E_MAX, N_MIN, N_MAX, OSM_DIR

FILE = OSM_DIR / "stuetzmauern.pkl"
# Pilot: 45 m beiderseits der Neuenheimer Landstraße (Achse vereinfacht). Schloss- und Kaimauern am Südufer bleiben außen vor.
AKTIV = shapely.LineString([(477756, 5473471), (477909, 5473479), (478113, 5473477), (478205, 5473492), (478348, 5473533),
                            (478448, 5473569), (478590, 5473602), (478699, 5473633), (478929, 5473662)]).buffer(45)
HALF = 0.3            # halbe Breite des Mauerstreifens (Anzug der Mauer)
STEP = 2.0            # Abstand der Stützpunkte entlang der Mauer
MIN_H = 1.0           # niedrigere Stufen bleiben Böschung
SNAP = 2.5            # so weit darf die OSM-Linie quer zur Stufe im Geländemodell verschoben werden
REACH = 3.0           # freies Gelände bis hier wird auf die Ebene unten/oben gezogen
MATERIAL = "mauer_sandstein"
# Zufahrt Adenauerplatz (Weg 24635975) –
# bergseitig (Süd) steigt das DGM 2–4 m neben dem Fahrbahnrand um 3–8 m; ohne OSM-Mauer wurde daraus eine steile
# Rasenböschung, über die der Gehweg hochlief. Von Hand gesetzte Mauerlinien laufen wie OSM-Mauern durch _runs
# (an die DGM-Stufe geschoben, nur wo die Stufe >= MIN_H), gelten aber auch außerhalb von AKTIV.
EXTRA = [
    {"id": -24635975, "xy": [(477826.0, 5472728.7), (477908.0, 5472728.8)]},   # Gaisbergtunnel West, Südseite bis ins Portal
    {"id": -24635976, "xy": [(477898.8, 5472739.4), (477908.0, 5472739.5)]},   # Nordseite, erst hinter der Hofzufahrt (Weg 670075616)
]

_CACHE = {}


def scan():
    import osmium
    from pyproj import Transformer

    tr = Transformer.from_crs(4326, 25832, always_xy=True)
    inv = Transformer.from_crs(25832, 4326, always_xy=True)
    lo = inv.transform(E_MIN * 1000 - 2000, N_MIN * 1000 - 2000)
    hi = inv.transform(E_MAX * 1000 + 2000, N_MAX * 1000 + 2000)
    out = []

    class H(osmium.SimpleHandler):
        def way(self, w):
            if w.tags.get("barrier") != "retaining_wall":
                return
            try:
                ll = np.array([(n.lon, n.lat) for n in w.nodes])
            except Exception:  # noqa: BLE001
                return
            if len(ll) < 2 or ll[:, 0].max() < lo[0] or ll[:, 0].min() > hi[0] or ll[:, 1].max() < lo[1] or ll[:, 1].min() > hi[1]:
                return
            x, y = tr.transform(ll[:, 0], ll[:, 1])
            out.append({"id": w.id, "xy": np.column_stack([x, y]), "tags": dict(w.tags)})

    H().apply_file(str(OSM_DIR / "karlsruhe-regbez.osm.pbf"), locations=True)
    pickle.dump(out, open(FILE, "wb"))
    L = sum(shapely.LineString(w["xy"]).length for w in out)
    print(f"{len(out)} Stützmauern, {L / 1000:.1f} km -> {FILE}")


def _runs():
    """Mauerstücke im aktiven Gebiet: je Stück Stützpunkte an der Geländestufe, Bergrichtung, Höhe unten/oben."""
    if "runs" in _CACHE:
        return _CACHE["runs"]
    from scipy import ndimage

    import geo
    runs = []
    if FILE.exists():
        for w in pickle.load(open(FILE, "rb")) + [dict(e, manual=True) for e in EXTRA]:
            g = shapely.LineString(w["xy"])
            if g.length < 6 or not (w.get("manual") or g.intersects(AKTIV)):
                continue
            if not w.get("manual"):
                g = g.intersection(AKTIV)
            if g.geom_type != "LineString":
                g = max(getattr(g, "geoms", [g]), key=lambda q: q.length)
            if g.geom_type != "LineString" or g.length < 6:
                continue
            d = np.arange(0.0, g.length + 1e-6, STEP)
            if g.length - d[-1] > 0.5:
                d = np.r_[d, g.length]
            pts = np.array([g.interpolate(x).coords[0] for x in d])
            tv = np.gradient(pts, axis=0)
            tv /= np.maximum(np.linalg.norm(tv, axis=1, keepdims=True), 1e-9)
            nv = np.column_stack([-tv[:, 1], tv[:, 0]])
            offs = np.arange(-SNAP - 1.0, SNAP + 1.01, 0.5)
            prof = np.array([geo.sample(pts[:, 0] + o * nv[:, 0], pts[:, 1] + o * nv[:, 1]) for o in offs]).T   # (n, m)
            # Bergseite: wohin das Gelände über die ganze Linie gesehen steigt (einheitlich je Mauer)
            if np.median(prof[:, -3:].mean(1) - prof[:, :3].mean(1)) < 0:
                nv, prof = -nv, prof[:, ::-1]
            # Lage der Stufe: größter Höhensprung über 1 m, entlang der Mauer geglättet
            jump = prof[:, 2:] - prof[:, :-2]
            k0 = int(round(1.0 / 0.5)) - 1
            jump = jump[:, k0:len(offs) - 2 - k0]
            o_j = offs[1:-1][k0:len(offs) - 2 - k0]
            sh = o_j[np.argmax(jump, axis=1)]
            sh = ndimage.median_filter(sh, size=7, mode="nearest")
            sh = ndimage.uniform_filter1d(sh, size=5, mode="nearest")
            q = pts + sh[:, None] * nv
            z_lo = np.minimum(geo.sample(q[:, 0] - 1.2 * nv[:, 0], q[:, 1] - 1.2 * nv[:, 1]),
                              geo.sample(q[:, 0] - 2.0 * nv[:, 0], q[:, 1] - 2.0 * nv[:, 1]))
            z_hi = np.maximum(geo.sample(q[:, 0] + 1.2 * nv[:, 0], q[:, 1] + 1.2 * nv[:, 1]),
                              geo.sample(q[:, 0] + 2.0 * nv[:, 0], q[:, 1] + 2.0 * nv[:, 1]))
            z_lo = ndimage.median_filter(z_lo, size=5, mode="nearest")
            z_hi = ndimage.median_filter(z_hi, size=5, mode="nearest")
            ok = (z_hi - z_lo) >= MIN_H
            ok = ndimage.binary_closing(ok, np.ones(3, bool)) & ((z_hi - z_lo) >= 0.6)
            lab, n = ndimage.label(ok)
            for i in range(1, n + 1):
                m = np.nonzero(lab == i)[0]
                if len(m) < 4:
                    continue
                qq = q[m]
                if shapely.LineString(qq).length < 6:
                    continue
                u = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(qq, axis=0), axis=1))]
                runs.append({"id": w["id"], "xy": qq, "nv": nv[m], "z_lo": z_lo[m], "z_hi": z_hi[m], "u": u,
                             "manual": bool(w.get("manual"))})
    runs += _front_runs(runs)
    _CACHE["runs"] = runs
    return runs


def _dop(x, y):
    """Luftbildfarbe (RGB, float) an Punkten."""
    from PIL import Image

    from config import DATA
    out = np.full((len(x), 3), 128.0)
    ex, ny = (x // 1000).astype(int), (y // 1000).astype(int)
    for e, n in {(int(a), int(b)) for a, b in zip(ex, ny)}:
        m = (ex == e) & (ny == n)
        for d in ("dop_hi", "dop"):
            f = DATA / d / f"{e}_{n}.jpg"
            if f.exists():
                if ("dop", e, n) not in _CACHE:
                    _CACHE[("dop", e, n)] = np.asarray(Image.open(f).convert("RGB"), float)
                im = _CACHE[("dop", e, n)]
                h, w = im.shape[:2]
                cx = np.clip(((x[m] - e * 1000) / 1000 * w).astype(int), 0, w - 1)
                cy = np.clip((((n + 1) * 1000 - y[m]) / 1000 * h).astype(int), 0, h - 1)
                out[m] = im[cy, cx]
                break
    return out


def _in_building(x, y):
    """Liegt der Punkt in einem LoD2-Gebäudegrundriss?"""
    import rasterio.transform as rtf
    from rasterio import features

    import lod2
    out = np.zeros(len(x), bool)
    ex, ny = (x // 1000).astype(int), (y // 1000).astype(int)
    for e, n in {(int(a), int(b)) for a, b in zip(ex, ny)}:
        m = (ex == e) & (ny == n)
        key = ("lod2", e, n)
        if key not in _CACHE:
            roofs = lod2.parse(e, n)["roofs"][:, :, :2]
            tf = rtf.from_origin(e * 1000, n * 1000 + 1000, 1, 1)
            _CACHE[key] = (features.rasterize(((shapely.Polygon(t), 1) for t in roofs), out_shape=(1000, 1000),
                                              transform=tf).astype(bool) if len(roofs) else np.zeros((1000, 1000), bool))
        bm = _CACHE[key]
        cc = np.clip((x[m] - e * 1000).astype(int), 0, 999)
        rr = np.clip(((n + 1) * 1000 - y[m]).astype(int), 0, 999)
        out[m] = bm[rr, cc]
    return out


# Straßenfronten: Sockel- und Gartenmauern, die nicht in OSM stehen, aus dem Oberflächenmodell (DOM1) entlang der Achse.
FRONT_AXES = [[(477756, 5473471), (477909, 5473479), (478113, 5473477), (478205, 5473492), (478348, 5473533),
               (478448, 5473569), (478590, 5473602), (478699, 5473633), (478929, 5473662)]]
F_OFF = np.arange(3.0, 13.01, 0.25)      # Abstand von der Straßenachse, in dem die Front gesucht wird
F_RISE, F_DEEP, F_MAX = 1.8, 2.0, 9.0    # Mindesthöhe, Mindesttiefe der Ebene dahinter, größte Mauerhöhe
F_TERR = 10.0                            # so weit hinter der Mauer wird das Gelände auf die Terrasse gehoben


def _front_runs(osm_runs):
    from scipy import ndimage

    import geo
    out = []
    osm = shapely.union_all([shapely.LineString(r["xy"]) for r in osm_runs]) if osm_runs else shapely.Point()
    for axis in FRONT_AXES:
        g = shapely.LineString(axis)
        d = np.arange(0.0, g.length, STEP)
        pts = np.array([g.interpolate(x).coords[0] for x in d])
        tv = np.gradient(pts, axis=0)
        tv /= np.maximum(np.linalg.norm(tv, axis=1, keepdims=True), 1e-9)
        nv = np.column_stack([-tv[:, 1], tv[:, 0]])
        if np.median(geo.sample(pts[:, 0] + 15 * nv[:, 0], pts[:, 1] + 15 * nv[:, 1]) -
                     geo.sample(pts[:, 0] - 15 * nv[:, 0], pts[:, 1] - 15 * nv[:, 1])) < 0:
            nv = -nv                                              # Bergseite
        X = pts[:, 0, None] + F_OFF[None, :] * nv[:, 0, None]
        Y = pts[:, 1, None] + F_OFF[None, :] * nv[:, 1, None]
        dom = geo.sample(X.ravel(), Y.ravel(), src="dom").reshape(X.shape)
        dgm = geo.sample(X.ravel(), Y.ravel()).reshape(X.shape)
        zb = np.median(dgm[:, :5], axis=1)                         # Höhe am Fahrbahnrand
        rise = dom - zb[:, None]
        nw = int(round(F_DEEP / 0.25))
        hi_ok = np.lib.stride_tricks.sliding_window_view(rise, nw + 1, axis=1).min(axis=2) >= F_RISE
        has = hi_ok.any(axis=1)
        j = np.where(has, hi_ok.argmax(axis=1), 0)
        off = F_OFF[j] - 0.15
        n = len(pts)
        ar = np.arange(n)
        win = np.stack([dom[ar, np.clip(j + k, 0, len(F_OFF) - 1)] for k in range(2, nw + 1)], axis=1)
        z_hi = np.percentile(win, 30, axis=1)
        px, py = pts[:, 0] + (off + 1.2) * nv[:, 0], pts[:, 1] + (off + 1.2) * nv[:, 1]
        rgb = _dop(px, py)
        exg = (2 * rgb[:, 1] - rgb[:, 0] - rgb[:, 2]) / np.maximum(rgb.sum(1), 1)
        z_lo = np.minimum(dgm[ar, np.clip(j - 4, 0, len(F_OFF) - 1)], dgm[ar, np.clip(j - 7, 0, len(F_OFF) - 1)])
        ok = has & (z_hi - z_lo >= F_RISE) & (z_hi - z_lo <= F_MAX) & (exg < 0.06) & ~_in_building(px, py)
        q = pts + off[:, None] * nv
        if not osm.is_empty:
            ok &= shapely.distance(shapely.points(q), osm) > 3.0
        ok = ndimage.binary_opening(ok, np.ones(3, bool))
        _CACHE["front_stat"] = dict(stationen=n, stufe=int(has.sum()), gruen=int((has & (exg >= 0.06)).sum()),
                                    gebaeude=int((has & _in_building(px, py)).sum()),
                                    zu_hoch=int((has & (z_hi - z_lo > F_MAX)).sum()), gueltig=int(ok.sum()))
        depth = np.zeros(n)                                        # Tiefe der Terrasse hinter der Mauerkrone
        for i in np.nonzero(ok)[0]:
            lvl = np.abs(dom[i, j[i]:] - z_hi[i]) <= 1.0
            lvl[:3] = True
            depth[i] = min(F_TERR, 0.25 * (len(lvl) if lvl.all() else int(np.argmin(lvl))))
        lab, nl_ = ndimage.label(ok)
        for i in range(1, nl_ + 1):
            m = np.nonzero(lab == i)[0]
            cut = np.nonzero(np.abs(np.diff(off[m])) > 1.2)[0] + 1  # an Sprüngen der Lage teilen (Vorsprünge, Einfahrten)
            for mm in np.split(m, cut):
                if len(mm) < 4:
                    continue
                o_s = ndimage.median_filter(off[mm], size=5, mode="nearest")
                qq = pts[mm] + o_s[:, None] * nv[mm]
                u = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(qq, axis=0), axis=1))]
                if u[-1] < 12:                               # kurze Bruchstücke wirken wie Flickwerk
                    continue
                out.append({"id": -1, "front": True, "xy": qq, "nv": nv[mm], "u": u,
                            "z_lo": ndimage.median_filter(z_lo[mm], size=9, mode="nearest"),
                            "z_hi": np.full(len(mm), float(np.median(z_hi[mm]))),      # Sockel sind oben waagrecht
                            "depth": ndimage.median_filter(depth[mm], size=3, mode="nearest")})
    return out




def keepout():
    """Korridor um die von Hand gesetzten Mauern, in dem befestigte Zusatzflächen (paved_extra) entfallen –
    am Gaisbergtunnel lag eine Hangfläche direkt hinter dem Gehweg, die Mauer fand keinen Platz und fehlte dort."""
    if "keep" not in _CACHE:
        g = [shapely.LineString(r["xy"]).buffer(1.5, cap_style="flat") for r in _runs() if r["id"] < -1]
        _CACHE["keep"] = shapely.union_all(g) if g else shapely.Polygon()
    return _CACHE["keep"]


def _index():
    if "idx" not in _CACHE:
        runs = _runs()
        lines = [shapely.LineString(r["xy"]) for r in runs]
        _CACHE["idx"] = (lines, shapely.STRtree(lines) if lines else None)
    return _CACHE["idx"]


def strips(tb, occ):
    """Mauerstreifen in der Kachel (Polygon, ohne befestigte Flächen) und die zugehörigen Mauerstücke."""
    lines, tree = _index()
    if tree is None:
        return shapely.Polygon(), []
    idx = [int(i) for i in tree.query(tb.buffer(REACH + 2))]
    if not idx:
        return shapely.Polygon(), []
    runs = [dict(_runs()[i]) for i in idx]
    occ_b = occ.buffer(HALF + 0.1) if not occ.is_empty else occ
    for r in runs:                             # Mauer liegt im Gehweg/Belag: auf kürzestem Weg quer hinausschieben
        if occ_b.is_empty:                     # (Sockel vor Häusern bergwärts, Kaimauern talwärts)
            break
        xy = r["xy"]
        need = np.full(len(xy), np.inf)
        best = xy.copy()
        for sgn in (1.0, -1.0):
            if r.get("front") and sgn < 0:
                continue
            for k in range(0, 13):
                c = xy + sgn * 0.25 * k * r["nv"]
                free_ = ~shapely.contains_xy(occ_b, c[:, 0], c[:, 1]) & (0.25 * k < need)
                best[free_] = c[free_]
                need[free_] = 0.25 * k
        r["xy"] = best
    geoms = [shapely.LineString(r["xy"]).buffer(HALF, cap_style="flat", join_style="mitre", mitre_limit=2.0) for r in runs]
    ws = shapely.union_all(geoms).intersection(tb)
    if not occ.is_empty:
        ws = ws.difference(occ.buffer(0.05))
    ws = shapely.set_precision(ws, 0.01)
    parts = [p for p in getattr(ws, "geoms", [ws]) if p.geom_type == "Polygon" and p.area > 0.8]
    ws = shapely.union_all(parts) if parts else shapely.Polygon()
    return ws, runs


def heights(V, T, attr, z, free, runs, code=6, side=None, road=None):
    """Höhen an den Mauern setzen. V: Punkte, attr == code: Mauerstreifen, free: Punkte, die weder Fahrbahn noch Gehweg
    noch Weg sind; side: Gehweg-/Wegpunkte, road: Fahrbahnpunkte. Rückgabe: z, je Punkt u (Lauflänge entlang der Mauer, für
    die Textur), Maske der angehobenen Fahrbahnrandpunkte."""
    from scipy.spatial import cKDTree
    z = z.copy()
    uu = np.zeros(len(V))
    if not runs:
        return z, uu, np.zeros(len(V), bool)
    P = np.vstack([r["xy"] for r in runs])
    NV = np.vstack([r["nv"] for r in runs])
    ZL = np.concatenate([r["z_lo"] for r in runs])
    ZH = np.concatenate([r["z_hi"] for r in runs])
    UU = np.concatenate([r["u"] for r in runs])
    RID = np.concatenate([np.full(len(r["xy"]), i) for i, r in enumerate(runs)])
    DP = np.concatenate([r["depth"] if "depth" in r else np.zeros(len(r["xy"])) for r in runs])
    MAN = np.concatenate([np.full(len(r["xy"]), bool(r.get("manual"))) for r in runs])
    # Stützpunkte verdichten (0,5 m), damit der nächste Punkt die Mauer gut annähert
    Pd, Nd, Ld, Hd, Ud, Dd, Md = [], [], [], [], [], [], []
    for i in range(len(runs)):
        m = RID == i
        p, n, l_, h = P[m], NV[m], ZL[m], ZH[m]
        u = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]       # Lauflänge der (verschobenen) Linie
        t = np.arange(0.0, u[-1] + 1e-6, 0.5)
        Pd.append(np.column_stack([np.interp(t, u, p[:, 0]), np.interp(t, u, p[:, 1])]))
        nn = np.column_stack([np.interp(t, u, n[:, 0]), np.interp(t, u, n[:, 1])])
        Nd.append(nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9))
        Ld.append(np.interp(t, u, l_))
        Hd.append(np.interp(t, u, h))
        Ud.append(t)
        Dd.append(np.interp(t, u, DP[m]))
        Md.append(np.full(len(t), MAN[m][0]))
    Pd, Nd, Ld, Hd, Ud = np.vstack(Pd), np.vstack(Nd), np.concatenate(Ld), np.concatenate(Hd), np.concatenate(Ud)
    Md = np.concatenate(Md)
    Dd = np.concatenate(Dd)
    tree = cKDTree(Pd)
    dist, j = tree.query(V[:, :2], distance_upper_bound=F_TERR + 2.0)
    near = np.isfinite(dist)
    jj = np.where(near, j, 0)
    s = ((V[:, :2] - Pd[jj]) * Nd[jj]).sum(1)                    # > 0 = Bergseite
    on = np.zeros(len(V), bool)
    on[T[attr == code].ravel()] = True
    strip = on & near & (free if road is None else ~road)        # Streifenpunkte außer denen auf der Fahrbahn
    z[strip] = np.where(s[strip] > 0, Hd[jj][strip], Ld[jj][strip])
    if side is not None:                       # Hand-Mauer – Streifenpunkte, die auch Gehweg sind, bleiben unten
        low = strip & side & Md[jj]            # (die verschobene Linie zackt, das Vorzeichen von s kippte am Gehwegrand)
        z[low] = Ld[jj][low]
    uu[near] = Ud[jj][near]
    ter = np.zeros(len(V), bool)
    ter[T[attr == 0].ravel()] = True
    tside = ter & ~on & near & free & (dist < REACH)
    lo_side = tside & (s < 0)
    hi_side = tside & (s > 0)
    w = np.clip((np.abs(s) - HALF) / (REACH - HALF), 0, 1)       # am Mauerfuß ganz, bei REACH gar nicht ziehen
    z[lo_side] = np.minimum(z[lo_side], Ld[jj][lo_side] + 0.05 + w[lo_side] * np.maximum(z[lo_side] - Ld[jj][lo_side], 0))
    z[hi_side] = np.maximum(z[hi_side], Hd[jj][hi_side] - 0.05 - w[hi_side] * np.maximum(Hd[jj][hi_side] - z[hi_side], 0))
    terr = ter & ~on & near & free & (s > 0) & (s < Dd[jj] + 0.5) & (dist < Dd[jj] + 1.5)    # Terrasse hinter der Front
    z[terr] = np.maximum(z[terr], Hd[jj][terr] - 0.05)
    if side is not None:                       # Gehwegrand an der Mauer: Mauerfuß bzw. Mauerkrone statt verschmierter Stufe
        zw = np.where((s > 0) & ~Md[jj], Hd[jj], Ld[jj])   # an Hand-Mauern liegt der Gehweg immer unten
        sw = side & near & (dist < 2.0) & (np.abs(zw - z) < np.where(Md[jj], 9.0, 2.5))   # Hand-Mauer: DGM-Hang bis 9 m
        z[sw] = zw[sw]
    rf = np.zeros(len(V), bool)
    if road is not None:                       # Fahrbahn-/Belagrand, der an der Mauerkrone in die verschmierte Stufe absackt: anheben
        rf = road & near & (dist < 2.0) & (s > 0) & (Hd[jj] - z > 0.15) & (Hd[jj] - z < 2.5) & ~Md[jj]   # Hand-Mauer: nie
        z[rf] = Hd[jj][rf]
    return z, uu, rf


def sandstein_dds():
    """Quadermauerwerk aus rotem Buntsandstein, frei erzeugt (kein Foto): 2 × 2 m, sechs Schichten."""
    from PIL import Image

    import textures
    S = 512
    rng = np.random.default_rng(38)
    img = np.zeros((S, S, 3), float)
    rows = 6
    rh = S // rows
    for r in range(rows):
        x = int(rng.integers(0, 60))
        y0 = r * rh
        while x < S + 120:
            wd = int(rng.integers(90, 190))
            col = np.array([168, 98, 86], float) + rng.normal(0, 9) + rng.normal(0, 4, 3)
            if rng.random() < 0.12:
                col = col * 0.82 + np.array([200, 170, 130]) * 0.18      # einzelne hellere, gelbliche Steine
            xs = np.arange(x, x + wd) % S
            img[y0:y0 + rh, xs] = col
            img[y0:y0 + rh, np.arange(x, x + 3) % S] = (104, 74, 68)       # Stoßfuge
            x += wd
        img[y0:y0 + 3] = (104, 74, 68)                                     # Lagerfuge
    img += textures._noise(S, [(1.2, 7), (9, 6), (60, 8)], 381)[..., None]
    img *= (1.0 - 0.10 * np.clip(textures._noise(S, [(90, 1.0)], 382), 0, 1))[..., None]    # dunkle Wasserfahnen
    return textures.dds_bc1(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)))


def add_material(k):
    k.add_texture(f"{MATERIAL}.dds", sandstein_dds())
    k.add_material(MATERIAL, "ksPerPixel", {"ksAmbient": 0.45, "ksDiffuse": 0.45, "ksSpecular": 0.02, "ksSpecularEXP": 12.0,
                                            "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0},
                   {"txDiffuse": f"{MATERIAL}.dds"})


def blocks():
    out = set()
    for r in _runs():
        for x, y in r["xy"]:
            ke, kn = int(x // 1000), int(y // 1000)
            out.add((ke - (ke + 1) % 2, kn - kn % 2))
    return sorted(out)


if __name__ == "__main__":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    if len(sys.argv) > 1 and sys.argv[1] == "scan":
        scan()
    else:
        rs = _runs()
        L = sum(r["u"][-1] for r in rs)
        h = np.concatenate([r["z_hi"] - r["z_lo"] for r in rs]) if rs else np.zeros(1)
        nf = [r for r in rs if r.get("front")]
        print(f"davon {len(nf)} Straßenfronten aus dem Oberflächenmodell, {sum(r['u'][-1] for r in nf):.0f} m")
        print(f"{len(rs)} Mauerstücke im aktiven Gebiet, {L:.0f} m, Stufe Median {np.median(h):.1f} m, "
              f"5–95 %: {np.percentile(h, 5):.1f}–{np.percentile(h, 95):.1f} m, höchste {h.max():.1f} m")
        print("Blöcke:", " | ".join(f"{a} {b}" for a, b in blocks()))
        if len(sys.argv) > 2:
            for r in sorted(rs, key=lambda r: -r["u"][-1])[:25]:
                hh = r["z_hi"] - r["z_lo"]
                print(f"  {'Front' if r.get('front') else 'Weg ' + str(r['id'])}: {r['u'][-1]:5.0f} m, Stufe {np.median(hh):.1f} m (bis {hh.max():.1f}), "
                      f"E {r['xy'][:, 0].min():.0f}–{r['xy'][:, 0].max():.0f} N {r['xy'][:, 1].mean():.0f}")
