"""Parkdecks und Busdecks: befahrbares Dach eines Parkhaus-Gebäudes.

Anlass: Am Dachparkplatz Rohrbach-Süd (E477195 N5468210) und am
Busdeck des Bahnhofs Wiesloch-Walldorf (E475648 N5459872) führen Rampenbrücken auf ein Deck 6 m über dem Gelände.
Die Fahrgassen oben tragen in OSM nur `layer=2` -> die Fahrbahn fiel hinter der Rampe binnen 10 m auf Bodenhöhe
und lief dort durch das Gebäude.

Beide Decks sind im LoD2 ein Gebäude „Parkhaus“ (31001_2461) mit flachem Dach. Lösung:
  - Der Dachumriss wird eine befahrbare Platte `1ROAD_deck_<name>` auf der im Oberflächenmodell gemessenen Ebene
    (Rohrbach eben 115,7 m; Wiesloch fällt von 117,7 m im Westen auf 116,8 m im Osten).
  - Die Wege auf dem Deck gelten als Brücke (kein Gelände, kein Gehweg) mit der Ebene als Profil; ein eigenes
    Brückenband bauen sie nicht – die Platte ist die Fahrbahn.
  - Deckwege, die über den Dachumriss hinausragen, bekommen einen Plattenstreifen bis zum Wegende.
  - Rand: Betonband von 0,8 m unter bis 1,0 m über der Platte, offen wo Straßen anschließen und wo das Gelände
    auf Deckhöhe liegt. Das LoD2-Dach entfällt, die Wände enden knapp unter der Platte.
  - Aufbauten (Treppenhaus, Rampenhaus), die das LoD2 nicht kennt, kommen als Kästen aus dem Oberflächenmodell.

    python parkdecks.py scan     misst Umriss, Ebene, Aufbauten, holt fehlende Deckwege aus dem OSM-Extrakt
                                 -> data/osm/parkdecks.pkl (danach build.py prepare und die Blöcke bauen)
    python parkdecks.py          zeigt, was im Cache steht (ändert nichts)

Einbindung: roads.load_roads -> road_changes(); bridges.profile -> way_profile(); build.add_buildings ->
adjust_building(); build.build_tile -> add_decks() und Brückenschleife überspringt r["deck"].
Daten: LoD2/DOM1 © LGL BW (dl-de/by-2-0), Wege © OpenStreetMap-Mitwirkende (ODbL).
"""
import pickle
import sys

import numpy as np
import shapely

from config import OSM_DIR

CACHE = OSM_DIR / "parkdecks.pkl"
OFF = False                 # True: Modul wirkungslos (Stand vor dem 1.12.)

# at: Punkt auf dem Dach (wählt das LoD2-Gebäude); ways: Deckwege, die schon geladen sind; add: Deckwege, die die
# Extraktion nicht übernommen hat (Busspuren außerhalb des B-3-Korridors); tex: "dop" = Luftbild (Stellplatzlinien),
# "road" = Asphalt; boxes: Aufbauten aus dem Oberflächenmodell; ground: ergänzte Wege, die NICHT auf dem Deck liegen
# (Busausfahrt zur Walldorfer Straße) – gewöhnliche Zufahrt, Höhen in roads._NODE_FIX. Als Deckweg würden sie den
# Knoten der Walldorfer Straße um 0,9 m heben (dort liegt die Fahrbahn unter dem Oberflächenmodell); das hieße
# prepare + KI-Netz + Laternen/Schilder neu und ist bewusst nicht Teil dieser Änderung.
DECKS = {
    "rohrbach_sued": dict(at=(477183.0, 5468192.0), ways=(976216742, 976216743, 1335124874), add=(),
                          tex="dop", boxes=True),
    "wiesloch_walldorf": dict(at=(475634.0, 5459876.0), ways=(183540049, 183540050, 183540058, 223817199),
                              add=(183540051, 183540052, 200414473, 200414474, 200414475, 223817188, 223817190,
                                   223817192, 223817194, 223817197, 223817201, 238915760, 606154833),
                              ground=(200414474, 606154833), tex="road", boxes=False),
}
APRON_HALF = 2.4            # m: halbe Breite des Plattenstreifens für Deckwege außerhalb des Dachs
PLATE_DROP = 0.02           # m: Platte unter der Deckebene (= Profil der Deckwege und Brückenenden)
RIM_UP, RIM_DOWN = 1.0, 0.8
RIM_MIN_DROP = 1.0          # m: Rand nur, wo das Gelände mindestens so tief unter der Platte liegt
BOX_MIN_H, BOX_MIN_AREA = 2.0, 15.0

_C = None


def cache():
    global _C
    if _C is None:
        _C = {}
        if not OFF and CACHE.exists():
            with open(CACHE, "rb") as f:
                _C = pickle.load(f)
            for d in _C.values():
                d["poly"] = shapely.from_wkb(d["poly"])
                d["roof"] = shapely.from_wkb(d["roof"])
                d["way_ids"] = (set(DECKS[d["name"]]["ways"]) | {w["id"] for w in d["extra"]}) \
                    - set(DECKS[d["name"]].get("ground", ()))
    return _C


def plane(d, x, y):
    zc, gx, gy = d["plane"]
    ax, ay = d["at"]
    return zc + gx * (np.asarray(x, float) - ax) + gy * (np.asarray(y, float) - ay)


def deck_of_way(wid):
    for d in cache().values():
        if wid in d["way_ids"]:
            return d
    return None


def road_changes(roads):
    """Fehlende Deckwege ergänzen; alle Deckwege als Brücke kennzeichnen (r["deck"] = Name)."""
    C = cache()
    if not C:
        return roads
    have = {r["id"] for r in roads}
    for d in C.values():
        for w in d["extra"]:
            if w["id"] not in have:
                roads.append(dict(w, xy=np.array(w["xy"], float), nodes=list(w["nodes"])))
    for r in roads:
        d = deck_of_way(r["id"])
        if d is not None:
            r["bridge"], r["deck"] = True, d["name"]
    return roads


def way_profile(w, step, densify, ground_field):
    """Profil eines Deckwegs wie bridges.profile: (s, xy, z, zg) – z ist die Deckebene."""
    d = deck_of_way(w["id"])
    s, xy = densify(np.asarray(w["xy"], float)[:, :2], step)
    lo, hi = xy.min(0) - 25, xy.max(0) + 25
    zg = ground_field(lo[0], lo[1], hi[0], hi[1], smooth=1.5)(xy[:, 0], xy[:, 1])
    return s, xy, plane(d, xy[:, 0], xy[:, 1]), zg


def _decks_in(ke, kn):
    return [d for d in cache().values() if (int(d["at"][0] // 1000), int(d["at"][1] // 1000)) == (ke, kn)]


def _building_at(b, at):
    """Index des LoD2-Gebäudes, dessen Dach den Punkt überdeckt (oder None)."""
    r = b["roofs"]
    if len(r) == 0:
        return None
    p, a, bb, c = np.asarray(at), r[:, 0, :2], r[:, 1, :2], r[:, 2, :2]

    def cr(u, v):
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    d1, d2, d3 = cr(bb - a, p - a), cr(c - bb, p - bb), cr(a - c, p - c)
    hit = ((d1 >= 0) & (d2 >= 0) & (d3 >= 0)) | ((d1 <= 0) & (d2 <= 0) & (d3 <= 0))
    if not hit.any():
        return None
    return int(b["roof_bid"][np.where(hit)[0][np.argmax(r[hit][:, :, 2].max(1))]])


def adjust_building(ke, kn, b):
    """LoD2 des Deckgebäudes: Dach entfällt (die Platte ersetzt es), Wände enden 4 cm unter der Platte."""
    for d in _decks_in(ke, kn):
        i = _building_at(b, d["at"])
        if i is None:
            continue
        keep = b["roof_bid"] != i
        b["roofs"], b["roof_bid"] = b["roofs"][keep], b["roof_bid"][keep]
        sel = b["wall_bid"] == i
        if sel.any():
            b["walls"] = b["walls"].copy()        # lod2.parse kann dieselben Felder mehrfach ausgeben
            w = b["walls"][sel]
            w[:, :, 2] = np.minimum(w[:, :, 2], plane(d, w[:, :, 0], w[:, :, 1]) - PLATE_DROP - 0.04)
            b["walls"][sel] = w
    return b


def _triangulate(poly, max_area):
    import triangle as tr
    V, T = [], []
    for q in (poly.geoms if poly.geom_type == "MultiPolygon" else [poly]):
        if q.is_empty or q.area < 1.0:
            continue
        pts, segs, holes = [], [], []
        for ring in [q.exterior] + list(q.interiors):
            c = np.asarray(ring.coords)[:-1]
            n0 = len(pts)
            pts.extend(c.tolist())
            segs.extend((n0 + i, n0 + (i + 1) % len(c)) for i in range(len(c)))
        for ring in q.interiors:
            holes.append(list(shapely.Polygon(ring).representative_point().coords[0]))
        dd = dict(vertices=np.array(pts), segments=np.array(segs))
        if holes:
            dd["holes"] = np.array(holes)
        t = tr.triangulate(dd, f"pq20a{max_area}")
        T.append(np.asarray(t["triangles"]) + sum(len(v) for v in V))
        V.append(np.asarray(t["vertices"]))
    return np.vstack(V), np.vstack(T)


def _lines(g):
    if g.is_empty:
        return []
    if g.geom_type == "LineString":
        return [g]
    return [x for x in getattr(g, "geoms", []) if x.geom_type == "LineString" and x.length > 0.3]


# AC sucht Oberflächenschlüssel auch mitten im Mesh-Namen. WALL in Walldorf
# kollidiert mit ROAD. Der OSM- und Cache-Schlüssel bleibt unverändert.
DECK_BLOCK = "block_475_5458.kn5"
DECK_ALIASES = {"wiesloch_walldorf": "wiesloch_bussteig"}


def deck_mesh_name(name):
    return DECK_ALIASES.get(name, name)


def export_deck(src, dst):
    """Übernimmt auch vor dem Fix erstellte Paketblöcke, ohne den Cache zu ändern."""
    import kn5_read
    import shutil
    import hd_export
    import struct

    if src.name != DECK_BLOCK or dst.name != DECK_BLOCK:
        raise ValueError("Unerwarteter Parkdeckblock")
    old = "1ROAD_deck_wiesloch_walldorf"
    new = "1ROAD_deck_" + deck_mesh_name("wiesloch_walldorf")
    meshes = kn5_read.read(src)[2]
    targets = [m for m in meshes if m["name"].startswith((old, new))]
    if not targets or len(old) != len(new):
        raise ValueError("Parkdeck fehlt oder KN5-Namenslänge hat sich geändert")
    if all(m["name"].startswith(new) for m in targets):
        hd_export.copy(src, dst)
        return
    data = bytearray(src.read_bytes())
    for m in targets:
        name = m["name"].encode("ascii")
        # Mesh-Header nach dem Namen: Kinderzahl, aktiv, drei Flags, Vertexzahl.
        pos = m["vertex_offset"] - 12 - len(name)
        if data[pos:pos + len(name)] != name or struct.unpack_from("<II", data, pos - 8) != (2, len(name)):
            raise ValueError("Unerwartetes KN5-Format beim Parkdeck")
        data[pos:pos + len(new)] = new.encode("ascii")
    tmp = dst.with_suffix(".kn5.parkdeck-neu")
    with tmp.open("xb") as stream:
        stream.write(data)
    tmp.replace(dst)


def add_decks(k, ke, kn, ground, cand, terrain_mat, to_ac, road_uv, lod_out):
    """Platte, Rand und Aufbauten der Decks dieser Kachel. -> Statistik."""
    out = {}
    e0, n0 = ke * 1000, kn * 1000
    for d in _decks_in(ke, kn):
        name, cfg = d["name"], DECKS[d["name"]]
        mesh_name = deck_mesh_name(name)
        # Platte: ebenerdige Straßen (Anschluss der Busausfahrt) ausnehmen, sonst liegen zwei Beläge übereinander
        gr = [r["line"].buffer(r["w"] / 2 - 0.3, cap_style="flat") for r in cand
              if not r["bridge"] and r["line"].distance(d["poly"]) < 1.0]
        poly = shapely.set_precision(d["poly"].difference(shapely.union_all(gr)) if gr else d["poly"], 0.01)
        V, T = _triangulate(poly, 30.0)
        z = plane(d, V[:, 0], V[:, 1]) - PLATE_DROP   # knapp unter den Enden der Rampenbrücken (kein Flimmern)
        P = to_ac(V[:, 0], V[:, 1], z)
        up = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])[:, 1] < 0
        T = np.where(up[:, None], T[:, ::-1], T)                  # Flächennormale nach oben
        if cfg["tex"] == "dop":
            uv, mat = np.stack([(V[:, 0] - e0) / 1000, (n0 + 1000 - V[:, 1]) / 1000], 1), terrain_mat
        else:
            uv, mat = (V - [e0, n0]) / road_uv, "road"
        nrm = np.tile(np.float32([0, 1, 0]), (len(P), 1))
        k.add_mesh(f"1ROAD_deck_{mesh_name}", P, T, mat, normals=nrm, uv=uv.astype(np.float32), lod_out=lod_out,
                   cast_shadows=True, group=f"1ROAD_deck_{mesh_name}")
        # Rand: offen, wo eine Straße (Rampe, Ausfahrt) über die Kante führt und wo das Gelände auf Deckhöhe liegt
        edge = poly.boundary
        cut = [r["line"].buffer(r["w"] / 2 + 0.7) for r in cand
               if not r.get("deck") and r["line"].distance(d["poly"]) < 1.0]
        if cut:
            edge = edge.difference(shapely.union_all(cut))
        tris, uvs = [], []
        for ln in _lines(edge):
            n = max(2, int(np.ceil(ln.length / 2.0)) + 1)
            c = np.array([ln.interpolate(v).coords[0] for v in np.linspace(0, ln.length, n)])
            zc = plane(d, c[:, 0], c[:, 1])
            zg = ground(c[:, 0], c[:, 1])
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
            for i in range(n - 1):
                if max(zc[i] - zg[i], zc[i + 1] - zg[i + 1]) < RIM_MIN_DROP:
                    continue
                a, b = c[i], c[i + 1]
                q = [(a[0], a[1], zc[i] - RIM_DOWN), (b[0], b[1], zc[i + 1] - RIM_DOWN),
                     (b[0], b[1], zc[i + 1] + RIM_UP), (a[0], a[1], zc[i] + RIM_UP)]
                tris.extend([q[0], q[1], q[2], q[0], q[2], q[3], q[0], q[2], q[1], q[0], q[3], q[2]])
                u = [(s[i], 0), (s[i + 1], 0), (s[i + 1], 1.8), (s[i], 1.8)]
                uvs.extend([u[0], u[1], u[2], u[0], u[2], u[3], u[0], u[2], u[1], u[0], u[3], u[2]])
        if tris:
            W = np.array(tris)
            Pw = to_ac(W[:, 0], W[:, 1], W[:, 2])
            k.add_mesh(f"1WALL_deck_{mesh_name}", Pw, np.arange(len(Pw)).reshape(-1, 3), "concrete",
                       uv=(np.array(uvs) / 3.0).astype(np.float32), lod_out=lod_out, cast_shadows=True,
                       group=f"1WALL_deck_{mesh_name}")
        # Aufbauten: Kasten aus dem Oberflächenmodell (Wände + Deckel), fest
        bt = []
        for ring, ztop in d["boxes"]:
            c = np.asarray(ring)[:-1]
            zb = plane(d, c[:, 0], c[:, 1]) - 0.05
            m = len(c)
            for i in range(m):
                j = (i + 1) % m
                q = [(c[i, 0], c[i, 1], zb[i]), (c[j, 0], c[j, 1], zb[j]), (c[j, 0], c[j, 1], ztop), (c[i, 0], c[i, 1], ztop)]
                bt.extend([q[0], q[1], q[2], q[0], q[2], q[3], q[0], q[2], q[1], q[0], q[3], q[2]])
            vt, tt = _triangulate(shapely.Polygon(c), 400.0)
            for t in tt:
                bt.extend([(vt[i, 0], vt[i, 1], ztop) for i in t])
                bt.extend([(vt[i, 0], vt[i, 1], ztop) for i in t[::-1]])
        if bt:
            W = np.array(bt)
            Pw = to_ac(W[:, 0], W[:, 1], W[:, 2])
            k.add_mesh(f"1WALL_deckbox_{mesh_name}", Pw, np.arange(len(Pw)).reshape(-1, 3), "concrete",
                       uv=np.column_stack([(W[:, 0] + W[:, 1]) / 3.0, W[:, 2] / 3.0]).astype(np.float32),
                       lod_out=lod_out, cast_shadows=True, group=f"1WALL_deckbox_{mesh_name}")
        out[f"deck_{name}"] = len(T)
    return out


# ---------------------------------------------------------------------------------------------------------------
def _fit_plane(poly, at):
    import geo
    inner = poly.buffer(-1.5)
    x0, y0, x1, y1 = inner.bounds
    X, Y = np.meshgrid(np.arange(x0, x1, 1.0), np.arange(y0, y1, 1.0))
    X, Y = X.ravel(), Y.ravel()
    ok = shapely.contains_xy(inner, X, Y)
    X, Y = X[ok], Y[ok]
    Z = geo.sample(X, Y, src="dom")
    fin = np.isfinite(Z)
    X, Y, Z = X[fin], Y[fin], Z[fin]
    A = np.column_stack([np.ones(len(X)), X - at[0], Y - at[1]])
    use = np.abs(Z - np.median(Z)) < 0.9
    for tol in (0.5, 0.3, 0.2, 0.15):
        co, *_ = np.linalg.lstsq(A[use], Z[use], rcond=None)
        res = Z - A @ co
        use = np.abs(res) < tol
    return tuple(float(v) for v in co), float(use.mean()), (X, Y, res)


def _boxes(pl, at, res_xyz):
    """Aufbauten: zusammenhängende Raster-Flächen deutlich über der Deckebene -> gedrehtes Rechteck + Höhe."""
    from scipy import ndimage
    X, Y, res = res_xyz
    x0, y0 = X.min(), Y.min()
    img = np.zeros((int(Y.max() - y0) + 1, int(X.max() - x0) + 1))
    img[(Y - y0).astype(int), (X - x0).astype(int)] = res
    lab, n = ndimage.label(ndimage.binary_opening(img > BOX_MIN_H, iterations=1))
    out = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if len(xs) < BOX_MIN_AREA:
            continue
        pts = shapely.MultiPoint(np.column_stack([xs + x0, ys + y0]))
        rect = pts.minimum_rotated_rectangle.buffer(0.5, join_style="mitre")
        fill = len(xs) / rect.area
        if fill < 0.6:                      # Baumkrone, schräges Vordach o. Ä. – kein Kasten
            continue
        cx, cy = rect.centroid.coords[0]
        ztop = float(np.median(img[ys, xs])) + pl[0] + pl[1] * (cx - at[0]) + pl[2] * (cy - at[1])
        out.append(([tuple(c) for c in rect.exterior.coords], ztop, (round(cx, 1), round(cy, 1), round(rect.area))))
    return out


def scan():
    import osmium
    from pyproj import Transformer
    import lod2
    tr_ = Transformer.from_crs(4326, 25832, always_xy=True)
    want = {i for c in DECKS.values() for i in c["add"]}
    got = {}

    class H(osmium.SimpleHandler):
        def way(self, w):
            if w.id in want:
                ll = np.array([(n.lon, n.lat) for n in w.nodes])
                x, y = tr_.transform(ll[:, 0], ll[:, 1])
                t = w.tags
                got[w.id] = dict(id=w.id, hw=t.get("highway"), xy=np.stack([x, y], 1), nodes=[n.ref for n in w.nodes],
                                 name=t.get("name", ""), ref=t.get("ref", ""), lanes=t.get("lanes"),
                                 width=t.get("width"), oneway=t.get("oneway", "no"), bridge=False, tunnel=False,
                                 layer=int(t.get("layer", "0")), surface=t.get("surface", ""), junction="",
                                 brf=None, fsz=None)
    if want:
        H().apply_file(str(OSM_DIR / "karlsruhe-regbez.osm.pbf"), locations=True)
    miss = want - set(got)
    if miss:
        raise SystemExit(f"im OSM-Extrakt nicht gefunden: {sorted(miss)}")
    import roads as R
    global OFF, _C
    OFF = True                               # Straßen ohne dieses Modul laden (sonst hängt der Scan am alten Cache)
    rl = {r["id"]: r for r in R.load_roads()}
    OFF = False
    _C = None
    out = {}
    for name, cfg in DECKS.items():
        at = cfg["at"]
        b = lod2.parse(int(at[0] // 1000), int(at[1] // 1000))
        i = _building_at(b, at)
        if i is None:
            raise SystemExit(f"{name}: kein LoD2-Dach am Punkt {at}")
        roof = shapely.union_all([shapely.Polygon(t[:, :2]) for t in b["roofs"][b["roof_bid"] == i]]).buffer(0)
        pl, share, res = _fit_plane(roof, at)
        extra = [got[j] for j in cfg["add"]]
        lines = [shapely.LineString(np.asarray(w["xy"])[:, :2]) for w in extra
                 if w["id"] not in cfg.get("ground", ())] + \
                [shapely.LineString(np.asarray(rl[j]["xy"])[:, :2]) for j in cfg["ways"]]
        apron = [ln.buffer(APRON_HALF, cap_style="flat") for ln in lines if ln.difference(roof.buffer(0.2)).length > 0.5]
        poly = shapely.union_all([roof] + apron).buffer(0.05).buffer(-0.05)
        boxes = _boxes(pl, at, res) if cfg["boxes"] else []
        out[name] = dict(name=name, at=at, plane=pl, roof=shapely.to_wkb(roof), poly=shapely.to_wkb(poly),
                         extra=extra, boxes=[(r, z) for r, z, _ in boxes], func=str(b["func"][i]),
                         lod2_roof_z=float(b["roofs"][b["roof_bid"] == i][:, :, 2].max()))
        print(f"{name}: LoD2 {b['func'][i]}, Dach {roof.area:.0f} m², Platte {poly.area:.0f} m², Ebene "
              f"{pl[0]:.2f} m am Punkt, Gefälle {pl[1] * 100:+.2f} % Ost / {pl[2] * 100:+.2f} % Nord, "
              f"{share * 100:.0f} % der Rasterpunkte in der Ebene, LoD2-Dach {out[name]['lod2_roof_z']:.2f} m")
        for _, z, info in boxes:
            print(f"   Aufbau E{info[0]} N{info[1]} {info[2]} m², Oberkante {z:.1f} m")
        for w in extra:
            ln = shapely.LineString(np.asarray(w["xy"])[:, :2])
            print(f"   Weg {w['id']} ergänzt, {ln.length:.1f} m, davon {ln.intersection(roof).length:.1f} m auf dem Dach")
    with open(CACHE, "wb") as f:
        pickle.dump(out, f)
    print("->", CACHE)


def show():
    for d in cache().values():
        zc = [plane(d, *p) for p in d["poly"].exterior.coords]
        print(f"{d['name']}: Platte {d['poly'].area:.0f} m², Höhe {min(zc):.2f}–{max(zc):.2f} m, "
              f"{len(d['way_ids'])} Deckwege ({len(d['extra'])} ergänzt), {len(d['boxes'])} Aufbauten")


if __name__ == "__main__":
    scan() if sys.argv[1:] == ["scan"] else show()
