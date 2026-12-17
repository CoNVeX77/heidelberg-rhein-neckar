"""Supermärkte, Discounter, Drogerien und Schnellrestaurants.

Freistehende Flachbauten mit einem Markt/Schnellrestaurant (OSM shop=supermarket/discount/chemist, amenity=fast_food
mit Marke) bekommen eine eigene Fassadenhülle 16 cm vor den LoD2-Wänden: der LoD2-Körper (und seine Kollision) bleibt,
kein Blockneubau. KEINE echten Logos, Schriftzüge oder Markenfarben – nur die typische Bauform
in drei neutralen Farbvarianten (Zufall je Gebäude, nicht nach Marke):
  markt    Metallkassetten mit Fugen, dunkler Sockel, Attikaband; Glasfront (0–3,6 m) mit Vordach auf der Seite
           zum nächsten Parkplatz (OSM amenity=parking), sonst zur nächsten Straße
  schnell  dunkle Putzflächen mit senkrechten Holzlatten, umlaufendes Fensterband, Glasfront zur Parkplatzseite
Markt im großen/hohen Gebäude (Einkaufszentrum, Wohnhaus mit Laden) bleibt wie bisher (Laden-Erdgeschoss).

    python maerkte.py daten     OSM -> data/osm/maerkte.pkl (Märkte + Parkplätze)
    python maerkte.py liste     Auswahl -> build/perf/maerkte.txt
    python maerkte.py           build/maerkte/maerkte_<E>_<N>.kn5 je 2-km-Block (make_track lädt die Blöcke des Layouts)

Daten: (c) OpenStreetMap-Mitwirkende, ODbL; LoD2 (c) LGL BW, dl-de/by-2-0.
"""
import collections
import pickle
import sys

import numpy as np
import shapely
from shapely import STRtree

from config import BUILD, DATA, OSM_DIR

DATEN = DATA / "osm" / "maerkte.pkl"
BERICHT = BUILD / "perf" / "maerkte.txt"
AUSGABE = BUILD / "maerkte"
ABSTAND = 0.16          # m vor der LoD2-Wand (Leuchtfenster aus fensterlicht.py liegen bei 0,10 m)
SICHT = 1500.0
TEX_B, TEX_H = 4.0, 8.0   # m je Texturkachel (Breite, Höhe ab Wandfuß)

# Laden im Altbau-Ensemble, keine Markthalle
AUSNAHMEN = {"n2947036240"}       # Netto E474735 N5474085 (Ziegeldach-Altbau, Laden im Erdgeschoss)
MARKEN = {"aldi": "markt", "lidl": "markt", "rewe": "markt", "edeka": "markt", "netto": "markt", "penny": "markt",
          "kaufland": "markt", "norma": "markt", "globus": "markt", "nahkauf": "markt", "tegut": "markt",
          "dm": "markt", "rossmann": "markt", "müller": "markt",
          "mcdonald": "schnell", "burger king": "schnell", "kfc": "schnell", "subway": "schnell",
          "nordsee": "schnell", "pizza hut": "schnell", "dunkin": "schnell"}
# Farbvarianten (Wand, Sockel/Band) – neutral, ohne Bezug zu einer Marke
VARIANTEN = {
    "markt": [((214, 216, 214), (70, 74, 78)), ((206, 196, 176), (96, 88, 78)), ((120, 124, 128), (52, 54, 58))],
    "schnell": [((74, 76, 80), (150, 108, 72)), ((196, 190, 180), (128, 92, 62)), ((96, 70, 56), (176, 132, 90))],
}


def _marke(t):
    b = (t.get("brand") or t.get("name") or "").lower()
    if b.strip() == "dm" or b.startswith("dm-") or b.startswith("dm "):
        return "dm"
    return next((m for m in MARKEN if m != "dm" and m in b), None)


# ---------------------------------------------------------------- Daten
def daten():
    import osmium
    from pyproj import Transformer
    from config import E_MIN, E_MAX, N_MIN, N_MAX
    tr = Transformer.from_crs(4326, 25832, always_xy=True)
    wkb = osmium.geom.WKBFactory()
    laeden, parken = [], []

    def drin(x, y):
        return E_MIN * 1000 <= x <= E_MAX * 1000 and N_MIN * 1000 <= y <= N_MAX * 1000

    class H(osmium.SimpleHandler):
        def node(self, n):
            t = n.tags
            if t.get("shop") in ("supermarket", "discount", "chemist") or t.get("amenity") == "fast_food":
                m = _marke(t)
                if m:
                    x, y = tr.transform(n.location.lon, n.location.lat)
                    if drin(x, y):
                        laeden.append(dict(marke=m, typ=MARKEN[m], x=x, y=y, osm=f"n{n.id}"))

        def area(self, a):
            t = a.tags
            ist_laden = t.get("shop") in ("supermarket", "discount", "chemist") or t.get("amenity") == "fast_food"
            ist_park = t.get("amenity") == "parking" and t.get("parking", "surface") == "surface"
            if not (ist_laden or ist_park):
                return
            try:
                g = shapely.from_wkb(bytes.fromhex(wkb.create_multipolygon(a)))
            except Exception:
                return
            g = shapely.transform(g, lambda c: np.column_stack(tr.transform(c[:, 0], c[:, 1])))
            p = g.representative_point()
            if not drin(p.x, p.y):
                return
            if ist_park:
                parken.append(g.wkb)
            else:
                m = _marke(t)
                if m:
                    laeden.append(dict(marke=m, typ=MARKEN[m], x=p.x, y=p.y, osm=("w" if a.from_way() else "r") + str(a.orig_id())))

    H().apply_file(str(OSM_DIR / "karlsruhe-regbez.osm.pbf"), locations=True, idx="flex_mem")
    pickle.dump(dict(laeden=laeden, parken=parken), open(DATEN, "wb"))
    print(f"-> {DATEN}: {len(laeden)} Läden, {len(parken)} Parkplätze")


_KACHEL = {}


def _kachel(ke, kn):
    """LoD2-Kachel: Grundriss, Höhe, Wände je Gebäude; Maske „anderes Modul baut hier“."""
    if (ke, kn) in _KACHEL:
        return _KACHEL[(ke, kn)]
    import lod2
    try:
        b = lod2.parse(ke, kn)
    except Exception:
        b = None
    if b is None or len(b["centers"]) == 0:
        _KACHEL[(ke, kn)] = None
        return None
    n = len(b["centers"])
    polys = shapely.polygons(b["roofs"][:, :, :2])
    grp = collections.defaultdict(list)
    for i, bid in enumerate(b["roof_bid"]):
        grp[int(bid)].append(polys[i])
    fp = [None] * n
    for bid, ps in grp.items():
        fp[bid] = shapely.union_all(ps).buffer(0.05).buffer(-0.04)
    zmax = np.full(n, -1e9)
    zmin = np.full(n, 1e9)
    np.maximum.at(zmax, b["roof_bid"], b["roofs"][:, :, 2].max(1))
    np.minimum.at(zmin, b["wall_bid"], b["walls"][:, :, 2].min(1))
    c = np.asarray(b["centers"])
    own = np.zeros(n, bool)
    import alte_bruecke, feuerwache, tuerme, hauptbahnhof, sandsteinbau, schloss_mannheim, wasserturm, sap_arena
    import steinsberg, burgen, feldparkplatz, pforte
    for mod in (alte_bruecke, feuerwache, tuerme, hauptbahnhof, sandsteinbau, schloss_mannheim, wasserturm, sap_arena,
                steinsberg, burgen, feldparkplatz, pforte):
        try:
            own |= np.asarray(mod.lod2_mask(ke, kn, c), bool)
        except Exception:
            pass
    d = dict(fp=fp, zmax=zmax, zmin=zmin, own=own, walls=b["walls"], wall_bid=b["wall_bid"], func=b["func"])
    _KACHEL[(ke, kn)] = d
    return d


def auswahl(bericht=True):
    D = pickle.load(open(DATEN, "rb"))
    parken = [shapely.from_wkb(w) for w in D["parken"]]
    ptree = STRtree(parken)
    from roads import load_roads
    R = load_roads()
    rxy = np.vstack([r["xy"] for r in R])
    rtree = STRtree(shapely.points(rxy))
    hide = None
    try:
        hide = shapely.union_all([shapely.from_wkb(p.read_bytes()) for p in (DATA / "landmarks").glob("*_hide.wkb")])
    except Exception:
        pass
    gesehen, bauten, nein = set(), [], collections.Counter()
    for o in sorted(D["laeden"], key=lambda o: o["osm"][0] != "w"):          # Flächen vor Punkten
        ke, kn = int(o["x"] // 1000), int(o["y"] // 1000)
        K = _kachel(ke, kn)
        if K is None:
            nein["kein LoD2"] += 1
            continue
        p = shapely.Point(o["x"], o["y"])
        if o["osm"] in AUSNAHMEN:
            nein["Ausnahme"] += 1
            continue
        if hide is not None and hide.contains(p):
            nein["LAD-Scan"] += 1
            continue
        bid = next((i for i, g in enumerate(K["fp"]) if g is not None and g.distance(p) < 1.0), None)
        if bid is None:
            nein["kein Gebäude am Punkt"] += 1
            continue
        if (ke, kn, bid) in gesehen:
            continue
        gesehen.add((ke, kn, bid))
        g = K["fp"][bid]
        A, h = g.area, K["zmax"][bid] - K["zmin"][bid]
        if K["own"][bid]:
            nein["eigenes Modell"] += 1
            continue
        if o["typ"] == "markt" and not (350 <= A <= 7000 and 3.0 <= h <= 12.0):
            nein[f"markt eingebaut/zu groß"] += 1
            continue
        if o["typ"] == "schnell" and not (70 <= A <= 900 and 2.5 <= h <= 9.0):
            nein[f"schnell eingebaut/zu groß"] += 1
            continue
        # verwinkelte Grundrisse sind keine Markthallen (z. B. Altbau-Ensemble mit Laden)
        rect = g.minimum_rotated_rectangle
        if g.area / max(rect.area, 1e-6) < 0.75:
            nein["verwinkelt"] += 1
            continue
        # Front: Rechteckseite mit der meisten Parkfläche in 30 m Tiefe davor (Glasfront liegt am Hauptparkplatz);
        # ohne Parkplatz die Seite zur nächsten Straße
        c = g.centroid
        R4 = np.asarray(rect.exterior.coords)[:4]
        seiten = []
        for i in range(4):
            p0, p1 = R4[i], R4[(i + 1) % 4]
            t = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-6)
            nrm = np.array([t[1], -t[0]])
            if (0.5 * (p0 + p1) - [c.x, c.y]) @ nrm < 0:
                nrm = -nrm
            streifen = shapely.Polygon([p0, p1, p1 + nrm * 30, p0 + nrm * 30])
            flaeche = sum(parken[j].intersection(streifen).area for j in ptree.query(streifen))
            seiten.append((flaeche, nrm, 0.5 * (p0 + p1)))
        best = max(seiten, key=lambda x: x[0])
        if best[0] >= 60:
            front, quelle = best[1], "Parkplatz"
        else:
            j = rtree.nearest(c)
            zur = rxy[j] - np.array([c.x, c.y])
            front, quelle = max(seiten, key=lambda x: x[1] @ zur)[1], "Straße"
        front = front / max(np.linalg.norm(front), 1e-6)
        bauten.append(dict(ke=ke, kn=kn, bid=bid, typ=o["typ"], marke=o["marke"], osm=o["osm"], E=c.x, N=c.y,
                           A=A, h=h, front=front, quelle=quelle, zmin=float(K["zmin"][bid]), zmax=float(K["zmax"][bid])))
    if bericht:
        BERICHT.parent.mkdir(parents=True, exist_ok=True)
        z = collections.Counter((b["typ"], b["marke"]) for b in bauten)
        with open(BERICHT, "w", encoding="utf-8") as fh:
            fh.write(f"Märkte/Schnellrestaurants: {len(bauten)} gebaut\n")
            for k, v in sorted(z.items()):
                fh.write(f"  {k[0]:8s} {k[1]:12s} {v}\n")
            fh.write("nicht gebaut: " + ", ".join(f"{k} {v}" for k, v in nein.items()) + "\n\n")
            for b in sorted(bauten, key=lambda b: (b["typ"], b["marke"], b["E"])):
                fh.write(f"{b['typ']:8s} {b['marke']:12s} E{b['E']:.0f} N{b['N']:.0f}  {b['A']:5.0f} m²  {b['h']:4.1f} m  "
                         f"Front zum {b['quelle']}  {b['osm']}\n")
        print(f"{len(bauten)} Bauten -> {BERICHT}; nicht: {dict(nein)}")
    return bauten


# ---------------------------------------------------------------- Texturen
def _tex(art, wand, band, seed):
    from dds import dds_bc1
    return dds_bc1(_bild(art, wand, band, seed))


def _bild(art, wand, band, seed):
    """256 x 512 Pixel = 4 m x 8 m; Bildzeile 0 = 8 m über Wandfuß."""
    from PIL import Image
    rng = np.random.default_rng(seed)
    W, H = 256, 512
    mpp = TEX_H / H
    y = lambda z: int(round(H - z / mpp))
    x = lambda u: int(round(u / TEX_B * W))
    img = np.empty((H, W, 3), np.float32)
    img[:] = wand
    img += rng.normal(0, 2.5, (H, W, 1))
    glas = np.array([52, 64, 74], np.float32)
    rahmen = np.array([60, 62, 66], np.float32)
    band = np.array(band, np.float32)
    if art in ("markt", "markt_front"):
        for zz in np.arange(0.6, 8.0, 1.0):                       # Kassettenfugen waagrecht
            img[y(zz) - 1:y(zz) + 1] *= 0.86
        for uu in (0.0, 1.33, 2.67):                              # senkrecht
            img[:, x(uu):x(uu) + 2] *= 0.86
        img[y(0.6):] = band * 0.9                                 # Sockel
        img[y(7.2):y(6.6)] = band                                 # Attikaband (oben, liegt über 6 m auf Höhe der Traufe)
        if art == "markt_front":
            img[y(3.6):y(0.15)] = glas                            # Glasfront mit Pfosten
            for uu in (0.0, 1.33, 2.67):
                img[y(3.6):y(0.15), x(uu):x(uu) + 5] = rahmen
            img[y(3.6):y(3.6) + 6] = rahmen
            img[y(1.1):y(1.1) + 3] = rahmen                       # Riegel
            img[y(3.6):y(0.15)] += rng.normal(0, 3, (y(0.15) - y(3.6), W, 1))
            img[y(3.6):y(2.0), :, :] += 10                        # Spiegelung oben heller
    else:                                                         # Schnellrestaurant
        # linke Achshälfte senkrechte Holzlatten (8 cm Latte, 4 cm dunkle Fuge), rechte Hälfte Putz
        for uu in np.arange(0.0, 2.0, 0.12):
            img[:, x(uu):x(uu + 0.08)] = band * rng.uniform(0.9, 1.06)
            img[:, x(uu + 0.08):x(uu + 0.12)] = band * 0.45
        img[y(0.4):] = np.array(wand) * 0.7                       # Sockel
        hoch = 2.6 if art == "schnell" else 3.0
        img[y(hoch):y(0.8 if art == "schnell" else 0.15), x(0.2):x(3.8)] = glas
        img[y(hoch):y(hoch) + 4, x(0.2):x(3.8)] = rahmen
        img[y(hoch):y(0.15), x(1.95):x(2.05)] = rahmen
        img[y(6.8):y(6.2)] = band * 0.8                           # Attika
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


# ---------------------------------------------------------------- Geometrie
def huelle(b):
    """-> {(art): [Dreiecke (n,3,3) UTM, UV (n,3,2)]} für ein Gebäude."""
    K = _kachel(b["ke"], b["kn"])
    W = K["walls"][K["wall_bid"] == b["bid"]]
    g = K["fp"][b["bid"]]
    z0 = b["zmin"]
    out = collections.defaultdict(lambda: [[], []])
    front = np.asarray(b["front"])
    # Frontseite: die längste Wandflucht, deren Außennormale am besten zur Front zeigt
    nrm = np.cross(W[:, 1] - W[:, 0], W[:, 2] - W[:, 0])[:, :2]
    ln = np.linalg.norm(nrm, axis=1)
    ok = ln > 1e-6
    W, nrm = W[ok], nrm[ok] / ln[ok, None]
    mid = W.mean(1)
    aussen = ~shapely.contains_xy(g, mid[:, 0] + nrm[:, 0] * 0.4, mid[:, 1] + nrm[:, 1] * 0.4)
    nrm[~aussen] *= -1
    ist_front = nrm @ front > np.cos(np.radians(40))
    for T, n, fr in zip(W, nrm, ist_front):
        tng = np.array([-n[1], n[0]])
        P = T.copy()
        P[:, :2] += n * ABSTAND
        u = (P[:, :2] @ tng) / TEX_B
        v = -(P[:, 2] - z0) / TEX_H
        art = b["typ"] + ("_front" if fr else "")
        # Wicklung: Normale nach außen
        if np.cross(P[1] - P[0], P[2] - P[0])[:2] @ n < 0:
            P, u, v = P[::-1], u[::-1], v[::-1]
        out[art][0].append(P)
        out[art][1].append(np.column_stack([u, v]))
    # Vordach über der Glasfront (Märkte): 2,5 m tief auf 3,9 m Höhe entlang der Frontwände
    if b["typ"] == "markt" and ist_front.any():
        F = W[ist_front]
        nF = nrm[ist_front]
        n0 = nF.mean(0); n0 /= np.linalg.norm(n0)
        t0 = np.array([-n0[1], n0[0]])
        pts = F.reshape(-1, 3)[:, :2]
        s = pts @ t0
        d = (pts @ n0).max() + ABSTAND
        a, e = s.min() + 0.3, s.max() - 0.3
        if e - a > 3:
            zc = z0 + 3.9
            ecken = [t0 * a + n0 * d, t0 * e + n0 * d, t0 * e + n0 * (d + 2.5), t0 * a + n0 * (d + 2.5)]
            Q = [np.array([*q, zc]) for q in ecken]
            Qu = [np.array([*q, zc + 0.35]) for q in ecken]
            def quad(art, A_, B_, C_, D_):
                out[art][0].append(np.array([A_, B_, C_])); out[art][1].append(np.zeros((3, 2)))
                out[art][0].append(np.array([A_, C_, D_])); out[art][1].append(np.zeros((3, 2)))
            quad("dach", Qu[0], Qu[1], Qu[2], Qu[3])               # oben
            quad("dach", Q[3], Q[2], Q[1], Q[0])                   # unten
            quad("band", Q[2], Q[3], Qu[3], Qu[2])                 # Stirn
            quad("band", Q[1], Q[2], Qu[2], Qu[1])
            quad("band", Q[3], Q[0], Qu[0], Qu[3])
    return out


def block(e, n):
    ke, kn = int(e // 1000), int(n // 1000)
    return (ke if ke % 2 else ke - 1, kn // 2 * 2)


def build(bauten=None):
    from build import to_ac
    from kn5 import KN5
    import textures
    bauten = bauten if bauten is not None else auswahl()
    AUSGABE.mkdir(parents=True, exist_ok=True)
    for alt in AUSGABE.glob("maerkte_*.kn5"):
        alt.unlink()                                              # nur eigene Ausgabe, wird neu geschrieben
    je = collections.defaultdict(list)
    for b in bauten:
        je[block(b["E"], b["N"])].append(b)
    pr = {"ksAmbient": 0.42, "ksDiffuse": 0.45, "ksSpecular": 0.06, "ksSpecularEXP": 15.0, "ksEmissive": (0.0, 0.0, 0.0),
          "ksAlphaRef": 0.0}
    gesamt = 0
    for (be, bn), bs in sorted(je.items()):
        k = KN5(f"maerkte_{be}_{bn}")
        mats = set()
        ntri = 0
        for b in bs:
            vi = int(sum(map(ord, b["osm"])) % 3)                # Farbvariante, stabil je Gebäude
            wand, band = VARIANTEN[b["typ"]][vi]
            for art, (T, UV) in huelle(b).items():
                if art in ("dach", "band"):
                    nm = f"mk_{art}_{vi}_{b['typ']}"
                    if nm not in mats:
                        rgb = (210, 212, 214) if art == "dach" else band
                        k.add_texture(nm + ".dds", textures.flat_dds(tuple(int(c) for c in rgb)))
                        k.add_material(nm, "ksPerPixel", pr, {"txDiffuse": nm + ".dds"})
                        mats.add(nm)
                else:
                    nm = f"mk_{art}_{vi}"
                    if nm not in mats:
                        k.add_texture(nm + ".dds", _tex(art, wand, band, vi * 11 + len(art)))
                        p2 = dict(pr)
                        if art.endswith("front"):
                            p2.update(ksSpecular=0.25, ksSpecularEXP=40.0)
                        k.add_material(nm, "ksPerPixel", p2, {"txDiffuse": nm + ".dds"})
                        mats.add(nm)
                T = np.stack(T)
                UV = np.stack(UV).reshape(-1, 2).astype(np.float32)
                P = T.reshape(-1, 3)
                A = to_ac(P[:, 0], P[:, 1], P[:, 2])
                nn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
                nn /= np.linalg.norm(nn, axis=1)[:, None] + 1e-12
                NN = np.repeat(nn, 3, axis=0)
                NA = np.stack([NN[:, 0], NN[:, 2], -NN[:, 1]], 1).astype(np.float32)
                I = np.arange(len(P)).reshape(-1, 3)
                k.add_mesh(f"mk_{b['osm']}_{art}", A, np.vstack([I, I[:, ::-1]]), nm, normals=NA, uv=UV,
                           cast_shadows=False, lod_out=SICHT, group=nm)
                ntri += len(I)
        out = AUSGABE / f"maerkte_{be}_{bn}.kn5"
        k.write(out)
        gesamt += ntri
        print(f"  {out.name}: {len(bs)} Bauten, {ntri} Dreiecke, {out.stat().st_size / 1e3:.0f} kB")
    print(f"-> {AUSGABE}: {len(je)} Blöcke, {len(bauten)} Bauten, {gesamt} Dreiecke")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["daten"]:
        daten()
    elif a == ["liste"]:
        auswahl()
    else:
        build()
