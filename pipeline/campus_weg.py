"""Was in den fertigen Modellen dem Campus weichen muss, und das Ausstattungsmodell dazu. Aufbau wie emmertsgrund_weg.py.

    python campus_weg.py KARTENORDNER BAU ZIEL
        -> ZIEL/campus_ausstattung.kn5, ZIEL/laternen.json und pipeline/campus/weg.pkl.xz
KARTENORDNER ist der Stand vor der Stufe (mit hd_emmertsgrund). weg.pkl aus campus_unterschied.py muss in ZIEL liegen.
"""
import json
import lzma
import pickle
import struct
import sys
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree

import campus_netz as netz
import campus_unterschied as C
import emmertsgrund_unterschied as U
import kn5_read
from campus_bauten import grundrisse, ids
from emmertsgrund_bauten import Gelaende

OX, OZ = 476000.0, 5469000.0
ORTE = (("zaeune_477_5470", -1), ("zaeune_479_5470", -1), ("details_477_5470", .45), ("details_479_5470", .45), ("p13_saeume_5", -1), ("guardrails", -1), ("benches", .45), ("parks", -1))
DACH = ("fensterlicht", "fensterlicht_heidelberg", "dachaufbauten_477_5470", "dachaufbauten_479_5470")


def dreiecke(p, muster=None):
    """-> [(Material, sichtbar, Zeilen (n, 3, 8))] im Gebiet"""
    _, M, B, _ = kn5_read.read(p)
    x0, z1, x1, z0 = netz.BOX[0] - OX - 60, OZ - netz.BOX[1] + 60, netz.BOX[2] - OX + 60, OZ - netz.BOX[3] - 60
    aus = []
    for m in B:
        c, r = m["center"], m["radius"]
        if not len(m["i"]) or c[0] + r < x0 or c[0] - r > x1 or c[2] + r < z0 or c[2] - r > z1:
            continue
        t = m["v"][m["i"]]
        q = t[:, :, :3].mean(1)
        k = (q[:, 0] > x0) & (q[:, 0] < x1) & (q[:, 2] > z0) & (q[:, 2] < z1)
        if k.any():
            aus.append((M[m["mat"]]["name"], m["renderable"], t[k]))
    return aus


def grundriss(t):
    p = np.stack([t[:, :, 0] + OX, OZ - t[:, :, 2]], -1).astype(float)
    g = shapely.polygons(p)
    return g[shapely.area(g) > 1e-4]


def flaechen(bau):
    """-> (neue Fahrbahn, ersetzte Häuser) als Polygone in UTM"""
    a, b, g = [], [], []
    for e, n in netz.BLOECKE:
        d = f"block_{e}_{n}.kn5"
        for w, z in (("ohne", a), ("mit", b)):
            for (_, mat, _), (t, _) in U.netze(bau / w / d).items():
                if mat == "road":
                    z.append(grundriss(t[:, :, :3]))
                elif mat == "sidewalk" and w == "mit":
                    g.append(grundriss(t[:, :, :3]))
    a, b, g = (shapely.union_all(shapely.set_precision(np.concatenate(x), .001)) for x in (a, b, g))
    neu = b.difference(a.buffer(.05)).buffer(-.1).buffer(.1)
    gehweg = g.intersection(neu.buffer(4.)).buffer(-.25)                     # Zäune und Hecken weichen auch dem neuen Gehweg
    import lod2
    h = []
    for ke, kn, i in ids():
        q = lod2.parse(ke, kn)
        h.append(shapely.union_all(shapely.polygons(q["roofs"][q["roof_bid"] == i][:, :, :2]).tolist()).buffer(.05))
    h += [g.buffer(.05) for g in grundrisse().values()]
    return neu, shapely.union_all(h), gehweg


def innen(g, t):
    q = t[:, :, :3].mean(1)
    shapely.prepare(g)
    return shapely.contains_xy(g, q[:, 0] + OX, OZ - q[:, 2])


def gruppen(t, r):
    """Dreiecke, deren Grundrisse sich auf r m nähern, gehören zu einem Gegenstand -> Nummer je Dreieck"""
    p = np.stack([t[:, :, 0], t[:, :, 2]], -1).astype(float)
    h = shapely.buffer(shapely.linestrings(np.concatenate([p, p[:, :1]], 1)), r / 2, quad_segs=2)
    g = shapely.get_parts(shapely.union_all(h))
    i, j = shapely.STRtree(g).query(shapely.points(p[:, 0]), predicate="intersects")
    lab = np.zeros(len(t), int)
    lab[i] = j
    return lab


def stamm(t):
    """Baumkarten: Achse = Mitte der Diagonale -> UTM"""
    p = t[:, :, :3].astype(float)
    l = np.stack([np.linalg.norm(p[:, j] - p[:, (j + 1) % 3], axis=1) for j in range(3)], 1).argmax(1)
    j = np.arange(len(p))
    c = (p[j, l] + p[j, (l + 1) % 3]) / 2
    return np.c_[c[:, 0] + OX, OZ - c[:, 2]]


FREMD = [shapely.Polygon()]                 # Änderungsflächen ohne Verbindung zum Campus (campus_unterschied.nur_campus), AC x, z


def hub(p, vor, nach):
    """Höhenänderung des Geländes an AC-Punkten (x, z); außerhalb der Blöcke 0"""
    e = np.c_[p[:, 0] + OX, OZ - p[:, 1]]
    d = nach(e) - vor(e)
    d[shapely.contains_xy(FREMD[0], *p.T)] = 0.                 # dort bleibt das alte Gelände
    return np.where(np.isfinite(d) & (np.abs(d) < 1.5), d, 0.)            # mehr: Brückendeck oder Stützwand, nicht der Boden


def main(karte, bau, ziel):
    weg = {}
    for d, g in pickle.load(open(ziel / "weg.pkl", "rb")).items():
        for (_, mat, sicht), t in g.items():
            weg.setdefault(d, {}).setdefault((mat, sicht), []).append(t)
    strasse, haus, gehweg = flaechen(bau)
    fremd = FREMD[0] = shapely.from_wkb((ziel / "fremd.wkb").read_bytes())
    strasse = shapely.difference(strasse, shapely.transform(fremd, lambda p: np.c_[p[:, 0] + OX, OZ - p[:, 1]]))
    shapely.prepare(fremd)
    deck = shapely.from_wkb((ziel / "deck.wkb").read_bytes())
    shapely.prepare(deck)

    def eigen_nur(d):
        r = {k: (t[~shapely.contains_xy(fremd, *t[:, :, [0, 2]].astype(float).mean(1).T)], m) for k, (t, m) in d.items()}
        return {k: v for k, v in r.items() if len(v[0])}
    (ziel / "strasse.wkb").write_bytes(shapely.to_wkb(strasse))
    print("neue Fahrbahn", round(strasse.area), "m², Häuser", round(haus.area), "m²")
    neu = []
    # Module mit eigenem Lauf: Unterschied ohne/mit
    paare = [(f"{m}_{e}_{n}.kn5", f"{m}/{m}_{e}_{n}.kn5") for m in ("bodenbelag", "fahrbahndetails", "parkautos") for e, n in netz.BLOECKE] + [("lamps.kn5", "lamps.kn5")]
    quellen = []
    for live, eigen in paare:
        a, b = bau / "w_ohne" / eigen, bau / "w_mit" / eigen
        n0, n1 = (U.netze(x) if x.exists() else {} for x in (a, b))
        if live.startswith("bodenbelag"):                    # kein Parkplatzbelag auf der Rampe und Böschung am Parkdeck
            n1 = {k: (t[~shapely.contains_xy(deck, t[:, :, 0].astype(float).mean(1) + OX, OZ - t[:, :, 2].astype(float).mean(1))], m) for k, (t, m) in n1.items()}
        alt, dazu = map(eigen_nur, C.unterschied(n0, n1))
        if alt or dazu:
            alt, dazu, _ = C.nur_campus(alt, dazu, live)
        if live.startswith("fahrbahndetails"):
            dazu = ohne_helle(dazu)
        if live == "lamps.kn5":
            alt, dazu = versetzte(alt, dazu, karte / live)
        for (_, mat, s), (t, _) in alt.items():
            weg.setdefault(live, {}).setdefault((mat, s), []).append(t[:, :, :3].astype(np.float32))
        for k, v in dazu.items():
            neu.append((*k, *v))
        if b.exists():
            quellen.append(b)
        print(live, "weg", sum(len(v[0]) for v in alt.values()), "neu", sum(len(v[0]) for v in dazu.values()))
    helle_an_muendungen(weg, karte, strasse)
    T0, T1 = (pickle.load(open(bau / w / "baeume.pkl", "rb")) for w in ("w_ohne", "w_mit"))
    baum = cKDTree(np.array([q[:2] for k in T0 for q in T0[k] if not (np.abs(T1[k][:, :2] - q[:2]).max(1) < .06).any()]))
    frei = strasse.buffer(1.)
    shapely.prepare(frei)
    # Gelände vorher und nachher: was stehen bleibt, geht mit der Höhe mit
    vor, nach = (Gelaende([bau / w / f"block_{e}_{n}.kn5" for e, n in netz.BLOECKE], netz.BOX) for w in ("ohne", "mit"))
    tief = []
    for k, (t, m) in U.netze(bau / "w_mit" / "trees.kn5").items():      # Stämme halten 1 m Abstand zur neuen Fahrbahn
        t = t[~shapely.contains_xy(shapely.union(frei, haus.buffer(.8)), *stamm(t).T)]
        s = stamm(t)
        i = shapely.contains_xy(fremd, s[:, 0] - OX, OZ - s[:, 1])
        if i.any():                                                     # stehen auf dem alten Gelände
            d = np.nan_to_num(nach(s[i]) - vor(s[i]))
            t = t.copy()
            t[i, :, 1] -= d[:, None].astype(t.dtype)
            tief += [np.abs(d).max(), i.sum()]
        neu.append((*k, t, m))
    quellen.append(bau / "w_mit" / "trees.kn5")
    print("neue Bäume auf altes Gelände gesetzt:", tief)
    raus = strasse
    streifen = frei
    platz = shapely.union_all([strasse.buffer(.3), gehweg])
    shapely.prepare(platz)
    zahl = {}
    for d, r in (("trees", 0), *ORTE):
        if not (karte / f"{d}.kn5").is_file():
            continue
        z = zahl[d] = [0, 0, 0.]
        teile = dreiecke(karte / f"{d}.kn5")
        fort = weg.get(f"{d}.kn5", {})
        fuss = {}
        if r > 0:                                                       # ganze Gegenstände über alle Materialien hinweg
            alle = np.concatenate([t[:, :, :3] for _, _, t in teile])
            lab = gruppen(alle, r)
            tief = np.full(lab.max() + 1, np.inf)
            np.minimum.at(tief, lab, alle[:, :, 1].min(1))
            ort = np.stack([np.bincount(lab, alle[:, :, i].mean(1)) / np.bincount(lab) for i in (0, 2)], 1)
            shapely.prepare(raus)
            quer = shapely.intersects(raus, shapely.linestrings(np.stack([alle[:, [0, 1, 2, 0], 0] + OX, OZ - alle[:, [0, 1, 2, 0], 2]], -1).astype(float)))
            trifft = np.bincount(lab, quer) > 0
            dz = hub(ort, vor, nach)
            o = 0
            for i, (_, _, t) in enumerate(teile):
                fuss[i] = lab[o:o + len(t)]
                o += len(t)
        for i, (mat, s, t) in enumerate(teile):
            if (mat, s) in fort:                                        # schon durch den eigenen Lauf ersetzt
                f = U.merkmal(np.concatenate(fort[mat, s]))
                t0 = cKDTree(f).query(U.merkmal(t[:, :, :3]))[0] > .03
            else:
                t0 = np.ones(len(t), bool)
            p = t[:, :, :3].astype(float)
            if r > 0:
                k, h = trifft[fuss[i]], np.repeat(dz[fuss[i]][:, None], 3, 1)
            elif r == 0:                                                # Bäume: Achse = Mitte der Diagonale
                l = np.stack([np.linalg.norm(p[:, j] - p[:, (j + 1) % 3], axis=1) for j in range(3)], 1).argmax(1)
                j = np.arange(len(p))
                c = (p[j, l] + p[j, (l + 1) % 3]) / 2
                e = np.c_[c[:, 0] + OX, OZ - c[:, 2]]
                k = (baum.query(e)[0] < .12) | shapely.contains_xy(streifen, *e.T) | shapely.contains_xy(haus, *e.T)
                h = np.repeat(hub(c[:, [0, 2]], vor, nach)[:, None], 3, 1)
            else:
                k = innen(strasse, t) | shapely.intersects(platz, shapely.linestrings(np.stack([p[:, [0, 1, 2, 0], 0] + OX, OZ - p[:, [0, 1, 2, 0], 2]], -1)))
                h = hub(p[:, :, [0, 2]].reshape(-1, 2), vor, nach).reshape(-1, 3)
            schieb = ~k & t0 & (np.abs(h).max(1) > .06)
            k = (k | schieb) & t0
            z[0] += int(k.sum() - schieb.sum())
            z[1] += int(schieb.sum())
            z[2] = max(z[2], float(np.abs(h[schieb]).max()) if schieb.any() else 0.)
            if k.any():
                weg.setdefault(f"{d}.kn5", {}).setdefault((mat, s), []).append(t[k][:, :, :3])
            if schieb.any():
                q = t[schieb].copy()
                q[:, :, 1] += h[schieb]
                neu.append((d.split("_")[0], mat, s, q, dict(lod_in=0., lod_out=0., cast_shadows=d == "trees", visible=True, transparent=False)))
        print(d, "weg", z[0], "mit dem Gelände verschoben", z[1], "bis", round(z[2], 2), "m")
        quellen.append(karte / f"{d}.kn5") if d != "trees" else None
    hb = haus.buffer(.35)
    for d in DACH:
        z = 0
        if not (karte / f"{d}.kn5").is_file():
            continue
        for mat, s, t in dreiecke(karte / f"{d}.kn5"):
            k = innen(hb, t)
            if k.any():
                z += int(k.sum())
                weg.setdefault(f"{d}.kn5", {}).setdefault((mat, s), []).append(t[k][:, :, :3])
        print(d, "weg", z)
    weg = {d: {k: np.concatenate(v).astype(np.float32) for k, v in g.items()} for d, g in weg.items()}
    (netz.ORDNER / "weg.pkl.xz").write_bytes(lzma.compress(pickle.dumps(weg, 4)))
    # Ausstattungsmodell; Baumatlas eine Stufe kleiner und unter eigenem Namen
    SICHT = {"pa_auto": 260., "fd_auflage": 220., "bb_asphalt": 400., "lamp_town_pole": 600., "lamp_town_head": 600., "lamp_town_glow": 600.}
    for i, (a, mat, s, z, m) in enumerate(neu):
        neu[i] = (a, mat, s, z, dict(m, lod_out=SICHT.get(mat, 800.)))
    schreiben(neu, quellen, ziel / "campus_ausstattung.kn5")
    lichter(bau, ziel)


def ohne_helle(dazu):
    """Alte helle Asphaltflicken weglassen: Textur 102 gegen 60 der Fahrbahn, in der Sonne weiße Platten mitten in der Spur"""
    import fahrbahndetails as F
    x, y = F.KACHEL["hell"]
    r, n = {}, 0
    for k, (t, m) in dazu.items():
        u = t[:, :, 6:8].astype(float).mean(1)
        hell = (np.floor(u[:, 0] * 4) == x) & (np.floor(u[:, 1] * 2) == y)
        n += int(hell.sum())
        r[k] = t[~hell], m
    print("  helle Flicken weggelassen:", n, "Dreiecke")
    return {k: v for k, v in r.items() if len(v[0])}


def helle_an_muendungen(weg, karte, strasse):
    """Helle Flicken des Bestands, die an einer neuen Einmündung liegen (näher als 3 m an der neuen Fahrbahn), ganz ausblenden"""
    import fahrbahndetails as F
    x, y = F.KACHEL["hell"]
    for e, n in netz.BLOECKE:
        d = f"fahrbahndetails_{e}_{n}.kn5"
        for mat, s, t in dreiecke(karte / d):
            u = t[:, :, 6:8].astype(float).mean(1)
            t = t[(np.floor(u[:, 0] * 4) == x) & (np.floor(u[:, 1] * 2) == y)]
            fort = weg.get(d, {}).get((mat, s))
            if fort and len(t):                                         # schon ausgeblendet
                t = t[cKDTree(U.merkmal(np.concatenate(fort))).query(U.merkmal(t[:, :, :3]))[0] > .03]
            if not len(t):
                continue
            lab = gruppen(t, .05)
            for i in np.unique(lab):
                q = t[lab == i]
                g = shapely.union_all(grundriss(q))
                a = g.distance(strasse)
                print("  heller Flicken", d, np.round(shapely.get_coordinates(g.centroid)[0], 1), round(g.area, 2), "m², Abstand zur neuen Fahrbahn", round(a, 2), "weg" if a < 3 else "bleibt")
                if a < 3:
                    weg.setdefault(d, {}).setdefault((mat, s), []).append(q[:, :, :3].astype(np.float32))


def versetzte(alt, dazu, live):
    """Laternen, die eine spätere Stufe im fertigen Export versetzt hat, bleiben dort stehen: aus beiden Listen nehmen"""
    da = np.concatenate([U.merkmal(t[:, :, :3]) for _, _, t in dreiecke(live)])
    b = cKDTree(da)
    fort = np.concatenate([t[b.query(U.merkmal(t[:, :, :3]))[0] > U.TOL][:, :, [0, 2]].mean(1) for t, _ in alt.values()] or [np.zeros((0, 2))])
    if not len(fort):
        return alt, dazu
    print("  im Export versetzt, bleiben stehen:", np.unique(np.round(fort + [OX, 0]), axis=0)[:4].tolist())
    b = cKDTree(fort)
    r = [{k: (t[(d := b.query(t[:, :, [0, 2]].mean(1))[0]) > 1.5], m) for k, (t, m) in x.items()} for x in (alt, dazu)]
    return [{k: v for k, v in x.items() if len(v[0])} for x in r]


def lichter(bau, ziel):
    """Lichtpunkte der neuen und der entfallenen Laternen (AC-Koordinaten, 5 cm unter dem Glas)"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    def punkte(p):
        z = np.concatenate([t[:, :, :3].reshape(-1, 3) for (_, m, _), (t, _) in U.netze(p).items() if m == "lamp_town_glow"]).astype(float)
        q = cKDTree(z).query_pairs(1.5, output_type="ndarray")
        n, l = connected_components(coo_matrix((np.ones(len(q)), (q[:, 0], q[:, 1])), shape=(len(z),) * 2), directed=False)
        c = np.bincount(l, minlength=n)
        return np.stack([np.bincount(l, z[:, i], n) / c for i in range(3)], 1) - [0, .05, 0]
    a, b = punkte(bau / "w_ohne" / "lamps.kn5"), punkte(bau / "w_mit" / "lamps.kn5")
    neu, weg = b[cKDTree(a).query(b)[0] > .3], a[cKDTree(b).query(a)[0] > .3]
    (ziel / "laternen.json").write_text(json.dumps(dict(neu=np.round(neu, 2).tolist(), weg=np.round(weg, 2).tolist())))
    print("Laternen neu", len(neu), "weg", len(weg))


def schreiben(neu, quellen, ziel):
    k = C.schreiben(neu, quellen, ziel, "campus_ausstattung", 250.0, 1e9, kleiner={"trees.dds": "cp_trees.dds"}, fest=True)
    print(k, "Netze", f"{Path(ziel).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
