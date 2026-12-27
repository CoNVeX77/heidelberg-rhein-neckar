"""Pakete 17 bis 32 und die Reste von Paket 36 im Kartenbau. Erste Stufe von hd_abschluss.py, nach hd_anschluss38.

Die Pakete entstanden an der installierten Karte (build/paket1718, leitplanken19, koenig24, paket26_32).
Umformungen, die mit jeder Geometrie gehen, stehen hier als Code:
  gleise         P17  Schienenstahl großer Blöcke räumlich teilen, Sichtweite 300 m
  waende         P17  Kollisionswände von Tankstellen und Tunnelportalen in 2-km-Zellen
  leitplanken    P19  Leitplankennetze räumlich teilen
  fernraster     P27  25-m-Fernraster an ebenen Stellen ausdünnen
  bodenbilder    P30  Waldboden und seine Normalen
  gruppen        P32  Gleise und Leuchtfenster im Raum Mannheim neu gruppieren
  pfosten        P36  Pfosten der Autobahnschilder hinter die Tafel (hd_pfosten36.py)
  flussbaeume    P36  Bäume im östlichen Neckar raus (hd_neckar36.py)
Handgebaute Einzelmodelle und Bodenmasken sind an die Prüfsumme ihres Ausgangsstands gebunden (pakete/stand.json,
Dateien unter build/abschluss/pakete). Ändert sich die Quelle, bricht der Export ab: Paket neu bauen, Datei und Summen erneuern."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import struct

import numpy as np

import kn5_merge as km

DATEN = Path(__file__).with_name("pakete")
GELAENDE = "nordschleife_gelaende.kn5"
RAUM32 = r"(?:457|459|461|463|465)_(?:547[68]|548[024])"
FUSS = 33                                                   # Länge der Netzfußzeile in KN5


def sha(b):
    return hashlib.sha256(b).hexdigest()


def stand():
    return json.loads((DATEN / "stand.json").read_text(encoding="utf-8"))


def ablage():
    from config import BUILD
    return BUILD / "abschluss" / "pakete"


def pruefen(ok, was):
    if not ok:
        raise ValueError(f"Paketstufe: {was}")


# ---- KN5 auf Byteebene -------------------------------------------------------------------------------------------------

def _kopf(b):
    r = km._R(b)
    r.o = 6
    if r.u("I")[0] > 5:
        r.o += 4
    return r


def texturen(b):
    r = _kopf(b)
    for _ in range(r.u("i")[0]):
        r.o += 4
        name = r.s()
        n = r.u("I")[0]
        yield name, r.o, r.o + n
        r.o += n


def netze(b):
    """(Name, Stelle der Kinderzahl des Elternknotens, Anfang, Ende) je Netz in Dateireihenfolge."""
    r = _kopf(b)
    for _ in range(r.u("i")[0]):
        r.o += 4
        r.s()
        n = r.u("I")[0]
        r.o += n
    for _ in range(r.u("i")[0]):
        r.s()
        r.s()
        r.o += 6
        for _ in range(r.u("I")[0]):
            r.s()
            r.o += 40
        for _ in range(r.u("I")[0]):
            r.s()
            r.o += 4
            r.s()

    def knoten(eltern=None):
        a = r.o
        typ = r.u("I")[0]
        name = r.s()
        pos = r.o
        kinder, _ = r.u("I?")
        if typ == 1:
            r.o += 64
        else:
            pruefen(typ == 2 and kinder == 0, "Netzart")
            r.o += 3
            n = r.u("I")[0]
            r.o += 44 * n
            n = r.u("I")[0]
            r.o += 2 * n + 33
            yield name, eltern, a, r.o
        for _ in range(kinder):
            yield from knoten(pos)
    fertig = list(knoten())
    pruefen(r.o == len(b), "Dateiende")
    return fertig


def netz(teil):
    """Ein Netzdatensatz als Netz von kn5_merge."""
    return km.parse(b"sc6969" + struct.pack("<4I", 5, 0, 0, 1) + km._s("g") + struct.pack("<I?", 1, True) + bytes(64) + teil)[2][0]


def felder(b, a):
    """-> Stelle der Punktzahl, Punkte, Dreiecke, Stelle der Fußzeile."""
    k = a + 16 + struct.unpack_from("<I", b, a + 4)[0]
    n = struct.unpack_from("<I", b, k)[0]
    v = np.frombuffer(b, "<f4", n * 11, k + 4).reshape(-1, 11)
    m = k + 4 + n * 44
    z = struct.unpack_from("<I", b, m)[0]
    return k, v, np.frombuffer(b, "<u2", z, m + 4).reshape(-1, 3), m + 4 + z * 2


def nutzlast(v, t):
    return struct.pack("<I", len(v)) + v.astype("<f4").tobytes() + struct.pack("<I", t.size) + t.astype("<u2").tobytes()


def einsetzen(b, stellen):
    teile, o = [], 0
    for a, z, neu in sorted(stellen, key=lambda s: s[:2]):
        pruefen(o <= a <= z <= len(b), "überlappende Änderung")
        teile += [b[o:a], neu]
        o = z
    return b"".join(teile + [b[o:]])


def kinderzahl(b, eltern, plus):
    return eltern, eltern + 4, struct.pack("<I", struct.unpack_from("<I", b, eltern)[0] + plus)


# ---- Umformungen -------------------------------------------------------------------------------------------------------

def gleise(b):
    alle = netze(b)
    if any(n.startswith("rail_steel_") and "_nah" in n for n, *_ in alle):
        return b
    rs = [(p, a, z) for n, p, a, z in alle if n.startswith("rail_steel_")]
    if not rs:
        return b
    ms = [netz(b[a:z]) for _, a, z in rs]
    if sum(len(m["i"]) for m in ms) < 8000 or max(m["rad"] for m in ms) <= 340:
        return b
    pruefen(len({p for p, *_ in rs}) == 1 and
            len({tuple(m[k] for k in ("mat", "layer", "cast", "rend", "lin", "vis", "transp", "active")) for m in ms}) == 1, "Gleise")
    v = np.vstack([m["v"] for m in ms])
    ab = np.cumsum([0] + [len(m["v"]) for m in ms])
    idx = np.vstack([m["i"].astype("i4") + o for m, o in zip(ms, ab)])
    mitte = v[idx, :3].mean(1)[:, [0, 2]]
    gruppen = []

    def teilen(ids):
        d = np.ptp(mitte[ids], axis=0)
        if len(ids) <= 60000 and (d.max() <= 510 or len(ids) < 2600):
            used, ix = np.unique(idx[ids], return_inverse=True)
            if len(used) < 65000:
                gruppen.append((ids, used, ix.reshape(-1, 3)))
                return
        folge = ids[np.argsort(mitte[ids, d.argmax()], kind="stable")]
        teilen(folge[:len(ids) // 2])
        teilen(folge[len(ids) // 2:])
    teilen(np.arange(len(idx)))
    pruefen(np.array_equal(np.sort(np.concatenate([g[0] for g in gruppen])), np.arange(len(idx))), "Gleisdreiecke")
    neu = []
    for j, (ids, used, ix) in enumerate(gruppen):
        pruefen(np.array_equal(used[ix], idx[ids]), "Gleisindex")
        neu.append(km._mesh_bytes(ms[0]["name"] + "_nah17_" + str(j), v[used], ix, ms[0], 0., 300.))

    def last(q):
        return sum(len(m["i"]) * (m["lout"] + m["rad"]) ** 2 for m in q)
    if round(last([netz(t) for t in neu]) / last(ms), 4) > .86:
        return b                                            # lohnt nicht
    return einsetzen(b, [kinderzahl(b, rs[0][0], len(neu) - len(rs))] +
                     [(a, z, b"" if j else b"".join(neu)) for j, (_, a, z) in enumerate(rs)])


def waende(b, namen, sichtweite=None):
    stellen, plus = [], Counter()
    for name, p, a, z in netze(b):
        if name not in namen:
            continue
        m = netz(b[a:z])
        v, idx = m["v"], m["i"]
        ids = np.unique(v[:, :3], axis=0, return_inverse=True)[1].ravel()
        eltern = np.arange(len(v))

        def wurzel(i):
            while eltern[i] != i:
                i = eltern[i]
            return i
        for i, j, k in ids[idx]:                            # zusammenhängende Körper nicht zerschneiden
            i = wurzel(i)
            eltern[wurzel(j)] = i
            eltern[wurzel(k)] = i
        g = np.array([wurzel(i) for i in ids[idx[:, 0]]])
        zellen = defaultdict(list)
        for c in np.unique(g):
            zeilen = np.flatnonzero(g == c)
            zellen[tuple(np.floor(v[idx[zeilen].ravel()][:, [0, 2]].mean(0) / 2000).astype(int))].extend(zeilen)
        teile = []
        for j, zelle in enumerate(sorted(zellen)):
            ir = np.array(sorted(zellen[zelle]))
            used, ix = np.unique(idx[ir], return_inverse=True)
            teil = km._mesh_bytes(f"{name}_lokal_{j}", v[used], ix.reshape(-1, 3), m, m["lin"], sichtweite or m["lout"])
            q = netz(teil)
            pruefen(q["v"][q["i"]].tobytes() == v[idx[ir]].tobytes() and (q["cast"], q["rend"]) == (m["cast"], m["rend"]), name)
            teile.append(teil)
        pruefen(sum(map(len, zellen.values())) == len(idx), name)
        stellen.append((a, z, b"".join(teile)))
        plus[p] += len(teile) - 1
    pruefen(len(stellen) == len(namen) and len(plus) == 1, f"Wände {sorted(namen)}")
    return einsetzen(b, stellen + [kinderzahl(b, p, n) for p, n in plus.items()])


def leitplanken(b, spanne=1400):
    kopf, wurzel, ms = km.parse(b)
    namen = netze(b)
    pruefen(len(namen) == len(ms), "Leitplanken")
    knoten = []
    for (name, _, a, z), m in zip(namen, ms):
        pruefen(name == m["name"], "Leitplankenname")
        if re.sub(r"_c\d+.*", "", name) not in ("guardrail_beam", "guardrail_posts") or m["rad"] <= 900 or m["lin"] != 0:
            knoten.append(b[a:z])
            continue
        idx, v = m["i"], m["v"]
        pos = v[idx, :3].mean(axis=1)[:, [0, 2]]
        teile = []

        def teilen(ids):
            x = pos[ids]
            a = np.ptp(x, axis=0).argmax()
            if np.ptp(x, axis=0)[a] <= spanne or len(ids) < 500:
                teile.append(ids)
                return
            folge = ids[np.argsort(x[:, a], kind="stable")]
            luecken = np.diff(pos[folge, a])
            i = luecken.argmax() + 1
            if luecken[i - 1] < 120:
                i = len(folge) // 2
            teilen(folge[:i])
            teilen(folge[i:])
        teilen(np.arange(len(pos)))
        pruefen(np.array_equal(np.sort(np.concatenate(teile)), np.arange(len(idx))), name)
        for i, ids in enumerate(teile):
            used, ix = np.unique(idx[ids], return_inverse=True)
            vv, ii = v[used], ix.reshape(-1, 3)
            pruefen(np.array_equal(used[ii], idx[ids]), name)
            radius = float(np.linalg.norm(np.ptp(vv[:, :3], axis=0)) * .5) + .1
            knoten.append(km._mesh_bytes(f"{name}_gruppe_{i}", vv, ii, m, 0., 600. + radius))
    return (kopf + struct.pack("<I", 1) + km._s(wurzel["name"]) + struct.pack("<I?", len(knoten), wurzel["active"]) +
            wurzel["mat"] + b"".join(knoten))


def fernraster(b, name):
    """name: far_E_N. Sternförmige Sechsecke des 81x81-Rasters zusammenlegen, wo die Fläche eben ist."""
    treffer = [(a, z) for n, _, a, z in netze(b) if n == name]
    pruefen(len(treffer) == 1, name)
    a, z = treffer[0]
    k, v, t, fuss = felder(b, a)
    pruefen(fuss + FUSS == z and b[k - 2:k] == b"\1\0" and b[z - 1] == 1, name)
    if len(v) < 6561 and len(t) == 12800 - 2 * (6561 - len(v)):
        return b                                            # schon ausgedünnt
    pruefen(v.shape == (6561, 11) and t.shape == (12800, 3), f"{name} Raster")
    p = v.astype(float)
    ij = np.arange(len(v))
    pruefen(np.allclose(p[:, 0] - p[0, 0], (ij % 81) * 25) and np.allclose(p[:, 2] - p[0, 2], -(ij // 81) * 25), f"{name} Lage")
    c = np.arange(6561).reshape(81, 81)[1:-1:2, 1:-1:2].ravel()
    stern = c[:, None] + np.array([-82, -81, 1, 82, 81, -1, 0])
    y = p[stern, 1]
    dx = (y[:, 2] - y[:, 5]) * .5
    dz = (y[:, 4] - y[:, 1]) * .5
    h = y[:, -1, None] + dx[:, None] * [-1, 0, 1, 1, 0, -1, 0] + dz[:, None] * [-1, -1, 0, 1, 1, 0, 0]
    err = 2 * abs(y - h).max(1)                             # Schranke für die Höhenänderung
    knick = np.linalg.norm(p[stern, 3:6] - p[c, None, 3:6], axis=2).max(1)
    ids = c[(err <= .12) & (knick <= .075)]
    um = np.arange(len(v))
    um[ids] -= 82
    idx = um[t]
    idx = idx[np.all(idx != np.roll(idx, 1, axis=1), axis=1)]
    pruefen(len(idx) == len(t) - len(ids) * 2, f"{name} Dreiecke")
    q = v[idx][:, :, [0, 2]].astype("f8")
    u, w = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    fl = u[:, 1] * w[:, 0] - u[:, 0] * w[:, 1]
    pruefen(np.all(fl > 0) and fl.sum() == 8000000, f"{name} Fläche")
    used, tri = np.unique(idx.ravel(), return_inverse=True)
    pruefen(len(used) == len(v) - len(ids), f"{name} Punkte")
    return b[:k] + nutzlast(v[used], tri.reshape(-1, 3)) + b[fuss:]


def gruppen(b, tag):
    """Dreiecke gleichartiger Sichtnetze räumlich sortiert auf gleich viele Netze verteilen."""
    sammlung = defaultdict(list)
    for name, eltern, a, z in netze(b):
        g = tag(name)
        if not g:
            continue
        k, v, t, fuss = felder(b, a)
        mat, ebene, lin, lout = struct.unpack_from("<IIff", b, fuss)
        if lin != 0 or not lout or b[k - 2:k] != b"\1\0" or b[z - 1] != 1:
            continue
        sammlung[g, eltern, mat, ebene, b[k - 4:k]].append((k, z, fuss, v, t))

    def mass(v):
        p = v[:, :3].astype(float)
        c = (p.min(0) + p.max(0)) / 2
        return c, float(np.linalg.norm(p.max(0) - p.min(0)) / 2 + .01), float(np.linalg.norm(p - c, axis=1).max())
    stellen = []
    for (g, *_), teile in sammlung.items():
        if len(teile) < 2:
            continue
        v = np.vstack([q[3] for q in teile])
        ab = np.cumsum([0] + [len(q[3]) for q in teile])
        t = np.vstack([q[4].astype("i4") + o for q, o in zip(teile, ab)])
        if len(t) < 16000:
            continue
        mitte = v[t, :3].mean(1)
        fenster = g.startswith("fl_")
        if fenster:                                         # beide Dreiecke einer Scheibe bleiben zusammen
            if len(t) % 2:
                continue
            paar = v[t, :3].reshape(-1, 6, 3)
            if np.max(np.ptp(paar, axis=1)) > 22:
                continue
            mitte = np.repeat(paar.mean(1), 2, axis=0)

        def teilen(ids, n):
            if n == 1:
                return [ids]
            achse = [0, 2][np.ptp(mitte[ids][:, [0, 2]], axis=0).argmax()]
            ids = ids[np.argsort(mitte[ids, achse], kind="stable")]
            schnitt = len(ids) * (n // 2) // n
            if fenster:
                schnitt = schnitt // 2 * 2
            return teilen(ids[:schnitt], n // 2) + teilen(ids[schnitt:], n - n // 2)
        faecher = teilen(np.arange(len(t)), len(teile))
        pruefen(np.array_equal(np.sort(np.concatenate(faecher)), np.arange(len(t))), g)
        alt = neu = 0.
        punkte, satz = 0, []
        for (k, z, fuss, ov, ot), ids in zip(teile, faecher):
            used, ix = np.unique(t[ids].ravel(), return_inverse=True)
            if len(used) > 65000:
                break
            nv, ix = v[used], ix.reshape(-1, 3)
            pruefen(np.array_equal(nv[ix], v[t[ids]]), g)
            c, rad, reichweite = mass(nv)
            lod = max(700. if fenster else 500., reichweite + (360 if fenster else 330))
            alt += len(ot) * (struct.unpack_from("<f", b, fuss + 12)[0] + mass(ov)[1]) ** 2
            neu += len(ids) * (lod + rad) ** 2
            punkte += len(nv)
            satz.append((k, z, nutzlast(nv, ix) + b[fuss:fuss + 12] + struct.pack("<5f", lod, *c, rad) + b[z - 1:z]))
        if len(satz) == len(teile) and neu <= alt * .92 and punkte <= len(v) * 1.015:
            stellen += satz
    return einsetzen(b, stellen)


def _tag32(name):
    if name.startswith("rail_track_block_"):
        return "track"
    if name.startswith("rail_steel_block_") and "_nah" not in name:
        return "steel"
    r = re.fullmatch(rf"(fl_[abc]_{RAUM32})(?:_\d+)?", name)
    return r and r[1]


def bilder(b, neu, namen):
    """Texturen gleicher Größe und Art austauschen. neu: {Name: (Summe vorher oder None, Bytes)}"""
    stellen = []
    for name, a, z in texturen(b):
        if name not in neu:
            continue
        summe, d = neu[name]
        alt = b[a:z]
        if alt == d:
            continue
        pruefen(len(alt) == len(d) and alt[12:20] == d[12:20] and alt[28:32] == d[28:32] and alt[84:88] == d[84:88] and
                (summe is None or sha(alt) == summe), f"{namen} Textur {name} passt nicht zum Paket")
        stellen.append((a, z, d))
    return einsetzen(b, stellen)


# ---- je Datei ----------------------------------------------------------------------------------------------------------

def block(auftrag):
    quelle, ziel, masken, ordner = auftrag
    quelle = Path(quelle)
    alt = b = quelle.read_bytes()
    b = gleise(b)
    if re.fullmatch(rf"block_{RAUM32}", quelle.stem):
        b = gruppen(b, _tag32)
    b = fernraster(b, quelle.stem.replace("block_", "far_"))
    neu = {n: (None, (DATEN / n).read_bytes()) for n in ("hd12_forest.dds", "hd12_forest_nm.dds")}
    for name, (vorher, nachher) in masken.items():
        d = (Path(ordner) / f"{nachher}.dds").read_bytes()
        pruefen(sha(d) == nachher, f"{name} in {ordner}")
        neu[name] = (vorher, d)
    pruefen(set(neu) <= {n for n, *_ in texturen(b)}, f"{quelle.name}: Texturen fehlen")
    b = bilder(b, neu, quelle.name)
    if b != alt:
        Path(ziel).write_bytes(b)
    return quelle.name


def modell(datei, ziel, eintrag):
    """Einzelmodell durch die geprüfte Fassung ersetzen, falls der Ausgangsstand stimmt."""
    summe = sha(datei.read_bytes())
    if summe == eintrag["nachher"]:
        return
    # vorher_normalen: derselbe Ausgangsstand, vom Bau seit baf31a9 gleich mit Normalen geschrieben
    pruefen(summe in (eintrag["vorher"], eintrag.get("vorher_normalen")), f"{datei.name} hat sich geändert, Paket {eintrag['paket']} neu abgleichen")
    neu = (ablage() / datei.name).read_bytes()
    pruefen(sha(neu) == eintrag["nachher"], f"{ablage() / datei.name} beschädigt")
    ziel.write_bytes(neu)


def baeume(datei, ziel, eintrag):
    """P24: schmalere Trägerflächen im Königstuhlwald, nur Punktdaten von 16 Netzen."""
    b = bytearray(datei.read_bytes())
    summe = sha(b)
    if summe == eintrag["nachher"]:
        return
    pruefen(summe == eintrag["vorher"], "trees.kn5 hat sich geändert, Paket 24 neu abgleichen")
    d = (ablage() / "trees_p24.bin").read_bytes()
    o = 0
    for stelle, n in eintrag["stellen"]:
        b[stelle:stelle + n] = d[o:o + n]
        o += n
    pruefen(o == len(d) and sha(b) == eintrag["nachher"], "trees.kn5 Paket 24")
    ziel.write_bytes(b)


def fernschaltung(dst):
    """P17: Nah- und Fernnetze der Nordschleife in fern.lua umschalten. Zellen gehören zu nordschleife_gelaende.kn5."""
    f = dst / "extension" / "fern.lua"
    s = f.read_bytes().decode("utf-8").replace("\r\n", "\n")
    if "terrainUpdate17" in s or not (dst / GELAENDE).is_file():
        return
    pruefen(s.count("local frame = 0") == s.count("  local gruppe = sprung") == 1, "fern.lua")
    zusatz = (DATEN / "terrain17.lua").read_text(encoding="utf-8")
    vorhanden = {n for n, *_ in netze((dst / GELAENDE).read_bytes())}
    zellen = re.findall(r"^    \{(\d+),", zusatz, re.M)
    pruefen(zellen and vorhanden, "Zellen der Nordschleife")
    s = s.replace("local frame = 0", zusatz + "local frame = 0").replace(
        "  local gruppe = sprung", "  terrainUpdate17(c,sprung,frame)\n  local gruppe = sprung")
    f.write_bytes(s.encode("utf-8"))


def hockenheim(dst, ordner):
    """P31: Tribünen am alten Kurs. Die Datei kommt erst mit den Rennlayouts."""
    n = "hockenheim_venue_alt.kn5"
    modell(Path(dst) / n, Path(ordner) / n, stand()["modelle"][n])


def anwenden(dst, ordner, procs=4):
    """Geänderte Modelle nach ordner schreiben, fern.lua direkt im Ziel ergänzen."""
    dst, ordner, s = Path(dst), Path(ordner), stand()

    def ziel(n, lauf):
        if (dst / n).is_file():
            lauf(dst / n, ordner / n)

    def bytes_(lauf):
        def eine(a, z):
            alt = a.read_bytes()
            neu = lauf(alt)
            if neu != alt:
                z.write_bytes(neu)
        return eine
    fernschaltung(dst)
    ziel("sites.kn5", bytes_(lambda b: waende(b, {"1WALL_pump_c0", "1WALL_fuelcol_c0"})))
    ziel("tunnels.kn5", bytes_(lambda b: waende(b, {"1WALL_portal_c0"}, 2500.)))
    ziel("guardrails.kn5", bytes_(leitplanken))
    ziel("fensterlicht.kn5", bytes_(lambda b: gruppen(b, _tag32)))
    for n, e in s["modelle"].items():
        if n != "hockenheim_venue_alt.kn5":
            ziel(n, lambda a, z: modell(a, z, e))
    ziel("trees.kn5", lambda a, z: baeume(a, z, s["trees"]))
    if (dst / "motorway_details.kn5").is_file():
        import hd_pfosten36
        hd_pfosten36.correct(dst / "motorway_details.kn5", ordner / "motorway_details.kn5")
    if (dst / "trees_ext.kn5").is_file() and (dst / "neckar_water.kn5").is_file():
        import hd_neckar36
        hd_neckar36.correct(dst / "trees_ext.kn5", ordner / "trees_ext.kn5", hd_neckar36.river(dst / "neckar_water.kn5"))
    auftrag = [(f, ordner / f.name, s["masken"].get(f.name, {}), ablage()) for f in sorted(dst.glob("block_*.kn5"))]
    with ProcessPoolExecutor(procs) as pool:
        for _ in pool.map(block, auftrag, chunksize=2):
            pass
