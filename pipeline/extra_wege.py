"""Einzelne OSM-Wege nachladen, die die Extraktion auslässt.

Die Extraktion übernimmt Wohnstraßen nur im Kern von Heidelberg und 350 m beiderseits der B 3. Wo eine Durchgangsstrecke
ein Stück weit als Wohnstraße eingestuft ist, reißt das Netz ab. Hier stehen solche Lückenschlüsse.
Erster Fall (Replay 1.12. 20:26): Philippsburg, Skalstraße zwischen Kronenwerkstraße und Söternstraße (391 m).

    python extra_wege.py scan     liest die Wege aus dem OSM-Extrakt -> data/osm/extra_wege.pkl
Einbindung: roads.load_roads -> extra_roads(roads). Daten © OpenStreetMap-Mitwirkende (ODbL).
"""
import pickle
import sys

import numpy as np

from config import OSM_DIR

FILE = OSM_DIR / "extra_wege.pkl"
# Weg-ID -> feste Breite in m (None = wie üblich aus der Klasse)
WAYS = {26844267: None, 390482952: None, 25535735: None}      # Philippsburg, Skalstraße
# Stiftweg von der L 534 (In der Neckarhelle) hinauf zur Abtei
# und weiter bis zum oberen Parkplatz, dazu die Hofzufahrt (Klosterhof) und die Zufahrt zum Kirchenvorplatz.
WAYS.update({24653259: 5.0, 1149117576: 5.0, 1456095933: 5.0, 308609215: 4.5,     # Stiftweg
             386621331: 4.0,                                                       # Hofzufahrt Klosterhof (Pflaster)
             171811999: 4.0,                                                       # Zufahrt Gästeparkplatz
             24767830: 4.0})                                                       # Tor zum Kirchenvorplatz

# Gipfelstraßen, die bisher nur als
# Luftbild auf dem Gelände lagen – Straße „Königstuhl“ + Turmweg (Bergbahn, Fernmeldeturm, Märchenparadies), Sternwartenweg
# und Gelände der Landessternwarte, Alter Hilsbacher Weg und Zufahrten des Max-Planck-Instituts/Haus der Astronomie.
# Auch private Zufahrten (im Spiel befahrbar wie am Stift Neuburg). Nicht dabei: Hohler Kästenbaumweg/Zufahrten am
# Fernmeldeturm (in OSM nur über Forstwege angebunden – wären Straßeninseln). Liste aus build/perf/koenigstuhl/scan.py.
WAYS.update({
    41279487: 4.0, 1471611635: 4.0,   # Alter Hilsbacher Weg
      # Hohler Kästenbaumweg
    22949390: 4.0, 766489583: 4.0,   # Königstuhl
    22949388: 5.0, 30488266: 5.0, 617568657: 5.0, 886247605: 5.0, 999679532: 5.0,   # Königstuhl
    40740009: 4.0,   # Königstuhlweg
    276075248: 4.0, 537014484: 4.0,   # Sternwartenweg
    77276206: 5.0, 147479819: 5.0, 150665830: 5.0, 667104742: 5.0,   # Turmweg
    35992659: 3.5, 146481662: 3.5, 219002290: 3.5,   # Zufahrt
    35992629: 4.0, 35992630: 4.0, 35992631: 4.0, 35992632: 4.0, 35992655: 4.0, 35992658: 4.0, 40740305: 4.0, 41279486: 4.0, 147432509: 4.0, 165820270: 4.0, 165820282: 4.0, 165820283: 4.0, 165820285: 4.0, 165820286: 4.0, 165820287: 4.0, 192156192: 4.0, 336657888: 4.0, 537262817: 4.0, 633603667: 4.0, 950291341: 4.0, 950291342: 4.0, 999670681: 4.0, 1304782338: 4.0, 1566581628: 4.0,   # Zufahrt
    147432510: 4.5,   # Zufahrt
    147479820: 5.0,   # residential
})

# Hofzufahrten der Wachen (feuerwache.py) – Einfahrt vom Baumschulenweg, Umfahrt um den Hauptbau, Westhof;
# Gerätehaus Handschuhsheim/Neuenheim: Zufahrt von der Berliner Straße und Stich vor die Tore.
WAYS.update({253242054: 6.5, 253242053: 6.0, 1230832331: 6.0, 1230832332: 5.0,
             1010718457: 5.0, 1076120707: 6.0})


# Leonie-Wild-Straße über die A 5 – der Brückenweg selbst fehlte
# in der Extraktion, die Rampen endeten 42 m voneinander im Leeren (Absturz bei E 473790 / N 5471177).
WAYS.update({165807648: 5.0})


# Zufahrten zur
# Steinsbergschule (steinsberg.py). Die Extraktion kennt in Sinsheim-Nord keine Wohnstraßen – angebunden wird von der
# Wilhelmstraße über die Alte Daisbacher Straße (bis zum Feldweg-Abzweig) und von Süden über „Zum Friedhof“ zur
# Westseite der Schule; dazu Parkplatz-Zufahrt und Fahrgassen (OSM 254790219–224) und die Schulzufahrt im Norden.
WAYS.update({296457736: 6.0, 101267958: 6.0, 1391841042: 5.5,                       # Alte Daisbacher Straße
             31586307: 5.5, 188786248: 5.5, 1391778021: 5.5, 1391778022: 5.0,     # Zum Friedhof
             1551305396: 4.5, 1551305395: 4.5, 1551305399: 4.5,                   # Zufahrt Westseite
             1391455936: 4.5, 1391455910: 4.5, 1391455917: 4.5, 1391455932: 4.5,  # Schulzufahrt West/Nord
             1391455925: 4.0, 1391455927: 4.0,                                    # Verbindung zum Friedhofsweg
             223077362: 5.0,                                                      # Schulzufahrt Nord
             254790224: 6.0, 254790219: 5.5, 254790220: 5.0, 254790221: 5.5,      # Parkplatz: Zufahrt + Fahrgassen
             254790222: 5.5, 254790223: 5.5,
             1391778025: 4.0})                                                    # Zufahrt alte Schule / Sporthalle


def extra_roads(roads):
    if not FILE.exists():
        return []
    have = {r["id"] for r in roads}
    with open(FILE, "rb") as f:
        return [dict(w, xy=np.array(w["xy"], float), nodes=list(w["nodes"])) for w in pickle.load(f)
                if w["id"] in WAYS and w["id"] not in have]


def scan():
    import osmium
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, 25832, always_xy=True)
    got = []

    class H(osmium.SimpleHandler):
        def way(self, w):
            if w.id not in WAYS:
                return
            ll = np.array([(n.lon, n.lat) for n in w.nodes])
            x, y = tr.transform(ll[:, 0], ll[:, 1])
            t = w.tags
            got.append(dict(id=w.id, hw=t.get("highway"), xy=np.stack([x, y], 1), nodes=[n.ref for n in w.nodes],
                            name=t.get("name", ""), ref=t.get("ref", ""), lanes=t.get("lanes"),
                            width=WAYS[w.id] or t.get("width"), oneway=t.get("oneway", "no"),
                            bridge=t.get("bridge", "no") not in ("no",), tunnel=t.get("tunnel", "no") not in ("no",),
                            layer=int(t.get("layer", "0")) if t.get("layer", "0").lstrip("-").isdigit() else 0,
                            surface=t.get("surface", ""), junction=t.get("junction", ""), brf=None, fsz=None))
    H().apply_file(str(OSM_DIR / "karlsruhe-regbez.osm.pbf"), locations=True)
    miss = set(WAYS) - {g["id"] for g in got}
    if miss:
        raise SystemExit(f"nicht gefunden: {sorted(miss)}")
    with open(FILE, "wb") as f:
        pickle.dump(got, f)
    for g in got:
        d = np.linalg.norm(np.diff(g["xy"], axis=0), axis=1).sum()
        print(f"  {g['id']} {g['hw']} {g['name']} {d:.0f} m, Einbahn {g['oneway']}")
    print("->", FILE)


if __name__ == "__main__":
    scan() if sys.argv[1:] == ["scan"] else print(__doc__)
