"""Bekannte Gebäude der Altstadt (und Mannheim): richtige Fassadenart und Farbe.
Die Baukörper bleiben (amtliches LoD2); hier steht nur, welches Material
ein Gebäude bekommt. Daten aus der Recherche vom 6.12. (OSM-Lage, Wikipedia; RGB aus Fotos geschätzt).

ORTE: name -> dict(pos=(Breite, Länge), r=Suchradius m um die Mitte, wand=…, rgb=(Wandfarbe), glied=(Gliederung),
                   dach=…, laden=Laden-Erdgeschoss?)
wand: "sandstein" = roter Neckartäler Sandstein (Quader), "putz_sandstein" = heller Putz mit Sandsteingliederung,
      "putz" = Putz, "glas" = Glas/Beton, "sandstein_gelb" = gelber Sandstein
Stand 6.12. abends: Die Kirchen sind im LoD2 schon „church“ (roter Sandstein). Stadthalle, UB, Haus zum Ritter,
Palais Morass und Hexenturm kommen als eigene Modelle mit Sandsteinfassade (sandsteinbau.py), Hauptbahnhof und
Mannheimer Schloss ebenso (hauptbahnhof.py, schloss_mannheim.py). styles() unten setzt den Rest: Putzbauten mit
Sandsteingliederung und abweichende Kirchenfarben. Marstall und Neue Universität: Punkt liegt im Hof, noch offen.
"""

ORTE = {
    "universitaetsbibliothek": dict(pos=(49.40996, 8.70579), r=45, wand="sandstein", rgb=(170, 90, 75), glied=(145, 75, 65), dach="schiefer", laden=False),
    "stadthalle": dict(pos=(49.41230, 8.70019), r=45, wand="sandstein", rgb=(175, 105, 90), glied=(150, 85, 75), dach="schiefer", laden=False),
    "heiliggeistkirche": dict(pos=(49.41211, 8.70966), r=35, wand="sandstein", rgb=(175, 100, 85), glied=(150, 85, 75), dach="schiefer", laden=False),
    "jesuitenkirche": dict(pos=(49.41080, 8.70770), r=35, wand="sandstein", rgb=(170, 110, 95), glied=(150, 90, 80), dach="schiefer", laden=False),
    "peterskirche": dict(pos=(49.40932, 8.70607), r=32, wand="sandstein", rgb=(160, 85, 75), glied=(140, 75, 65), dach="ziegel", laden=False),
    "providenzkirche": dict(pos=(49.41091, 8.70200), r=22, wand="putz_sandstein", rgb=(235, 232, 225), glied=(170, 90, 75), dach="schiefer", laden=False),
    "karlstor": dict(pos=(49.41414, 8.71807), r=14, wand="sandstein", rgb=(195, 140, 120), glied=(165, 110, 95), dach="stein", laden=False),
    "marstall": dict(pos=(49.41278, 8.70452), r=70, wand="sandstein", rgb=(160, 85, 70), glied=(140, 75, 65), dach="ziegel", laden=False),
    "rathaus": dict(pos=(49.41225, 8.71135), r=45, wand="putz_sandstein", rgb=(225, 222, 215), glied=(175, 110, 95), dach="schiefer", laden=False),
    "alte_universitaet": dict(pos=(49.41130, 8.70640), r=28, wand="putz_sandstein", rgb=(240, 230, 225), glied=(175, 85, 75), dach="schiefer", laden=False),
    "neue_universitaet": dict(pos=(49.41019, 8.70670), r=50, wand="putz", rgb=(230, 226, 215), glied=(190, 185, 170), dach="schiefer", laden=False),
    "haus_zum_ritter": dict(pos=(49.41161, 8.70923), r=12, wand="sandstein", rgb=(175, 95, 85), glied=(140, 75, 65), dach="schiefer", laden=True),
    "palais_morass": dict(pos=(49.41137, 8.70290), r=18, wand="sandstein", rgb=(180, 60, 55), glied=(150, 60, 55), dach="schiefer", laden=False),
    "hexenturm": dict(pos=(49.40995, 8.70673), r=7, wand="sandstein", rgb=(150, 80, 70), glied=(140, 75, 65), dach="schiefer", laden=False),
    "hauptbahnhof": dict(pos=(49.40407, 8.67571), r=45, wand="glas", rgb=(200, 198, 190), glied=(215, 210, 200), dach="flach", laden=False),
    "station_molkenkur": dict(pos=(49.40723, 8.71442), r=10, wand="putz", rgb=(230, 228, 220), glied=(230, 228, 220), dach="ziegel", laden=False),
    "mannheimer_schloss": dict(pos=(49.48368, 8.46276), r=230, wand="putz_sandstein", rgb=(220, 185, 135), glied=(150, 65, 55), dach="schiefer", laden=False),
    "jesuitenkirche_mannheim": dict(pos=(49.48624, 8.46091), r=38, wand="sandstein", rgb=(190, 130, 115), glied=(160, 100, 90), dach="schiefer", laden=False),
    "christuskirche_mannheim": dict(pos=(49.48464, 8.48071), r=30, wand="sandstein_gelb", rgb=(215, 195, 150), glied=(190, 170, 130), dach="kupfer", laden=False),
}

# (Kachel, LoD2-Mitte E/N) -> (Fassadentyp oder None = behalten, RGB, Laden-EG) – Mitten am 6.12. aus lod2.parse gelesen
STILE = {
    "providenzkirche": ((478, 5473), (478383.6, 5473177.0), None, (235, 232, 225), False),
    "rathaus": ((479, 5473), (479064.4, 5473328.4), "burghouse", (225, 222, 215), False),
    "alte_universitaet": ((478, 5473), (478712.5, 5473222.4), "burghouse", (240, 230, 225), False),
    "station_molkenkur": ((479, 5472), (479284.4, 5472766.3), "res", (230, 228, 220), False),
    "christuskirche_mannheim": ((462, 5481), (462390.0, 5481463.0), None, (215, 195, 150), False),
}


def styles(ke, kn, c, cats, colors, gf):
    """Fassadentyp/Farbe einzelner Wahrzeichen (Aufruf aus build.building_styles)."""
    import numpy as np
    import facades
    for tile, (e, n), typ, rgb, laden in STILE.values():
        if tile != (ke, kn):
            continue
        m = (np.abs(c[:, 0] - e) < 1.0) & (np.abs(c[:, 1] - n) < 1.0)
        if typ:
            cats[m] = typ
        colors[m] = facades.display_color(facades.nearest_color(rgb))
        gf[m] = laden
