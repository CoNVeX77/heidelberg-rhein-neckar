# Änderungen

## 1.5.0 – 2026-12-27

Der Kartenumfang bleibt bei 463 Blöcken, die Layouts sind dieselben wie in 1.0.

Neue Gebiete und Modelle

- Emmertsgrund und Boxberg: Wohnstraßen, Häuser, Bäume und Laternen
- Campbell Barracks in der Südstadt mit befahrbarer Tordurchfahrt
- Klinik Speyererhof, Max-Planck-Institut für Kernphysik und EMBL mit ihren Zufahrten und einem befahrbaren Parkdeck
- Reichartshausen: 85 Ortsstraßen und ein berichtigter Minikreisel
- Nordschleife: Ausbau von Zufahrt, Streckensicherung, Camping, Umgebung und Licht
- Tiefburg, Straßennamen, Felder, Feldränder und Hausgiebel detaillierter

Fahrbahn und Brücken

- Brücken und Unterführungen: Höhenstufen und Kuppen an den Deckenden geglättet, Durchfahrten freigeräumt, dazu Geländer, Gesimse,
  Widerlager und Pfeilerköpfe
- L 590 und L 532: Die durchgehende Straße behält an den Einmündungen ihr Höhenprofil
- B 36 in Mannheim auf richtiger Höhe, Kohle-Bandbrücke an der Straße Rheinfähre angehoben
- Leitplanken und Wegweiser, die in der Fahrbahn standen, versetzt oder entfernt
- Hockenheimring: ein Asphalt für Bahn, Rand, Boxengasse und Auslauf, Kies in den Kiesbetten

Landschaft und Darstellung

- Baumlose Waldhänge im Odenwald und an der Nordschleife begrünt
- Bäume im Neckar entfernt
- Schwarze Flächen an Gebäuden, Brücken, Schienen und Leitplanken behoben (fehlende Normalen)
- Zu starkes, schiefes Asphaltrelief korrigiert
- Winterstimmung im Export abgeschaltet

Verkehr und Navigation

- KI-Verkehr fährt nur noch auf Autobahnen und ihren Rampen. Ein- und Ausfädelungen überarbeitet; Prüfskripte
  `autobahnverkehr/abnahme.py` und `autobahnverkehr/pruefung.py` (Grenzwert 0,30 m Ausschlag zur Gegenseite). `ki42.py` braucht die
  Eingabedatei `netz/farbe.npz` (Lage der Markierungen), die nicht beiliegt
- Navigation kennt die Straßen in Emmertsgrund, Boxberg und auf dem Campus

Pipeline

- Letzte Exportstufe `hd_abschluss.py`: Korrekturen, die auf den fertigen Modellen aufsetzen, in fester Reihenfolge
- Blockläufe lassen sich in einen eigenen Ordner schreiben und auf zwei Rechner verteilen (`BAU_FREIGABE` in `config_local.py`)
- Zwischenspeicher für die Ausbaupakete (`hd_paketcache.py`)
- Fassaden und Gleise entstehen bei jedem Lauf in derselben Reihenfolge
- Tests für einen Teil der neuen Stufen (`test_*.py`)
- **Einschränkung:** `make_track.py` setzt fertige Zwischenmodelle voraus, die nicht im Repository liegen, siehe README

## 1.0.0 – 2026-12-17

Erste öffentliche Fassung.

- Karte aus amtlichen Geodaten und OpenStreetMap: 463 Blöcke zu je 2 × 2 km, von Mannheim über Heidelberg bis Eberbach,
  Sinsheim, Bad Rappenau und Laudenbach
- Layouts: Komplett, Heidelberg, Autobahnen, Hockenheimring (Grand-Prix-Kurs und zwei historische Fassungen)
- Nordschleife aus Laserdaten, im Komplett-Layout durch einen Tunnel erreichbar
- Eigene Modelle für Brücken, Schlösser, Burgen, Schleusen, Türme und Bahnhöfe
- Ampeln, Straßenbeleuchtung, Winterstimmung, Zeitstrecken, Rundkurse, Navigation und Teleports
- KI-Verkehrsnetz für AssettoServer
