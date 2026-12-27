# Heidelberg – Rhein-Neckar für Assetto Corsa

Python-Pipeline, die aus amtlichen Geodaten und OpenStreetMap eine frei befahrbare Karte der Region Heidelberg /
Rhein-Neckar für Assetto Corsa baut: rund 1.850 km² mit Autobahnen, Städten, Neckartal, Hockenheimring und Nordschleife.

![Übersicht der Karte](docs/karte.jpg)

> **English:** Python pipeline that generates a free-roam Assetto Corsa map of the Heidelberg / Rhine-Neckar region from
> open geodata. This repository contains code and a few small coordinate tables, no track download. Comments and documentation are in German.

## Was hier liegt und was nicht

Das Repository enthält den Code und einige kleine Tabellen mit Koordinaten und Höhen, die einzelne Module brauchen. Es enthält keine
fertige Strecke, keine Rohdaten der Vermessungsämter und keine fremden Texturen.

Die Pipeline ist an einer einzigen Karte gewachsen und kein fertiges Werkzeug für beliebige Regionen. Ein vollständiger Neubau
aus einem leeren Ordner wurde **nicht** durchgespielt. Einige Zwischendateien sind bei der Entwicklung von Hand
oder mit Einmal-Skripten entstanden, die hier fehlen. Rechnen Sie damit, einzelne Schritte anzupassen.

Seit 1.5 gilt das besonders für den letzten Schritt: `make_track.py` baut die Ausbaupakete (`paket*.py`, `hd_*.py`) mit ein und prüft
deren Ausgangsmodelle per Prüfsumme. Diese Modelle (unter anderem `build/abschluss`, `build/paket78`, `build/paket11`) und einige daraus
erzeugte Binärdateien (`*.pkl.xz`, `*.wkb`, `ns_kronen.png`, `hd12_forest*.dds`) fehlen hier. Ohne sie bricht der Export ab. Wer
nur die Grundkarte bauen will, nimmt [Version 1.0.0](https://github.com/CoNVeX77/heidelberg-rhein-neckar/tree/v1.0.0) oder entfernt die Paketaufrufe aus `make_track.py`.

## Voraussetzungen

- Windows, Python 3.11 und Assetto Corsa mit Custom Shaders Patch
- reichlich Platz: Die fertigen Blockdateien belegen etwa 27 GB, die Rohdaten kommen hinzu
- für einzelne Schritte Blender (Vorschaubilder) und ein Mapillary-Token (Fassadenfarben)

```powershell
pip install -r requirements.txt
copy pipeline\config_local.example.py pipeline\config_local.py
```

Danach in `config_local.py` den Pfad zu Assetto Corsa eintragen, für verteilte Läufe auch `BAU_FREIGABE`. Ein Mapillary-Token gehört in `mapillary_token.txt` im
Projektordner. Beide Dateien ignoriert Git.

## Ablauf

Alle Befehle laufen im Ordner `pipeline`. Was ein Skript liest und schreibt, steht jeweils in seinem Kopf.

1. **Geodaten laden:** `download.py`, für die Nachbarländer `nachbar_download.py`, `nachbar_bilder.py` und `nachbar_lod2.py`.
   Den OSM-Auszug `karlsruhe-regbez.osm.pbf` (Geofabrik) nach `data/osm/` legen.
2. **OSM und Basis-DLM aufbereiten:** `osm_extract.py`, `osm_rail.py`, `osm_pois.py`, `osm_places.py`, `osm_areas.py`,
   `osm_tracks.py`, `dlm.py`, `vegwater.py`, `paved.py`
3. **Erweiterungen:** je Gebiet `*_roads.py` und `*_layers.py` (`bonfeld`, `nord`, `ost`, `ost2`)
4. **Gelände und Straßen bauen:** `build.py prepare`, dann `build.py all` oder einzelne Blöcke mit `build.py 477 5474`
5. **Ausstattung und Einzelmodelle:** zum Beispiel `build_trees.py`, `signs.py`, `lamps.py`, `sites.py`, `landmarks.py`
6. **Strecke zusammensetzen:** `make_track.py` schreibt sie direkt in den Streckenordner von Assetto Corsa. Vorher das Spiel
   schließen. Mit `--ausgabe NAME` entsteht sie stattdessen in einem eigenen Ordner.
7. **Optional:** `sat_map.py` (Luftbildkarte), `ai_network.py` (KI-Verkehr), `autobahnverkehr/` (Verkehr nur auf Autobahnen; `ki42.py` braucht zusätzlich `netz/farbe.npz`, nicht enthalten), `navi.py` (Navigation)

## Aufbau

| Bereich | Dateien |
|---|---|
| Grundlagen | `config.py`, `geo.py`, `kn5.py`, `kn5_read.py`, `dds.py` |
| Straßen | `roads.py`, `chains.py`, `bridges.py`, `tunnels.py`, `markings.py` |
| Gelände und Gebäude | `build.py`, `lod2.py`, `facades.py`, `daecher.py` |
| Nordschleife | `nordschleife.py`, `nordschleife_bau/` |
| Hockenheimring | `hockenheim_*.py` |
| Ortsnetze und Neubauten | `emmertsgrund_*.py`, `campus_*.py`, `reich_*.py`, `campbell.py` |
| Einmündungen der L 590 | `l590_*.py`, `vorfahrt.py` |
| Brücken nacharbeiten | `bruecken39/`, `hd_bruecken.py` |
| Letzte Exportstufe | `hd_abschluss.py` und die dort aufgerufenen `hd_*.py` |
| Ausbaupakete | `paket*.py`, `hd_paketbau.py`, `hd_paketcache.py` |
| Autobahnverkehr | `autobahnverkehr/` |
| Prüfwerkzeuge | `audit_*.py`, `check_jumps.py`, `perf_stats.py`, `test_*.py` |

## Technische Grenzen, die man kennen sollte

- Ein Kollisionsnetz darf höchstens rund 65.000 Dreiecke haben, sonst fällt das Auto durch die sichtbare Fahrbahn.
- Beginnt ein Netzname mit einer Ziffer (`1ROAD`, `1GRASS`), berechnet Assetto Corsa dafür Physik. Reine Optik braucht deshalb
  einen Namen ohne Ziffer am Anfang.
- `KEY=WALL` gehört nicht in die `surfaces.ini`, sonst fährt man durch Wände.
- Der Weltursprung in `config.py` ist fest. Wer ihn ändert, muss alles neu bauen.

## Lizenz

Der Code steht unter der [MIT-Lizenz](LICENSE). Für Daten, Scans und Texturen gelten eigene Bedingungen, siehe
[DATENQUELLEN.md](DATENQUELLEN.md). Die 3D-Scans der Schlösser und Burgen erlauben keine kommerzielle Nutzung.

Der Code ist mit Unterstützung von KI-Assistenten (Claude, GPT) entstanden.
