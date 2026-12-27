# Datenquellen und Lizenzen

Die MIT-Lizenz gilt nur für den Code in diesem Repository. Rohdaten, Scans und Texturen sind **nicht enthalten**. Wer damit
eine Strecke baut und weitergibt, muss die Bedingungen der jeweiligen Quelle selbst einhalten.

Die Tabellen unter `pipeline/` (`*.json`, `*.csv`, `*.npz`: Lage und Höhe von Laternen, Wegpunkten, Schildern, Brücken und Fahrbahnen)
sind aus OpenStreetMap und amtlichen Höhendaten abgeleitet. Für sie gelten die Bedingungen dieser Quellen: © OpenStreetMap-Mitwirkende,
ODbL 1.0; LGL, www.lgl-bw.de, © HVBG und ©GeoBasis-DE / LVermGeoRP (2025), alle dl-de/by-2-0, bearbeitet.

| Quelle | Verwendung | Lizenz und Nennung |
|---|---|---|
| LGL Baden-Württemberg: DGM1, DOM1, nDOM1, DOP20, LoD2, Basis-DLM | Gelände, Luftbild, Gebäude, Straßenbreiten | [dl-de/by-2-0](https://www.govdata.de/dl-de/by-2-0), „LGL, www.lgl-bw.de“ |
| LVermGeo Rheinland-Pfalz | westlicher Kartenrand, Nordschleife | dl-de/by-2-0, „©GeoBasis-DE / LVermGeoRP“ mit Jahr |
| HVBG Hessen | nördlicher und östlicher Kartenrand | dl-de/by-2-0, „© HVBG“ |
| OpenStreetMap | Straßen, Gleise, Schilder, Ausstattung | [ODbL 1.0](https://www.openstreetmap.org/copyright), „© OpenStreetMap-Mitwirkende“ |
| Mapillary | gemessene Fassadenfarben | CC BY-SA 4.0 |
| Landesamt für Denkmalpflege BW, 3D-Scans auf Sketchfab | Schlösser und Burgen (`landmarks.py`) | CC BY-NC 4.0, **keine kommerzielle Nutzung** |

## Nicht enthaltene Texturen

Baum-, Gras- und einige Straßentexturen stammen im Original aus einem DrivEarth-Export und dürfen hier nicht verteilt
werden. Wer selbst baut, legt eigene Dateien unter `data/import_assets/` ab. Zwingend nötig sind `trees.dds` (Baumatlas) und
`grass.dds`; für die meisten anderen gibt es einen erzeugten Ersatz. Für die Ausbaupakete, die Brückenstufe und die Nordschleife
sind zusätzlich `asphalt.dds`, `asphalt_nm.dds`, `forest.dds` und die Dateien unter `de2/` nötig.

Maße und Ansichten einzelner Bauwerke sind nach Wikipedia, Wikimedia Commons und Structurae nachgebaut (nur als Vorlage,
keine Bilder übernommen). Die OpenStreetMap-Auszüge kommen über Geofabrik.

## Marken

Das Projekt steht in keiner Verbindung zu Kunos Simulazioni, zum Nürburgring, zum Hockenheimring oder zu den auf der Karte
vorkommenden Unternehmen. Die Modelle werden ohne Logos gebaut.

Das Kartenbild in `docs/` enthält Luftbilddaten: LGL, www.lgl-bw.de; ©GeoBasis-DE / LVermGeoRP; © HVBG (alle dl-de/by-2-0,
bearbeitet) sowie Straßendaten © OpenStreetMap-Mitwirkende (ODbL).
