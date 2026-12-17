# Datenquellen und Lizenzen

Die MIT-Lizenz gilt nur für den Code in diesem Repository. Geodaten, Scans und Texturen sind **nicht enthalten**. Wer damit
eine Strecke baut und weitergibt, muss die Bedingungen der jeweiligen Quelle selbst einhalten.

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
`grass.dds`; für die meisten anderen gibt es einen erzeugten Ersatz.

## Marken

Das Projekt steht in keiner Verbindung zu Kunos Simulazioni, zum Nürburgring, zum Hockenheimring oder zu den auf der Karte
vorkommenden Unternehmen. Die Modelle werden ohne Logos gebaut.

Das Kartenbild in `docs/` enthält Luftbilddaten: LGL, www.lgl-bw.de; ©GeoBasis-DE / LVermGeoRP; © HVBG (alle dl-de/by-2-0,
bearbeitet) sowie Straßendaten © OpenStreetMap-Mitwirkende (ODbL).
