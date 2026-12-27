"""Erzeuge die Eingabedaten für Paket 11 aus den lokalen Basis-DLM- und Straßendaten.
Aufruf aus der Projektwurzel mit python -B pipeline/paket11_daten.py, danach
paket11_felder.py, paket11_fenster.py, paket11_fassaden.py und paket11_pruefung.py. Es werden nur Bauprodukte geschrieben.
"""
import pickle
from pathlib import Path
import pyogrio
import shapely as sh
import roads

OUT = Path('build/paket11')
BBOX = (464800, 5458200, 480500, 5484200)
# Ausschlussabstand in Metern. Null kennzeichnet die Auswahl der Ackerflächen.
LAYERS = {'veg01_f': 0, 'ver02_l': 5, 'ver03_l': 12, 'gew01_f': 9,
          'gew01_l': 8, 'ver01_f': 6, 'ver04_f': 15, 'veg03_f': 3}


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    for name, distance in LAYERS.items():
        path = Path('data/bdlm/ex') / (name+'.shp')
        columns = ['VEG', 'OBJID'] if distance == 0 else []
        df = pyogrio.read_dataframe(path, columns=columns, bbox=BBOX)
        if df.crs.to_epsg() != 25832:
            raise ValueError(f'UTM32 erwartet, Projektion von {name} kontrollieren')
        if distance == 0:
            df = df[df.VEG == '1010']
        items = (sh.make_valid(df.geometry.to_numpy()), distance,
                 df.OBJID.tolist() if distance == 0 else [])
        (OUT / (name+'.pkl')).write_bytes(pickle.dumps(items))
        print(name, len(df))
    (OUT / 'roads.pkl').write_bytes(pickle.dumps(roads.load_roads()))


if __name__ == '__main__':
    main()

