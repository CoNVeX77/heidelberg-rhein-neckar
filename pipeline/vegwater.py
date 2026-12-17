"""Basis-DLM: Waldflächen (Laub/Nadel/Misch) und Gewässerflächen (mit Wasserspiegelhöhe) -> Pickle.

Datenquelle: LGL, www.lgl-bw.de, dl-de/by-2-0
"""
import glob
import pickle
import warnings

import numpy as np
import pyogrio
import shapely

from config import DATA, E_MAX, E_MIN, N_MAX, N_MIN

BD = DATA / "bdlm"
BB = (E_MIN * 1000 - 200, N_MIN * 1000 - 200, E_MAX * 1000 + 200, N_MAX * 1000 + 200)


def _shp(name):
    return glob.glob(str(BD / "ex" / "**" / f"{name}.shp"), recursive=True)[0]


def main():
    warnings.filterwarnings("ignore")
    wald = pyogrio.read_dataframe(_shp("veg02_f"), bbox=BB)
    forests = [(shapely.to_wkb(g), str(v)) for g, v in zip(wald.geometry.values, wald["VEG"].astype(str))]
    gew = pyogrio.read_dataframe(_shp("gew01_f"), bbox=BB)
    waters = []
    for g, w, nm in zip(gew.geometry.values, gew["WSG"], gew["NAM"].astype(str)):
        try:
            h = float(w)
        except (TypeError, ValueError):
            h = np.nan
        waters.append((shapely.to_wkb(g), h, nm))
    pickle.dump(dict(forests=forests, waters=waters), open(BD / "vegwater.pkl", "wb"))
    print(f"{len(forests)} Waldflächen, {len(waters)} Gewässerflächen "
          f"({sum(not np.isnan(h) for _, h, _ in waters)} mit Wasserspiegelhöhe)")


if __name__ == "__main__":
    main()
