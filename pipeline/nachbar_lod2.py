"""LoD2-Gebäude der Nachbarländer auf 1-km-Kacheln verteilen.

Quelle: data/nachbar/lod2/{rlp,he}/*.zip (nachbar_bilder.py; CityGML 1.0 im AdV-Profil wie BW).
Ziel:   data/raw/lod2_nachbar/LoD2_32_<ke>_<kn>_1_NB.zip mit je einer GML – lod2.parse/closures hängen diese
        Gebäude HINTER die BW-Gebäude der Kachel (Gebäudenummern der BW-Gebäude bleiben gültig).
Zuordnung nach dem Schwerpunkt der ersten Fläche eines Gebäudes; nur Kacheln der Karte (config.tiles_1km).
Danach werden die Caches data/lod2_npz/<ke>_<kn>_v3.npz und _cl3.npz der betroffenen Kacheln gelöscht.

python nachbar_lod2.py
"""
import io
import zipfile

import numpy as np
from lxml import etree

from config import DATA, LOD2_DIR, tiles_1km

SRC = DATA / "nachbar" / "lod2"
DST = LOD2_DIR.parent / "lod2_nachbar"
NS_C = "http://www.opengis.net/citygml/1.0"
NS_G = "http://www.opengis.net/gml"
MEMBER = f"{{{NS_C}}}cityObjectMember"
POS = f"{{{NS_G}}}posList"
HEAD = (b'<?xml version="1.0" encoding="UTF-8"?>\n<core:CityModel xmlns:core="http://www.opengis.net/citygml/1.0" '
        b'xmlns:bldg="http://www.opengis.net/citygml/building/1.0" xmlns:gml="http://www.opengis.net/gml">\n')
TAIL = b"</core:CityModel>\n"


def main():
    tiles = set(tiles_1km())
    DST.mkdir(parents=True, exist_ok=True)
    tmp = DST / "_teile"
    tmp.mkdir(exist_ok=True)
    for f in tmp.glob("*.frag"):
        f.unlink()
    count, outside, nopos = {}, 0, 0
    files = sorted(SRC.glob("*/*.zip"))
    for i, zp in enumerate(files):
        with zipfile.ZipFile(zp) as z:
            for name in z.namelist():
                if not name.endswith(".gml"):
                    continue
                handles = {}
                with z.open(name) as fh:
                    for _, el in etree.iterparse(fh, tag=MEMBER, huge_tree=True):
                        pl = next(el.iter(POS), None)
                        if pl is None or not pl.text:
                            nopos += 1
                        else:
                            a = np.array(pl.text.split(), np.float64).reshape(-1, 3)
                            key = (int(a[:, 0].mean() // 1000), int(a[:, 1].mean() // 1000))
                            if key in tiles:
                                if key not in handles:
                                    handles[key] = open(tmp / f"{key[0]}_{key[1]}.frag", "ab")
                                handles[key].write(etree.tostring(el, with_tail=False) + b"\n")
                                count[key] = count.get(key, 0) + 1
                            else:
                                outside += 1
                        el.clear()
                        while el.getprevious() is not None:
                            del el.getparent()[0]
                for h in handles.values():
                    h.close()
        print(f"[{i + 1}/{len(files)}] {zp.name}: bisher {sum(count.values())} Gebäude in {len(count)} Kacheln", flush=True)
    for (e, n), k in sorted(count.items()):
        frag = tmp / f"{e}_{n}.frag"
        inner = f"LoD2_32_{e}_{n}_1_NB.gml"
        with zipfile.ZipFile(DST / f"LoD2_32_{e}_{n}_1_NB.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            z.writestr(inner, HEAD + frag.read_bytes() + TAIL)
        frag.unlink()
        for suf in ("_v3.npz", "_cl3.npz"):
            c = DATA / "lod2_npz" / f"{e}_{n}{suf}"
            if c.exists():
                c.unlink()
    tmp.rmdir()
    print(f"{sum(count.values())} Gebäude in {len(count)} Kacheln -> {DST}; außerhalb der Karte {outside}, ohne Geometrie {nopos}")


if __name__ == "__main__":
    main()
