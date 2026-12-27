"""Probebau der Blöcke 477_5466 und 477_5468 ohne und mit den Straßen aus emmertsgrund_netz.py.

    python emmertsgrund_bau.py prepare ORDNER          Längsprofile mit den neuen Wegen -> ORDNER/profile.pkl (rund 3 min)
    python emmertsgrund_bau.py block ORDNER ohne|mit E N    -> ORDNER/ohne|mit/block_E_N.kn5

Alles entsteht im angegebenen Ordner. build/kn5, build/gehweg_dz und data/chain_profiles.pkl werden nur gelesen.
"""
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True


def _verdeckt(o):
    p = o / "verdeckt.json"
    r = {}
    for e, n, i in json.loads(p.read_text()) if p.exists() else ():
        r.setdefault((e, n), []).append(i)
    return r


def prepare(o):
    import emmertsgrund_netz as netz
    netz.einbau(o / "profile.pkl", o / "dz_prepare")
    import bridges
    import chains
    import roads
    r = roads.load_roads()
    bridges.init_ground_ends(r)
    chains.build(r, use_cache=False)


def block(o, art, e, n):
    import chains
    import emmertsgrund_netz as netz
    mit = art == "mit"
    netz.einbau(o / "profile.pkl" if mit else chains.CACHE, o / f"dz_{art}", _verdeckt(o), mit)
    import build
    build._init_worker()
    ziel = o / art
    ziel.mkdir(parents=True, exist_ok=True)
    p, s = build.build_block(e, n, build._W["roads"], build._W["tree"], ziel)
    print(p.name, art, s, f"{p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    t = time.time()
    o = Path(sys.argv[2]).resolve()
    o.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "prepare":
        prepare(o)
    else:
        block(o, sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    print(round(time.time() - t), "s")
