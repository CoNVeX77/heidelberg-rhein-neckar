"""Probebau des Blocks 495_5466 ohne und mit den Ortsstraßen aus reich_netz.py.

    python reich_bau.py block ORDNER ohne|mit [ART]     -> ORDNER/ohne|ART/block_495_5466.kn5

Kein prepare: Die Längsprofile der vorhandenen Straßen bleiben die aus data/chain_profiles.pkl, die Ortsstraßen schließen an deren Höhe an
(reich_netz.einbau). build/kn5, build/gehweg_dz und data/ werden nur gelesen.
"""
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True


def block(o, art, name=None):
    mit = art == "mit"
    name = name or art
    if mit:
        import reich_netz as netz
        netz.einbau(o / f"dz_{name}")
    else:
        import chains
        import emmertsgrund_netz as E
        E.einbau(chains.CACHE, o / f"dz_{name}", None, False)
    import build
    build._init_worker()
    ziel = o / name
    ziel.mkdir(parents=True, exist_ok=True)
    p, s = build.build_block(495, 5466, build._W["roads"], build._W["tree"], ziel)
    if mit:
        import reich_naht
        reich_naht.schliessen(p)
        import numpy as np
        import reich_fuss
        reich_fuss.nacharbeiten(p, o / "ohne" / p.name, [np.c_[np.asarray(r["xy"], float)[:, 0] - 476000, 5469000 - np.asarray(r["xy"], float)[:, 1]] for r in netz.wege()])
        import reich_feldweg
        reich_feldweg.anschliessen(p)
        reich_feldweg.gehweg_glaetten(p)
        reich_fuss.nacharbeiten(p, o / "ohne" / p.name, [np.c_[np.asarray(r["xy"], float)[:, 0] - 476000, 5469000 - np.asarray(r["xy"], float)[:, 1]] for r in netz.wege()])
    print(p.name, name, s, f"{p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    t = time.time()
    o = Path(sys.argv[2]).resolve()
    o.mkdir(parents=True, exist_ok=True)
    block(o, *sys.argv[3:5])
    print(round(time.time() - t), "s")
