"""LGL-Daten für die Erweiterungsblöcke (config.EXTRA_BLOCKS) laden.

dgm1, LoD2, dom1, ndom1 über download.py; dop20 einmal laden und als data/dop (2000 px) + data/dop_hi (4096 px) ablegen.
Wiederaufnehmbar. Datenquelle: LGL, www.lgl-bw.de, dl-de/by-2-0
python bonfeld_download.py
"""
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

from PIL import Image

import download as D
from config import DATA, DOP_DIR, EXTRA_BLOCKS

HI = DATA / "dop_hi"


def do_dop_both(e, n):
    want = [d / f"{e + de}_{n + dn}.jpg" for d in (DOP_DIR, HI) for de in (0, 1) for dn in (0, 1)]
    if all(p.exists() for p in want):
        return "skip"
    blob = D.fetch(f"{D.BASE}/dop20/dop20rgb_32_{e}_{n}_2_bw.zip")
    if blob is None:
        return "404"
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for name in z.namelist():
            if not name.endswith(".tif"):
                continue
            m = D.KM_RE.search(name)
            ke, kn = int(m.group(1)), int(m.group(2))
            img = Image.open(io.BytesIO(z.read(name))).convert("RGB")
            img.resize((2000, 2000), Image.LANCZOS).save(DOP_DIR / f"{ke}_{kn}.jpg", quality=90)
            img.resize((4096, 4096), Image.LANCZOS).save(HI / f"{ke}_{kn}.jpg", quality=92)
    return "ok"


def main():
    HI.mkdir(exist_ok=True)
    (DATA / "ndom").mkdir(exist_ok=True)
    jobs = [(name, fn, e, n) for e, n in EXTRA_BLOCKS
            for name, fn in (("dgm", D.do_dgm), ("lod2", D.do_lod2), ("dom", D.do_dom), ("ndom", D.do_ndom), ("dop", do_dop_both))]
    t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        futs = {ex.submit(fn, e, n): (name, e, n) for name, fn, e, n in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                res = f.result()
            except Exception as exc:  # noqa: BLE001
                res = f"FEHLER {exc}"
            print(f"[{i}/{len(jobs)}] {futs[f]} {res} {time.time() - t0:.0f}s", flush=True)
    print("fertig")


if __name__ == "__main__":
    main()
