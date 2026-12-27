"""Ausgabeordner für neue Blockläufe: <Freigabe>/Builds/<Lauf>/<Rechner>/kn5.

Ein Lauf lässt sich auf zwei Rechner verteilen, die denselben Ordner sehen. Der Pfad steht als BAU_FREIGABE in config_local.py;
ohne Angabe liegt alles auf dem eigenen Rechner unter build/laeufe."""
import json
from pathlib import Path
import re
import time
import uuid

PC = "hauptrechner"
NAS = "worker"
try:
    from config_local import BAU_FREIGABE
except ImportError:
    BAU_FREIGABE = None
FREIGABE = Path(BAU_FREIGABE) if BAU_FREIGABE else None
LOKAL = Path(__file__).resolve().parents[1] / "build" / "laeufe"


def run_name(name=None):
    if name is None:
        name = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    if (not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,87}", name) or name.endswith(".")
            or name.split(".")[0].upper() in {"AUX", "CON", "NUL", "PRN", *("LPT"+str(i) for i in range(10)),
                                               *("COM"+str(i) for i in range(10))}):
        raise ValueError(f"Unzulässiger Laufname {name!r}")
    return name


def project():
    if FREIGABE is None:
        LOKAL.mkdir(parents=True, exist_ok=True)
        return LOKAL
    if not FREIGABE.is_dir():
        raise RuntimeError(f"Gemeinsamer Bauordner nicht erreichbar: {FREIGABE}")
    return FREIGABE


def location(name, machine):
    if machine not in (PC, NAS):
        raise ValueError(machine)
    p = project()
    rel = Path("Builds") / run_name(name) / machine
    path = p / rel
    if path.resolve() != p.resolve() / rel:
        raise ValueError("Unerwartete Verknüpfung im Ausgabeordner")
    return path


def start(name, machine):
    folder = location(name, machine)
    folder.mkdir(parents=True, exist_ok=False)
    out = folder / "kn5"
    out.mkdir()
    print(f"Neue Blockausgabe {out}", flush=True)
    return out


def expected(blocks):
    names = [f"block_{int(e)}_{int(n)}.kn5" for e, n in blocks]
    if not names or len(set(names)) != len(names):
        raise ValueError("Blockliste ist leer oder enthält Duplikate")
    return set(names)


def finish(out, blocks):
    names = expected(blocks)
    actual = {p.name for p in out.glob("*.kn5")}
    if actual != names:
        raise ValueError(f"Blockliste abweichend: {len(names-actual)} fehlen, {len(actual-names)} zusätzlich")
    sizes = {n: (out / n).stat().st_size for n in sorted(names)}
    if min(sizes.values()) < 16:
        raise ValueError("Leere oder abgeschnittene KN5")
    marker = out.parent / "fertig.json"
    tmp = marker.with_suffix(".tmp")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(sizes, f, indent=2)
    tmp.replace(marker)


def inputs(name, blocks):
    wanted, files = expected(blocks), {}
    for machine in (PC, NAS):
        folder = location(name, machine)
        if not folder.exists():
            continue
        marker = folder / "fertig.json"
        if not marker.is_file():
            raise ValueError(f"{machine} noch nicht vollständig: {folder}")
        rows = json.loads(marker.read_text(encoding="utf-8"))
        out = folder / "kn5"
        if set(rows) != {p.name for p in out.glob("*.kn5")}:
            raise ValueError("Bestand seit Abschluss geändert")
        for n, size in rows.items():
            p = out / n
            if (n not in wanted or n in files or p.resolve() != folder.resolve() / "kn5" / n
                    or size < 16 or p.stat().st_size != size):
                raise ValueError(f"Unerwarteter, überlappender oder geänderter Block {n}")
            files[n] = p
    if set(files) != wanted:
        raise ValueError(f"{len(wanted - files.keys())} Blöcke fehlen in {name}")
    return [files[k] for k in sorted(files)]
