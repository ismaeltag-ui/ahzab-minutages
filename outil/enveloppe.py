"""Le volume d'un enregistrement, toutes les 10 ms, en dB (int8), sans garder l'audio.

    py -m outil.enveloppe <récitateur chez Voltaro> …   # → cache/enveloppe/<réc>/<sss>.npy

ffmpeg lit le MP3 à son adresse et le réduit au fil de l'eau : rien n'est écrit
sur le disque que l'enveloppe (une douzaine de Mo par récitation).
"""

from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .commun import CACHE

SR = 8000
PAS = 10  # ms
DOSSIER = CACHE / "enveloppe"


def enveloppe(source: str) -> np.ndarray:
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-reconnect", "1", "-reconnect_on_network_error", "1", "-reconnect_delay_max", "20"][: 9 if source.startswith("http") else 3]
        + ["-i", source, "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
        capture_output=True,
    )
    if p.returncode or not p.stdout:
        raise RuntimeError(p.stderr.decode(errors="replace")[-300:])
    x = np.frombuffer(p.stdout, np.int16)
    n = SR * PAS // 1000
    x = x[: len(x) // n * n].reshape(-1, n).astype(np.float32) / 32768
    return np.clip(20 * np.log10(np.sqrt((x**2).mean(1)) + 1e-6), -120, 0).astype(np.int8)


def relever(rec: str, s: int, url: str) -> str | None:
    f = DOSSIER / rec / f"{s:03d}.npy"
    if f.exists():
        return None
    for essai in range(3):
        try:
            e = enveloppe(url)
            break
        except RuntimeError as err:
            note = f"{rec} {s:03d} : {err}"
    else:
        return note
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, e)
    return None


if __name__ == "__main__":
    from .voltaro import _fichiers

    for rec in sys.argv[1:]:
        with ThreadPoolExecutor(max_workers=5) as ex:
            notes = [n for n in ex.map(lambda s: relever(rec, s, _fichiers()[(rec, s)][0]), range(1, 115)) if n]
        print(rec, "fini", *notes, sep="\n  " if notes else " ", flush=True)
