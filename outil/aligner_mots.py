"""Placer les mots d'enregistrements que personne ne minute, avec `quran-word-align`.

À lancer avec l'interpréteur où l'outil de Voltaro Studio (licence MIT) est
installé, pas celui du banc : le modèle n'est chargé qu'une fois.

    <python> outil/aligner_mots.py <voix> …

Une voix se décrit dans `VOIX`. Un fichier de mp3quran est pris, aligné puis
effacé ; restent `cache/aligne/<voix>/<nom>.json` (le format de Voltaro),
`cache/enveloppe/<voix>/<nom>.npy` (le volume, 10 ms) et
`cache/aligne/<voix>/fichiers.json` (adresse et taille de chaque son).
Reprend où il s'était arrêté.
"""

import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from urllib.parse import quote
from pathlib import Path

import numpy as np
from quran_word_align.align import Model, Recording, align_ayahs, follow, mushaf_words, next_words

CACHE = Path(__file__).resolve().parent.parent / "cache"
CDN = "https://cdn.mp3quran.net/audio/"
ARCHIVE = "https://archive.org/download/alfirdwsiy1433_gmail_058_2wrutrtr575357trryikikythwruwrjhwru01709/"
# Jaafar As-Saadi : les 17, 30 et 41 de ce dossier ne sont que des extraits, et la 18 vient d'une
# prière ; la 17 et la 18 du studio sont dans un autre dépôt (`SAADI_STUDIO`).
SAADI = "https://archive.org/download/jafar-al-saadi/"
SAADI_STUDIO = {
    n: f"https://archive.org/download/a51208aaaaaaaaaaaaaa/{quote(nom)}"
    for n, nom in {"017": "017 - الإسراء.mp3", "018": "018 - الكهف.mp3"}.items()
}

# voix → (lecture chez Voltaro, dossier local ou adresse)
VOIX = {
    "achoura-warsh": ("warsh", CACHE / "achoura"),
    "saadi-warsh": ("warsh", CACHE / "saadi"),
    "bentahar-warsh": ("warsh", CACHE / "bentahar" / "mp3" / "warsh"),
    "bentahar": ("hafs", CACHE / "bentahar" / "mp3" / "hafs"),
    "maslati-qalun": ("qalun", CDN + "nour-al-din-al-maslati/r1/"),
    "abdulkareem-warsh": ("warsh", CDN + "muhammad-abdulkareem/r2/"),
    "saltani-shuba": ("shubah", CDN + "muftah-saltani/r4/"),
    "souilass-warsh": ("warsh", CDN + "younes-souilass/r1/"),
    "ifrad-warsh": ("warsh", CDN + "rachid-ifrad/r1/"),
    "sheim-warsh": ("warsh", CDN + "abdelaziz-sheim/r1/"),
    # Sourates que mp3quran a remplacées depuis le jeu v3.8 de Voltaro (voir `SEULES`).
    "muhammad-abdulkareem": ("hafs", CDN + "muhammad-abdulkareem/r1/"),
    "rachid-belalia-warsh": ("warsh", CDN + "rachid-belalia/r1/"),
    "abdelmoujib-benkirane-warsh": ("warsh", CDN + "abdelmoujib-benkirane/r1/"),
}
SEULES = {"muhammad-abdulkareem": ["038"], "rachid-belalia-warsh": ["094"], "abdelmoujib-benkirane-warsh": ["013"]}


def volume(f: Path) -> np.ndarray:
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-ac", "1", "-ar", "8000", "-f", "s16le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(pcm, np.int16)
    x = x[: len(x) // 80 * 80].reshape(-1, 80).astype(np.float32) / 32768
    return np.clip(20 * np.log10(np.sqrt((x**2).mean(1)) + 1e-6), -120, 0).astype(np.int8)


def liste(source) -> list[tuple[str, int]]:
    """(nom sans extension, taille), les plus courts d'abord."""
    if isinstance(source, Path):
        return sorted(((f.stem, f.stat().st_size) for f in source.glob("*.mp3") if ".tmp" not in f.name), key=lambda t: t[1])
    for r in json.loads((CACHE / "mp3quran" / "reciters.json").read_text(encoding="utf-8"))["reciters"]:
        for m in r["moshaf"]:
            if m["server"] == source:
                return [(f"{int(s):03d}", 0) for s in reversed(m["surah_list"].split(","))]
    raise SystemExit(f"{source} : inconnu de mp3quran")


def prendre(url: str, f: Path) -> None:
    for essai in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=120) as r:
                f.write_bytes(r.read())
            return
        except OSError:
            if essai == 3:
                raise
            time.sleep(5 * (essai + 1))


def une(voix: str, modele: Model) -> None:
    lecture, source = VOIX[voix]
    mots = mushaf_words(lecture)
    sortie, env = CACHE / "aligne" / voix, CACHE / "enveloppe" / voix
    sortie.mkdir(parents=True, exist_ok=True)
    env.mkdir(parents=True, exist_ok=True)
    fiche = sortie / "fichiers.json"
    fichiers = json.loads(fiche.read_text()) if fiche.exists() else {}
    debuts = {}
    manifeste = CACHE / "bentahar" / "manifeste.json"
    if voix.startswith("bentahar"):
        for s, parts in json.loads(manifeste.read_text())[lecture].items():
            for k, p in enumerate(parts):
                debuts[f"{int(s):03d}" + (f"-{k:02d}" if len(parts) > 1 else "")] = (p["v"] or [1])[0]
    for nom, _ in [(n, 0) for n in SEULES[voix]] if voix in SEULES else liste(source):
        cible = sortie / f"{nom}.json"
        if cible.exists():
            continue
        t0 = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                if isinstance(source, Path):
                    f = source / f"{nom}.mp3"
                    url = None
                    if voix == "achoura-warsh":
                        url = ARCHIVE + f.name
                    elif voix == "saadi-warsh":
                        url = SAADI_STUDIO.get(nom, SAADI + f.name)
                else:
                    f, url = Path(tmp) / f"{nom}.mp3", f"{source}{nom}.mp3"
                    prendre(url, f)
                s = int(nom[:3])
                rec = Recording.hear(f, modele)
                fenetres = follow(rec, mots, s, debuts.get(nom, 1)).get(s, [])
                res = align_ayahs(s, rec, fenetres, mots, 1.0, then=next_words(s, mots))
                np.save(env / f"{nom}.npy", volume(f))
                fichiers[nom] = [url, f.stat().st_size]
            except Exception as err:  # une sourate ratée n'arrête pas la voix
                print(voix, nom, "RATÉ", repr(err)[:200], flush=True)
                continue
        fiche.write_text(json.dumps(fichiers))
        cible.write_text(json.dumps({str(a): [list(w) for w in ws] for a, ws in res.items()}))
        conf = [w[3] for ws in res.values() for w in ws]
        print(voix, nom, len(res), "versets,", sum(c < 0.3 for c in conf), "mots faibles sur", len(conf), f"{time.time() - t0:.0f} s", flush=True)
    print(voix, "FINI", flush=True)


if __name__ == "__main__":
    modele = Model()
    for v in sys.argv[1:]:
        une(v, modele)
