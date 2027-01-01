"""Reprendre les minutages au mot de Voltaro Studio (`quran-word-align`).

Voltaro Studio publie, sous licence CC BY 4.0, le début et la fin de chaque mot
de 139 récitations de mp3quran, relevés sur le fichier même que mp3quran sert
(taille et empreinte de chaque MP3 comprises). Ce module les met au format du
banc (`outil/format.py`) :

- **chaque mot garde sa première prise** ; ce que l'imam redit avant d'avancer
  va dans `reprises`, que la Mémorisation saute (comme `outil/aligner.py`) ;
- **le verset couvre tout ce qui a été dit de lui**, reprises comprises ;
- **un mot mal entendu n'est pas minuté** (`-1`) : sous `CONFIANCE`, Voltaro
  mesure que l'accord avec une autre source s'effondre. Mieux vaut un verset lu
  en entier qu'une portion coupée au mauvais mot ;
- 15:7 : « لَّوْ مَا » compte pour deux mots chez Quran.com, dont l'application
  suit la numérotation, et pour un seul chez Voltaro.

- **un verset ne commence pas dans la fin du précédent**. Quand un verset finit
  en « -ūn » et que le suivant commence par « wa », le modèle entend le « wa »
  dès la fin du « -ūn » et place le départ jusqu'à une seconde trop tôt. Le
  volume (`outil/enveloppe.py`) départage : voir `attaques`. Mesuré sur 5 160
  versets dont on connaît la coupe à l'échantillon près (tables « reportées ») :
  91 départs trop tôt avant, 25 après, aucun bon départ déplacé.

Pour une voix « reportée » (`reporte-…`), les bornes des versets restent les
coupes de l'éditeur, déjà contrôlées une à une : seuls les mots sont ajoutés.

    py -m outil.voltaro convertir            # toutes les voix de VOIX
    py -m outil.voltaro convertir voltaro-qasim
    py -m outil.voltaro bilan                # ce que chaque table laisse de côté

Les données se prennent dans la publication `dataset-v3.8` du dépôt
https://github.com/voltarostudio/quran-word-align, décompressée dans
`cache/voltaro/`.
"""

from __future__ import annotations

import csv
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from .commun import CACHE, DONNEES, ecrire_json, lire_json, taille_distante
from .format import ecrire_fiche, ecrire_sourate

JEU = CACHE / "voltaro" / "quran-word-timings-mp3quran-v3.8"
VERSION = "v3.8"
# Récitateurs repris du jeu suivant (mêmes adresses et licence, pris sur Hugging Face).
VERSIONS = {"basfar": "v3.9", "abdulmohsen-qasim": "v3.9", "bukhatir": "v3.9", "mahmoud-husary-mujawwad": "v3.9"}
CONFIANCE = 0.3
JOINTURE = 250  # deux reprises que sépare un souffle n'en font qu'une

RIWAYA = {"hafs": "hafs", "warsh": "warsh", "qalun": "qalun", "shubah": "shuba"}

# table du banc → (récitateur chez Voltaro, nom)
VOIX = {
    # Hafs : les mots des voix déjà reportées (bornes de versets inchangées).
    "reporte-fares-abbad": ("fares-abbad", "Fares Abbad"),
    "reporte-ajamy": ("ajmi", "Ahmed Al-Ajamy"),
    "reporte-ghamadi": ("ghamdi", "Saad Al-Ghamadi"),
    "reporte-qahtani": ("khalid-qahtani", "Khalid Al-Qahtani"),
    "reporte-suesy": ("ali-souissi", "Ali Hajjaj As-Suesy"),
    "reporte-neana": ("ahmad-naina", "Ahmed Neana"),
    "reporte-qasim": ("abdulmohsen-qasim", "Abdulmohsen Al-Qasim"),
    "reporte-bukhatir": ("bukhatir", "Salah Bukhatir"),
    "reporte-husary-mujawwad": ("mahmoud-husary-mujawwad", "Mahmoud Khalil Al-Husary (mujawwad)"),
    "reporte-qatami": ("qatami", "Nasser Al-Qatami"),
    "reporte-sahl-yassin": ("sahl-yassin", "Sahl Yassin"),
    "reporte-ali-jaber": ("ali-jaber", "Ali Jaber"),
    # Hafs : versets et mots.
    "voltaro-johany": ("juhani", "Abdullah Al-Juhany"),
    "voltaro-baleela": ("baleela", "Bandar Baleela"),
    "voltaro-alaqimy": ("akram-alaqmi", "Akram Al-Alaqimy"),
    "voltaro-qasim": ("abdulmohsen-qasim", "Abdulmohsen Al-Qasim"),
    "voltaro-budair": ("salah-budair", "Salah Al-Budair"),
    "voltaro-sahl-yassin": ("sahl-yassin", "Sahl Yassin"),
    "voltaro-ali-jaber": ("ali-jaber", "Ali Jaber"),
    "voltaro-abdulkareem": ("muhammad-abdulkareem", "Muhammad AbdulKareem"),
    "voltaro-bukhatir": ("bukhatir", "Salah Bukhatir"),
    "voltaro-matroud": ("abdullah-matrood", "Abdullah Al-Matroud"),
    "voltaro-qatami": ("qatami", "Nasser Al-Qatami"),
    "voltaro-hudhaify": ("ali-hudhaifi", "Ali Al-Hudhaify"),
    "voltaro-basfar": ("basfar", "Abdullah Basfar"),
    "voltaro-ayyoub": ("ayyub", "Muhammad Ayyoub"),
    "voltaro-akhdar": ("ibrahim-akhdar", "Ibrahim Al-Akhdar"),
    "voltaro-dussary": ("yasser-dosari", "Yasser Ad-Dussary"),
    "voltaro-tunaiji": ("khalifa-tunaiji", "Khalifa At-Tunaiji"),
    "voltaro-husary-mujawwad": ("mahmoud-husary-mujawwad", "Mahmoud Khalil Al-Husary (mujawwad)"),
    # Warsh, Qālūn, Shuʿba : voix nouvelles.
    "voltaro-iraoui-warsh": ("muhammad-iraoui-warsh", "Muhammad Al-Iraoui"),
    "voltaro-deban-warsh": ("ahmad-deeban-warsh", "Ahmed Deban"),
    "voltaro-belalia-warsh": ("rachid-belalia-warsh", "Rachid Belalia"),
    "voltaro-benkirane-warsh": ("abdelmoujib-benkirane-warsh", "Abdelmoujib Benkirane"),
    "voltaro-gharbi-warsh": ("m-gharbi-warsh", "Mustapha Gharbi"),
    "voltaro-lharraz-warsh": ("hicham-lharraz-warsh", "Hicham Lharraz"),
    "voltaro-tarabulsi-qalun": ("ahmad-tarabulsi-qalun", "Ahmed At-Tarabulsi"),
    "voltaro-daawob-qalun": ("tareq-daawob-qalun", "Tareq Abdul Ghani Daawob"),
    "voltaro-akri-qalun": ("marwan-akri-qalun", "Marwan Al-Akri"),
    "voltaro-abusnaina-qalun": ("muhammad-abusnaina-qalun", "Muhammad Abu Sneina"),
    "voltaro-qeniwa-qalun": ("muhammad-qeniwa-qalun", "Muhammad Al-Amin Qeniwa"),
    "voltaro-kshidan-qalun": ("ibrahim-kshidan-qalun", "Ibrahim Kshidan"),
    "voltaro-deban-shuba": ("ahmad-deeban-shubah", "Ahmed Deban"),
}


# table du banc → (voix de `outil/aligner_mots.py`, nom, lecture chez Voltaro, d'où vient le son)
# Que personne ne minute : les mots sont placés ici avec le même outil.
LOCALES = {
    "voltaro-achoura-warsh": ("achoura-warsh", "Abdul Muttalib Ibn Achoura", "warsh", "archive.org, 45 sourates, voie d'al-Asbahani"),
    "voltaro-saadi-warsh": ("saadi-warsh", "Jaafar As-Saadi", "warsh", "archive.org, 23 sourates, studio Abou Othman pour les 19 premières"),
    "voltaro-bentahar": ("bentahar", "Ibrahim Bentahar", "hafs", "chaîne YouTube @ibrahim.bentahar, avec son accord"),
    "voltaro-bentahar-warsh": ("bentahar-warsh", "Ibrahim Bentahar", "warsh", "chaîne YouTube @ibrahim.bentahar, avec son accord"),
    "voltaro-maslati-qalun": ("maslati-qalun", "Nour Al-Din Al-Maslati", "qalun", "mp3quran.net, lecture 10927"),
    "voltaro-abdulkareem-warsh": ("abdulkareem-warsh", "Muhammad AbdulKareem", "warsh", "mp3quran.net, lecture 210, voie d'al-Asbahani"),
    "voltaro-saltani-shuba": ("saltani-shuba", "Muftah As-Saltani", "shubah", "mp3quran.net, lecture 195"),
    "voltaro-souilass-warsh": ("souilass-warsh", "Younes Souilass", "warsh", "mp3quran.net, lecture 264"),
    "voltaro-ifrad-warsh": ("ifrad-warsh", "Rachid Ifrad", "warsh", "mp3quran.net, lecture 26"),
    "voltaro-sheim-warsh": ("sheim-warsh", "Abdelaziz Sheim", "warsh", "mp3quran.net, lecture 319"),
}
# Sourates dont le fichier de mp3quran est en défaut (relevé le 2026-12-22) : la
# voix n'y est pas proposée.
ECARTEES = {
    "maslati-qalun": {59},  # il manque une partie des versets 4 et 6
    "ifrad-warsh": {20, 23, 68},  # 20 s'arrête au verset 131, 23 au verset 72 ; 68:7-8 manquent
    "souilass-warsh": {86, 89, 93},  # versets redits par morceaux, bornes non sûres
}
AHZAB_AUDIO = "https://pub-15594b0a5f6a4446a1c137b4f0ecd982.r2.dev"
LECTURES = {rec: lecture for rec, _, lecture, _ in LOCALES.values()}
VOIX.update({table: (rec, nom) for table, (rec, nom, _, _) in LOCALES.items()})


# mp3quran a republié ces voix le 2026-12-13 : même son, même durée (relevé sur
# les 114 sourates), seule la taille du fichier a changé.
REEMBALLES = {"abdulmohsen-qasim", "marwan-akri-qalun", "muhammad-qeniwa-qalun", ("ajmi", 24)}

# Versets que Voltaro n'a pas placés, sur des voix sans fichier au verset : le
# son entre leurs deux voisins, écouté seul par le même aligneur (2026-12-22).
REPARES = {
    # Al-Budair redit deux ou trois versets d'affilée, et Voltaro mêlait les prises : la
    # première prise entière de chacun, relue lettre à lettre (2027-01-01).
    ("salah-budair", 20): {
        "25": [[1, 171040, 171600, 0.667], [2, 171600, 172040, 0.667], [3, 172040, 172600, 0.667], [4, 172600, 172960, 0.666], [5, 172960, 174760, 0.701]],
        "26": [[1, 174800, 175640, 0.732], [2, 175640, 175960, 0.727], [3, 175960, 179400, 0.614]],
        "33": [[1, 233440, 233800, 0.673], [2, 233800, 234960, 0.86], [3, 234960, 241700, 0.788]],
    },
    ("salah-budair", 36): {
        "61": [[1, 573880, 574400, 0.652], [2, 574400, 578760, 0.47], [3, 578800, 579960, 0.893], [4, 579960, 581080, 0.999], [5, 581080, 583900, 0.732]],
    },
    ("salah-budair", 70): {
        "22": [[1, 95200, 95600, 0.584], [2, 95600, 97500, 0.829]],
        "23": [[1, 97560, 98640, 0.779], [2, 98640, 99040, 0.932], [3, 99040, 99600, 0.774], [4, 99600, 100880, 0.755], [5, 100880, 104400, 0.707]],
    },
    # « والطور » s'arrêtait avant sa dernière lettre (ر à 5,4 s, و du suivant à 5,6 s)
    ("salah-budair", 52): {"1": [[1, 4640, 5560, 0.432]], "2": [[1, 5580, 6880, 0.744], [2, 6880, 8160, 0.943]]},
    # le dernier mot de 109:5 couvrait tout 109:6 ; le souffle est à 34,0 s
    ("marwan-akri-qalun", 109): {
        "5": [[1, 29480, 30120, 0.642], [2, 30120, 31520, 0.909], [3, 31520, 32880, 0.656], [4, 32880, 33080, 0.582], [5, 33080, 33950, 0.394]],
        "6": [[1, 34100, 34520, 0.095], [2, 34520, 37280, 0.447], [3, 37280, 37960, 0.516], [4, 37960, 40280, 0.502]],
    },
    ("muhammad-abusnaina-qalun", 7): {"121": [[1, 2446400, 2446980, 1.0], [2, 2446980, 2447900, 1.0], [3, 2447900, 2449540, 1.0]]},
    ("muhammad-qeniwa-qalun", 75): {"11": [[1, 56740, 57580, 1.0], [2, 57580, 57980, 0.999], [3, 57980, 59300, 1.0]]},
    ("muhammad-qeniwa-qalun", 80): {
        "27": [[1, 122200, 124360, 0.899], [2, 124360, 125200, 1.0], [3, 125200, 127320, 0.667]],
        "28": [[1, 127320, 128360, 0.111], [2, 128360, 130040, 0.811]],
    },
    # الم pris pour la fin de la basmala : lu entre ses deux silences (14,50 et 21,44 s), 3:2 part à 21,83 s
    ("basfar", 3): {
        "1": [[1, 14500, 21440, 1.0]],
        "2": [[1, 21830, 22840, 0.95], [2, 22840, 23520, 0.796], [3, 23520, 24320, 0.781], [4, 24320, 25080, 0.849],
              [5, 25080, 25440, 0.945], [6, 25440, 26280, 0.887], [7, 26280, 28360, 0.792]],
    },
    # la basmala de ses fichiers est dite par une autre voix que la sienne
    ("ahmad-deeban-shubah", 1): {"1": [[1, 800, 1280, 0.914], [2, 1280, 1920, 0.978], [3, 1920, 2840, 0.99], [4, 2840, 5200, 0.916]]},
}


@lru_cache(maxsize=None)
def _taille(url: str) -> int:
    taille = taille_distante(url)
    if not taille:
        raise SystemExit(f"{url} : taille illisible")
    return taille


@lru_cache(maxsize=None)
def _alignes(rec: str) -> dict[str, list]:
    if not rec.startswith("bentahar"):
        return lire_json(CACHE / "aligne" / rec / "fichiers.json")
    # Ses sons viennent de sa chaîne, servis par l'espace Cloudflare R2 `ahzab-audio`.
    lecture = LECTURES[rec]
    res = {}
    for f in sorted((CACHE / "bentahar" / "mp3" / lecture).glob("[0-9][0-9][0-9].mp3")):
        if (CACHE / "aligne" / rec / f"{f.stem}.json").exists():
            res[f.stem] = [f"{AHZAB_AUDIO}/{rec}/{f.name}", f.stat().st_size]
    return res


@lru_cache(maxsize=None)
def _recitateurs() -> dict[str, dict]:
    with open(JEU / "reciters.csv", encoding="utf-8") as f:
        return {r["reciter"]: r for r in csv.DictReader(f)}


@lru_cache(maxsize=None)
def _fichiers() -> dict[tuple[str, int], tuple[str, int]]:
    with open(JEU / "audio-sha256.csv", encoding="utf-8") as f:
        return {(r["reciter"], int(r["surah"])): (r["url"], int(r["bytes"])) for r in csv.DictReader(f)}


@lru_cache(maxsize=None)
def _nb_mots(riwaya: str) -> dict[int, dict[int, int]]:
    """Mots de chaque verset, dans la numérotation de Voltaro."""
    res: dict[int, dict[int, int]] = {}
    for cle, mots in lire_json(JEU / f"{riwaya}-words.json").items():
        s, a = (int(x) for x in cle.split(":"))
        res.setdefault(s, {})[a] = len(mots)
    return res


def sans_fantomes(donnees: dict[str, list]) -> dict[str, list]:
    """Retire les reprises imaginaires : un verset redit pendant qu'un autre se dit pour la première fois.

    Là où un verset ressemble à un autre, l'outil de Voltaro pose parfois une
    seconde prise du premier par-dessus le second. L'imam ne dit qu'une chose à
    la fois : la première prise l'emporte. Le premier mot du verset suivant fait
    exception, il part souvent trop tôt (voir `attaques`).
    """
    suite = sorted((d, f, int(a), m) for a, l in donnees.items() for m, d, f, _ in l)
    premiere: dict[tuple[int, int], int] = {}
    for d, _, a, m in suite:
        premiere.setdefault((a, m), d)
    faux: set[tuple[int, int, int]] = set()
    for i, (d, f, a, m) in enumerate(suite):
        for d2, f2, a2, m2 in suite[i + 1 : i + 60]:
            if d2 >= f:
                break
            if a2 == a or min(f, f2) - d2 <= 60:
                continue
            for x, y in (((a, m, d), (a2, m2, d2)), ((a2, m2, d2), (a, m, d))):
                if premiere[x[:2]] != x[2] and premiere[y[:2]] == y[2] and not (y[0] == x[0] + 1 and y[1] == 1):
                    faux.add(x)
    if not faux:
        return donnees
    res = {}
    for cle, l in donnees.items():
        a, garde, serie = int(cle), [], []

        def solder() -> None:
            if not any((a, w[0], w[1]) in faux for w in serie):
                garde.extend(serie)

        for w in sorted(l, key=lambda w: w[1]):
            if premiere[a, w[0]] == w[1]:
                garde.append(w)
                continue
            if serie and w[1] - serie[-1][2] > 1500:
                solder()
                serie = []
            serie.append(w)
        solder()
        res[cle] = garde
    return res


def lecture(donnees: dict[str, list]) -> tuple[dict[int, dict], list[int]]:
    """La sourate dans l'ordre où l'imam la dit → la première prise de chaque verset.

    Rend `{verset: {"debut", "fin", "prises", "reprises"}}` et les `sauts` : les
    versets après lesquels l'imam est revenu en arrière avant d'aller plus loin.
    Ce qu'il redit **dans** un verset reste dans ce verset (`reprises`) ; un
    verset entier redit après un autre n'appartient à personne, et la lecture
    d'un trait le saute.
    """
    suite = sorted((d, int(a), m, f, c) for a, l in donnees.items() for m, d, f, c in l)
    versets: dict[int, dict] = {}
    sauts: list[int] = []
    front = (0, 0)
    attente: list[tuple[int, int, int]] = []  # (verset, début, fin) redits, sort inconnu

    def noter(v: dict, d: int, f: int) -> None:
        r = v["reprises"]
        if r and d - r[-1][1] <= JOINTURE:
            r[-1][1] = max(r[-1][1], f)
        else:
            r.append([d, f])

    def solder(suivant: int | None) -> None:
        """Les redits en attente : dans le verset s'il continue, sinon seulement ce qu'il redit de lui-même."""
        a = front[0]
        if not attente:
            return
        if suivant == a:
            noter(versets[a], attente[0][1], attente[0][2])
            for _, d, f in attente:
                noter(versets[a], d, f)
        else:
            propres = 0
            for v, d, f in attente:
                if v != a:
                    break
                noter(versets[a], d, f)
                versets[a]["fin"] = max(versets[a]["fin"], f)
                propres += 1
            if propres < len(attente):
                sauts.append(a)
        attente.clear()

    for d, a, m, f, c in suite:
        if (a, m) <= front:
            attente.append((a, d, f))
            continue
        solder(a)
        if a not in versets:
            versets[a] = {"debut": d, "fin": f, "prises": {}, "reprises": []}
        versets[a]["prises"][m] = [d, f, c]
        versets[a]["fin"] = max(versets[a]["fin"], f)
        front = (a, m)
    solder(None)
    return versets, sauts


def _montees(e: np.ndarray) -> np.ndarray:
    """À chaque pas de 10 ms, de combien de dB la voix monte (120 ms après contre 150 ms avant)."""
    c = np.concatenate([[0.0], np.cumsum(e, dtype=np.float64)])
    g = np.zeros(len(e))
    j = np.arange(15, len(e) - 12)
    g[j] = (c[j + 12] - c[j]) / 12 - (c[j] - c[j - 15]) / 15
    return g


def _contraste(g: np.ndarray, ms: int) -> float:
    """La montée autour de cet instant."""
    i = ms // 10
    return float(g[i - 6 : i + 7].max()) if 20 < i < len(g) - 30 else 0.0


def _montee(g: np.ndarray, debut: int, fin: int) -> tuple[float, int]:
    """La plus forte attaque entre le début et la fin d'un mot, et où.

    Seulement au début (1,2 s au plus) et en laissant au mot de quoi être dit :
    plus loin, l'attaque est celle du mot suivant, après la pause qui les sépare.
    """
    a = debut // 10 + 15
    fin = min(fin - 300, debut + 1200)
    zone = g[a : min(fin // 10, len(g) - 12)]
    if not len(zone):
        return 0.0, debut
    k = int(zone.argmax())
    return float(zone[k]), (a + k) * 10


# Versets dont la durée, reprises ôtées, n'a rien à voir avec celle des seize
# autres voix (plus de 2,5 fois, ou moins de la moitié) : bornes non sûres,
# l'application y lit le fichier au verset.
DOUTEUX = {
    ("bukhatir", 53): (59,),
    ("qatami", 26): (119, 120),
    ("qatami", 44): (46,),
    ("qatami", 46): (1,),
    ("qatami", 79): (38,),
    ("qatami", 82): (7, 11),
    ("qatami", 83): (34,),
    # Passages que l'imam ne récite pas dans cet enregistrement (texte entendu sur les
    # 23 sourates contre le mushaf, 2027-01-01) : d'une moitié de 2:148 à une moitié de
    # 2:149, la fin de 3:178, et 9:43 en entier.
    ("saadi-warsh", 2): (148, 149),
    ("saadi-warsh", 3): (178,),
    ("saadi-warsh", 9): (43,),
}


def _silences(e: np.ndarray, debut: int, fin: int, duree: int = 250) -> list[tuple[int, int]]:
    """Les souffles entre deux instants : 14 dB sous la voix, pendant `duree` ms au moins."""
    seuil = float(np.median(e[debut // 10 : fin // 10])) - 14 if fin - debut > 500 else -99.0
    trous, i, n = [], debut // 10, min(fin // 10, len(e))
    while i < n:
        j = i
        while j < n and e[j] < seuil:
            j += 1
        if (j - i) * 10 >= duree:
            trous.append((i * 10, j * 10))
        i = max(j, i + 1)
    return trous


def ouverture(rec: str, s: int, lus: dict[int, dict], e: np.ndarray, riwaya: str) -> str | None:
    """La basmala collée au premier mot : le verset 1 part après le souffle qui la suit.

    Là où Voltaro dit ne pas avoir reconnu la basmala, il arrive que son premier
    mot commence avec le fichier et la couvre tout entière. On le voit à sa durée,
    comparée à celle du même mot chez les autres voix ; le départ est alors le
    souffle qui laisse au mot une durée normale. Sans souffle, le mot n'est pas
    minuté, et le verset garde la basmala devant lui.
    """
    v = lus.get(1)
    if s in (1, 9) or not v or _basmala(rec, s) or 1 not in v["prises"]:
        return None
    prise, normal = v["prises"][1], _premier_mot(riwaya)[s]
    duree, avant = prise[1] - prise[0], v["debut"]
    trous = [
        x for x in _silences(e, avant, prise[1], 100) if x[1] >= 2500 and 0.4 * normal <= prise[1] - x[1] <= 1.6 * normal + 800
    ]
    souffles = [x for x in trous if x[1] - x[0] >= 250 and x[0] > avant + 1000]
    longue = duree > 1.6 * normal + 800
    if souffles or longue and trous:
        v["debut"] = prise[0] = (souffles or trous)[-1][1]
    elif longue:
        prise[2] = 0.0
        return f"{s}:1 {avant} garde la basmala"
    elif normal > 4000 and avant < 2500 and duree < 0.4 * normal and len(v["prises"]) == 1 and 2 in lus:
        # Lettres isolées (3:1) prises pour le début de la basmala : le verset est entre deux souffles.
        w = lus[2]["prises"].get(1)
        trous = _silences(e, avant, w[1] if w else lus[2]["debut"], 100)
        paires = [(p, q) for p, q in zip(trous, trous[1:]) if p[1] >= 2500 and 0.6 * normal <= q[0] - p[1] <= 1.6 * normal]
        if not paires:
            del lus[1], lus[2]  # le deuxième a pris les lettres du premier
            return f"{s}:1 {avant} introuvable"
        p, q = paires[-1]
        v.update(debut=p[1], fin=q[0])
        prise[0], prise[1] = p[1], q[0]
        if w and lus[2]["debut"] < q[1] < w[1]:
            lus[2]["debut"] = w[0] = q[1]
    else:
        return None
    return f"{s}:1 {avant} -> {v['debut']} a {prise[1]} (normal {normal})"


@lru_cache(maxsize=None)
def _premier_mot(riwaya: str) -> dict[int, float]:
    """Ce que dure le premier mot de chaque sourate, là où la basmala est reconnue."""
    voix = [r for r, x in _recitateurs().items() if x["riwayah"] == riwaya][:40]
    res = {}
    for s in range(2, 115):
        durees = []
        for r in voix:
            f = JEU / "timings" / r / f"{s:03d}.json"
            if len(durees) < 12 and _basmala(r, s) and f.exists():
                w = lire_json(f).get("1") or [[0, 0, 0]]
                if w[0][0] == 1:
                    durees.append(w[0][2] - w[0][1])
        res[s] = float(np.median(durees)) if durees else 4000.0
    return res


@lru_cache(maxsize=None)
def _ouvertures() -> dict[tuple[str, int], bool]:
    with open(JEU / "openings.csv", encoding="utf-8") as f:
        return {(r["reciter"], int(r["surah"])): r["has_basmala"] == "1" for r in csv.DictReader(f)}


def _basmala(rec: str, s: int) -> bool:
    """Voltaro a-t-il reconnu la basmala d'ouverture ?"""
    return _ouvertures().get((rec, s), False)


def attaques(lus: dict[int, dict], g: np.ndarray, lettres: dict[int, list[str]]) -> int:
    """Remet le départ des versets hors de la fin du précédent. Rend le nombre de départs déplacés."""
    n = 0
    for a, v in sorted(lus.items()):
        p = lus.get(a - 1)
        if not p or v["debut"] < p["debut"]:
            continue
        premier = min(v["prises"])
        prise = v["prises"][premier]
        trop = p["fin"] - v["debut"]
        depart = v["debut"]
        if 60 < trop < 1500 and _contraste(g, p["fin"]) > _contraste(g, v["debut"]) + 4:
            depart = p["fin"]
        elif premier == 1 and lettres.get(a, [""])[0] == "و" and _contraste(g, v["debut"]) < 4:
            force, ou = _montee(g, v["debut"], prise[1])
            if force >= 14:
                depart = ou
        if depart != v["debut"]:
            n += 1
            v["debut"] = depart
            if prise[1] - depart >= 80:
                prise[0] = depart
            else:  # le mot n'a plus de place : on ne sait pas où il est
                prise[2] = 0.0
            # la voix du précédent dure jusqu'au silence d'avant l'attaque
            if p["fin"] < depart - 250 and not p["reprises"]:
                p["fin"] = depart - 250
                p["prises"][max(p["prises"])][1] = p["fin"]
        if p["fin"] > v["debut"]:
            p["fin"] = v["debut"]
            dernier = p["prises"][max(p["prises"])]
            dernier[1] = min(dernier[1], p["fin"])
            p["reprises"] = [[d, min(f, p["fin"])] for d, f in p["reprises"] if d < p["fin"]]
    return n


def attaques_internes(lus: dict[int, dict], g: np.ndarray, lettres: dict[int, list[str]]) -> int:
    """Écarte les « wa » au milieu d'un verset dont on ne sait pas s'ils partent avant ou après une pause.

    La même erreur qu'entre deux versets y existe, mais une consonne fermée
    (« wattaqū », « waqaffaynā ») y fait le même creux qu'un souffle. Le mot est
    donc laissé sans minutage : une portion qui commencerait là se lit avec le
    verset entier, plutôt que coupée au mauvais endroit.
    """
    n = 0
    for a, v in lus.items():
        for m, prise in v["prises"].items():
            if m == 1 or m > len(lettres.get(a, [])) or lettres[a][m - 1] != "و":
                continue
            if _contraste(g, prise[0]) < 4 and _montee(g, prise[0], prise[1])[0] >= 14:
                n += 1
                prise[2] = 0.0
    return n


def bornes_posees(nom: str, s: int, quoi: str) -> dict[int, int]:
    """Les bornes relevées une à une (`outil/bornes/<table>.json`, « s:a » → ms).

    `departs` : là où la table de Voltaro coupait la première lettre d'un verset, ou
    gardait la fin du précédent (lettres entendues par le modèle, silence entre elles).
    `fins` : là où l'imam entame le verset suivant, s'arrête, et le reprend de zéro."""
    f = Path(__file__).parent / "bornes" / f"{nom}.json"
    poses = lire_json(f)[quoi] if f.exists() else {}
    return {int(c.split(":")[1]): ms for c, ms in poses.items() if int(c.split(":")[0]) == s}


def poser_departs(lus: dict[int, dict], poses: dict[int, int]) -> None:
    for a, ms in poses.items():
        v, p = lus[a], lus.get(a - 1)
        avant = v["debut"]
        v["debut"] = ms
        for prise in v["prises"].values():  # le premier mot suit son verset, dans les deux sens
            if prise[0] == avant or prise[0] < ms:
                prise[0] = ms
            if prise[1] - prise[0] < 80:
                prise[1], prise[2] = max(prise[1], ms), 0.0
        v["reprises"] = [[max(d, ms), f] for d, f in v["reprises"] if f > ms + 80]
        if p and (p["fin"] > ms or p["fin"] == avant):
            _finir(p, ms, avant)


def _finir(v: dict, ms: int, avant: int | None = None) -> None:
    v["fin"] = ms
    dernier = v["prises"][max(v["prises"])]
    if dernier[1] > ms or dernier[1] == avant:
        dernier[1] = ms
    v["reprises"] = [[d, min(f, ms)] for d, f in v["reprises"] if d < ms]


@lru_cache(maxsize=None)
def _lettres(riwaya: str) -> dict[int, dict[int, list[str]]]:
    """La première lettre de chaque mot (sans le signe de quart de ḥizb)."""
    res: dict[int, dict[int, list[str]]] = {}
    for cle, mots in lire_json(JEU / f"{riwaya}-words.json").items():
        s, a = (int(x) for x in cle.split(":"))
        res.setdefault(s, {})[a] = [next((x for x in m[1] if "ء" <= x <= "ي" or x == "ٱ"), "") for m in mots]
    return res


def _a_plat(prises: dict[int, list], n: int, joint: bool) -> list[int]:
    plat: list[int] = []
    for m in range(1, n + 1):
        p = prises.get(m)
        plat += [p[0], p[1]] if p and p[2] >= CONFIANCE and p[1] > p[0] else [-1, -1]
        if joint and m == 1:  # 15:7
            plat += [-1, -1]
    return plat


def table(rec: str, s: int, coupes: dict | None = None, nom: str = "") -> dict:
    local = rec in LECTURES
    riwayah = LECTURES[rec] if local else _recitateurs()[rec]["riwayah"]
    nb = _nb_mots(riwayah)[s]
    ici = CACHE / "aligne" / rec / f"{s:03d}.json"  # voix alignée ici, ou sourate remplacée par mp3quran
    refait = ici.exists()
    url, octets = _alignes(rec)[f"{s:03d}"] if refait else _fichiers()[(rec, s)]
    if rec in REEMBALLES or (rec, s) in REEMBALLES:
        octets = _taille(url)
    donnees = lire_json(ici if refait else JEU / "timings" / rec / f"{s:03d}.json")
    donnees.update(REPARES.get((rec, s), {}))
    if coupes:  # ce que l'éditeur a retiré d'un verset n'en fait pas partie
        garde: dict[str, list] = {}
        for a, coupe in enumerate(coupes["versets"], 1):
            if coupe:
                garde[str(a)] = [
                    [m, max(d, coupe[0]), min(f, coupe[1]), c]
                    for m, d, f, c in donnees.get(str(a), [])
                    if coupe[0] <= (d + f) / 2 <= coupe[1]
                ]
        donnees = garde
    lus, sauts = lecture(sans_fantomes(donnees))
    niveau = np.load(CACHE / "enveloppe" / rec / f"{s:03d}.npy")
    volume = _montees(niveau)
    if not coupes:
        ouverture(rec, s, lus, niveau, riwayah)
        attaques(lus, volume, _lettres(riwayah)[s])
        # Deux versets qui se chevauchent encore : l'un des deux est mal placé, on ne sait pas lequel.
        for a in [a for a, v in lus.items() if v["fin"] - v["debut"] < 200]:
            del lus[a]
        ordre = sorted(lus)
        for a, b in [(a, b) for a, b in zip(ordre, ordre[1:]) if lus[b]["debut"] < lus[a]["fin"]]:
            lus.pop(a, None)
            lus.pop(b, None)
        poser_departs(lus, bornes_posees(nom, s, "departs"))
        for a, ms in bornes_posees(nom, s, "fins").items():
            _finir(lus[a], ms)
    for a in DOUTEUX.get((rec, s), ()):
        lus.pop(a, None)
    attaques_internes(lus, volume, _lettres(riwayah)[s])
    versets, mots, reprises = [], [], {}
    for a in range(1, max(nb) + 1):
        v = lus.get(a)
        coupe = coupes["versets"][a - 1] if coupes else None
        versets.append(coupe if coupes else [v["debut"], v["fin"]] if v else None)
        if not v:
            mots.append(None)
            continue
        prises, redits = v["prises"], v["reprises"]
        # La fin du dernier mot reste celle de l'éditeur, sauf s'il est redit ensuite.
        if coupe and nb[a] in prises and not (redits and redits[-1][0] >= prises[nb[a]][1]):
            prises[nb[a]][1] = coupe[1]
        mots.append(_a_plat(prises, nb[a], (s, a) == (15, 7)))
        if redits:
            reprises[str(a)] = redits
    base = dict(coupes) if coupes else {}
    premier = versets[0]
    base.update(audio=url, octets=octets, versets=versets, mots=mots)
    if not coupes:
        base["ouverture"] = [0, premier[0]] if premier and premier[0] > 0 else None
        if sauts:
            base["sauts"] = sauts
    base["reprises"] = reprises
    ordre = ["audio", "octets", "ouverture", "versets", "mots"]
    return {**{k: base[k] for k in ordre}, **{k: v for k, v in base.items() if k not in ordre}}


CREDIT = "Word timings: quran-word-align by Voltaro Studio (CC-BY 4.0), on recordings from mp3quran.net."


def convertir(nom: str) -> None:
    rec, affiche = VOIX[nom]
    local = rec in LECTURES
    riwayah = LECTURES[rec] if local else _recitateurs()[rec]["riwayah"]
    dossier = DONNEES / nom
    reporte = nom.startswith("reporte-")
    source = {
        "nom": "quran-word-align, Voltaro Studio",
        "jeu": f"quran-word-timings-mp3quran {VERSIONS.get(rec, VERSION)}, récitateur « {rec} »",
        "adresse": "https://github.com/voltarostudio/quran-word-align",
        "licence": "CC BY 4.0",
        "credit": CREDIT,
        "modifications": "première prise de chaque mot, reprises à part, mots de confiance inférieure à "
        f"{CONFIANCE} laissés de côté, numérotation de Quran.com en 15:7",
    }
    if local:
        source["jeu"] = "aligné ici par `outil/aligner_mots.py` (quran-word-align 0.4.0, licence MIT)"
        source["licence"] = "MIT pour l'outil"
        origine = LOCALES[nom][3]
        sourates = sorted(int(x) for x in _alignes(rec) if len(x) == 3 and int(x) not in ECARTEES.get(rec, ()) and (CACHE / "aligne" / rec / f"{x}.json").exists())
    else:
        r = _recitateurs()[rec]
        origine = f"mp3quran.net, {r['audio_folder']} (lecture {r['read_id']})"
        sourates = range(1, 115)
    vus = avec = 0
    for s in sourates:
        f = dossier / f"{s:03d}.json"
        coupes = lire_json(f) if reporte else None
        t = table(rec, s, coupes, nom)
        if coupes and (coupes["audio"], coupes["octets"]) != (t["audio"], t["octets"]) and (rec, s) not in REEMBALLES:
            raise SystemExit(f"{nom} {s:03d} : pas le même fichier ({coupes['audio']}, {coupes['octets']} / {t['octets']})")
        ecrire_sourate(nom, s, t)
        vus += sum(1 for v in t["versets"] if v)
        avec += sum(1 for m in t["mots"] if m)
    if reporte:
        fiche = lire_json(dossier / "recitation.json")
        fiche["mots"] = source
        fiche["couverture"]["versets_avec_mots"] = avec
    else:
        fiche = {
            "recitation": nom,
            "nom": affiche,
            "riwaya": RIWAYA[riwayah],
            "comptage": "kufi" if riwayah in ("hafs", "shubah") else "madani",
            "source": {"audio": origine, **source},
            "niveau": "publie",
            "couverture": {"versets": vus, "versets_avec_mots": avec},
        }
    ecrire_fiche(nom, fiche)
    print(f"{nom} : {vus} versets, {avec} avec mots", flush=True)


def bilan(nom: str) -> None:
    mots = vides = redits = 0
    desordre = []
    for f in sorted((DONNEES / nom).glob("[0-9]*.json")):
        s, t = int(f.stem), lire_json(f)
        fin = 0
        for a, (v, m) in enumerate(zip(t["versets"], t["mots"]), 1):
            if v:
                if v[0] < fin or v[1] <= v[0]:
                    desordre.append(f"{s}:{a} ({v[0] - fin} ms)")
                fin = v[1]
            debuts = [x for x in (m or [])[::2] if x >= 0]
            if debuts != sorted(debuts):
                desordre.append(f"{s}:{a} mots")
            mots += len(m or []) // 2
            vides += (m or [])[::2].count(-1)
        redits += len(t.get("reprises") or {})
    print(f"{nom:26} mots {mots}, non minutés {vides}, versets à reprises {redits}, désordre {len(desordre)} {desordre[:6]}", flush=True)


if __name__ == "__main__":
    quoi, *noms = sys.argv[1:] or ["bilan"]
    for n in noms or [v for v in VOIX if v not in LOCALES]:
        {"convertir": convertir, "bilan": bilan}[quoi](n)
