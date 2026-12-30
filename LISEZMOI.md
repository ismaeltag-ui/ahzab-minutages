# ahzab-minutages

Minutages au verset et au mot des récitations du Coran, pour l'application
**Ahzab** : savoir, dans le fichier audio d'une sourate, où commence et où finit
chaque verset et chaque mot. C'est ce qui permet de lire une sourate d'un trait
sans blanc entre les versets, de faire entendre un mot seul sans le mot voisin,
et de suivre le mot que dit l'imam.

Le dépôt ne contient que du code et des chiffres, jamais d'audio.

## Trois niveaux de confiance

Chaque table dit d'où elle vient (`donnees/<récitation>/recitation.json`, champ
`niveau`) :

1. **publié** — un tiers a minuté ce fichier et le publie : Quranic Universal
   Audio, QUL (Tarteel), mp3quran. On le récolte tel quel.
2. **reporté** — les fichiers au verset d'une prise (everyayah), retrouvés un
   à un dans le fichier de sourate de la même prise (mp3quran) par corrélation
   de la forme d'onde (`outil.reporter`). Les bornes sont **les coupes de
   l'éditeur** des fichiers au verset : ce qu'il avait retiré (une reprise de
   l'imam, un passage copié deux fois dans le fichier de sourate) reste hors
   des versets, et la table le signale (`sauts`) pour que la lecture d'un
   trait le saute. Un verset qu'on ne retrouve pas n'est admis que si sa prise
   se reconnaît encore à l'enveloppe d'énergie au même endroit, ou si le
   fichier au verset est faux (en double, autre verset, vide) et que la place
   entre ses voisins a été vérifiée en lisant ses phonèmes (`VOISINS`) ; quand
   aucun fichier ne donne la coupe (un fichier qui dit deux versets), ses bornes
   sont posées au creux d'un silence et vérifiées de même (`COUPES`). Sinon la
   table n'est pas écrite. Les fichiers de sourate se décodent par ffmpeg :
   libsndfile (mpg123) jette les trames abîmées, et tout ce qui suit glisse —
   de même les fichiers au verset d'un dossier abîmé (`EA_FFMPEG` : Al-Ghamadi,
   à 40 kbit/s). Deux fichiers au verset qui se recouvrent de plus d'un tiers de
   seconde sont coupés au milieu du silence qui sépare leurs voix, chaque
   morceau lu aux phonèmes (`JONCTIONS`) ; un verset que l'éditeur a pris dans
   une autre sourate reste hors de la table, et l'application le lit là où on
   l'a retrouvé (`AILLEURS` : la basmala d'Al-Ghamadi, tirée d'an-Nisâ'). Celle
   d'Al-Qahtani n'est nulle part chez mp3quran : il lit sa basmala d'al-Anfâl,
   un autre enregistrement, au choix de l'utilisateur. Quand mp3quran a, pour un
   passage ou une sourate, **une autre séance** que les fichiers au verset, il n'y a
   pas de coupe à y reprendre : le verset prend celle de ses voisins s'ils sont de la
   même prise, sinon une table au mot du même fichier, dont un départ tombé hors du
   silence est ramené à la fin de ce silence (`outil/bornes/<voix>.json`) ; le champ
   `examen` de la fiche nomme ces versets.
3. **aligné** — ce que personne ne publie, produit ici par alignement forcé :
   le modèle `obadx/muaalem-model-v3_2` reconnaît les phonèmes, et l'on cherche
   le chemin qui dit tout le texte, dans l'ordre. Aucune borne n'est tirée d'un
   silence ; les silences servent seulement à placer la frontière à l'intérieur
   de l'écart que l'alignement laisse entre deux mots. Les reprises du récitant
   (un passage redit avant de poursuivre) sont suivies : chaque mot garde sa
   dernière occurrence.

## Le format

Un fichier par sourate, `donnees/<récitation>/<sss>.json` :

```json
{
  "audio": "https://…/018.mp3",
  "octets": null,
  "ouverture": [0, 5160],
  "versets": [[5660, 15540], …],
  "mots": [[5660, 6440, 6440, 7370, …], …]
}
```

Temps en millisecondes. `versets[a-1]` = [début, fin] du verset `a` ; `mots[a-1]`
= les [début, fin] de ses mots, à plat, `-1, -1` pour un mot absent. Les tables
alignées ajoutent `lies` (mots qui se prononcent d'un bloc : idghām, iqlāb),
`reprises` et `confiance` (log-probabilité moyenne par verset). Les tables
reportées peuvent porter `sauts` : les versets après lesquels le fichier
contient autre chose que le verset suivant (voir le niveau « reporté »).

## Les commandes

Python 3.13, dans un environnement virtuel :

```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install quran-muaalem "transformers>=4.55,<5" librosa edge-tts
```

(`transformers` 5 a retiré une constante qu'importe `quran-muaalem`.)

Récolter et normaliser ce qui est publié :

```
py -m outil.qua recolter tout && py -m outil.qua normaliser tout
py -m outil.qul lister && py -m outil.qul recolter 159 && py -m outil.qul normaliser 159
py -m outil.mp3quran recolter 137 && py -m outil.mp3quran normaliser 137
```

Contrôler :

```
py -m outil.verifier tout      # bornes croissantes, mots manquants, chevauchements
py -m outil.duree auditer      # la table décrit-elle le fichier servi aujourd'hui ?
py -m outil.comparer           # deux sources sur le même fichier : leur écart
py -m outil.mesurer aligne-humaid qua-ahmed_talib_bin_humaid_mp3quran 1 18 --detail
```

Reporter les fichiers au verset d'une prise dans ses fichiers de sourate
(voix inscrites dans `VOIX`, `outil/reporter.py`) :

```
.venv\Scripts\python -m outil.reporter relever fares-abbad     # coupes brutes (cache)
.venv\Scripts\python -m outil.reporter bilan fares-abbad       # scores, désordre, reprises, examen
.venv\Scripts\python -m outil.reporter ecrire fares-abbad      # donnees/reporte-fares-abbad/
.venv\Scripts\python -m outil.reporter controler fares-abbad   # chaque verset comme l'application le jouera
```

Ajouter une voix que personne ne minute (alignement ; environ 1,7 fois la durée
de l'audio sur un processeur portable, bien moins sur un GPU) :

```
.venv\Scripts\python -m outil.aligner sourate aligne-badr 018.mp3 18 --url https://server10.mp3quran.net/bader/Rewayat-Hafs-A-n-Assem/018.mp3
```

`--jusqua 150 --versets 1-10` aligne seulement le début d'un fichier.

Toute une récitation (téléchargement, alignement, reprise là où l'on s'était
arrêté ; une sourate déjà alignée en entier est sautée) :

```
.venv\Scripts\python -m outil.passe aligne-badr https://server10.mp3quran.net/bader/Rewayat-Hafs-A-n-Assem/ --sourates 1-114 --nom "Badr at-Turki"
```

## Sur un GPU gratuit (Kaggle)

Un Coran entier demande 25 à 45 heures sur un portable, une à deux sur un GPU.
Kaggle en prête un gratuitement (environ 30 h par semaine, douze heures par
calcul, qui tourne sans navigateur ouvert). Une fois pour toutes, le titulaire
du compte vérifie son téléphone dans les réglages de Kaggle (sans quoi ni GPU ni
Internet) et connecte l'outil : `.venv\Scripts\kaggle auth login`. Ensuite :

```
.venv\Scripts\python -m outil.kaggle preparer aligne-badr https://server10.mp3quran.net/bader/Rewayat-Hafs-A-n-Assem/ --nom "Badr at-Turki"
.venv\Scripts\python -m outil.kaggle lancer aligne-badr
.venv\Scripts\python -m outil.kaggle etat aligne-badr
.venv\Scripts\python -m outil.kaggle recuperer aligne-badr
```

Le serveur clone ce dépôt **au commit courant** : `preparer` refuse de
continuer si `outil/` a des modifications non poussées. La passe s'arrête
d'elle-même après `--budget-h` heures (10,5 par défaut) pour que Kaggle ait le
temps de sauver ce qui est fait ; relancer reprend à la sourate suivante.

## Ce qui est versionné

Le code, les tables **alignées** ici (`donnees/aligne-*`), les fiches de toutes
les récitations et les bilans (`audit-durees.json`, `comparaisons.json`). Les
tables publiées par des tiers se régénèrent avec les commandes ci-dessus et ne
sont pas recopiées ici — **sauf celles que l'application lit**.

## Les tables que lit l'application

L'application Ahzab (dépôt CoranRevise, `lib/verseTiming.ts`) télécharge une
sourate à la fois depuis jsDelivr, épinglé sur un commit de ce dépôt :

```
https://cdn.jsdelivr.net/gh/ismaeltag-ui/ahzab-minutages@<commit>/donnees/<table>/<sss>.json
```

Elle ne s'en sert que si la taille du MP3 (`octets`) est toujours celle du
fichier servi. La liste de ces tables est dans `outil/publier.py`, qui relève
les tailles manquantes (les tables de Quranic Universal Audio n'en ont pas) ;
`.gitignore` les réintègre une à une.

```
.venv\Scripts\python -m outil.publier             # tailles manquantes
.venv\Scripts\python -m outil.publier --verifier  # un fichier a-t-il changé ?
```

Ajouter une table pour l'application : l'inscrire dans `APPLICATION`, la
réintégrer dans `.gitignore`, lancer `outil.publier`, pousser, puis épingler le
nouveau commit dans `lib/verseTiming.ts` (`TABLES_COMMIT`).

## Sources et attributions

- **Quranic Universal Audio**, Wider Community — minutages au verset et au mot,
  licence CC BY 4.0. <https://github.com/Wider-Community/quranic-universal-audio>
- **quran-word-align**, Voltaro Studio — minutages au mot de 35 récitations de
  mp3quran (jeu v3.8), licence CC BY 4.0. « Word timings: quran-word-align by
  Voltaro Studio (CC-BY 4.0), on recordings from mp3quran.net. » Adaptés par
  `outil/voltaro.py`, qui dit ce qui a été changé.
  <https://github.com/voltarostudio/quran-word-align>
- **QUL — Quranic Universal Library**, Tarteel — segments au mot et au verset ;
  usage commercial permis selon sa FAQ, avec attribution. <https://qul.tarteel.ai>
- **mp3quran.net** — fichiers audio et bornes au verset (`ayat_timing`).
- **quran-muaalem** et **quran-transcript** (licence MIT), modèle
  `obadx/muaalem-model-v3_2` — reconnaissance des phonèmes et transcription
  phonétique de l'uthmani.
