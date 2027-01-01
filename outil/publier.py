"""Préparer les tables que l'application lit directement, par jsDelivr.

L'application (`lib/verseTiming.ts` de CoranRevise) télécharge une sourate à la
fois à l'adresse

    https://cdn.jsdelivr.net/gh/ismaeltag-ui/ahzab-minutages@<commit>/donnees/<table>/<sss>.json

et ne s'en sert que si la **taille du MP3** qu'elle mesure (requête HEAD) est
celle que la table a notée dans `octets` : un minutage ne veut rien dire hors du
fichier qui l'a produit. Les tables de Quranic Universal Audio arrivent sans
cette taille ; ce module la relève et l'écrit, pour chaque table listée dans
`APPLICATION`.

Les tables de tiers sont ignorées par git (voir `.gitignore`) : celles que
l'application lit y sont réintégrées une à une, avec leur licence dans
`recitation.json` (CC BY 4.0 pour QUA — attribution à Wider Community).

    py -m outil.publier            # relève les tailles manquantes
    py -m outil.publier --verifier # signale les tables dont une taille a changé
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor

from .commun import DONNEES, ecrire_json, lire_json, taille_distante

# Les tables que l'application lit, et pourquoi.
APPLICATION = {
    # Hafs : lecture continue de voix publiées au verset (même prise vérifiée par
    # empreinte, donnees/continuite.json).
    "qua-mahmoud_ali_al_banna_qdc": "Al-Banna, lecture continue",
    "qua-mohammed_siddiq_al_minshawi_mujawwad_mp3quran": "Al-Minshawi mujawwad, lecture continue",
    "aligne-jibreel": "Muhammad Jibreel, lecture continue",
    "aligne-alili": "Aziz Alili, lecture continue",
    "aligne-husary-muallim": "Al-Husary muʿallim, lecture continue",
    # Hafs : voix nouvelles.
    "aligne-badr": "Badr at-Turki",
    "qua-mustafa_ismail_mp3quran": "Mustafa Ismail, murattal",
    "aligne-kalbani": "Adel Al-Kalbani (mp3quran, que personne ne minute ; 2026-10-18)",
    "aligne-bentahar": "Ibrahim Bentahar, sourate 60 seulement (fichier de sa chaîne, servi depuis le dépôt ahzab-audio par jsDelivr ; 2026-12-10)",
    # Warsh.
    "qua-mohammed_saayed_warsh_mp3quran": "Mohammad Saayed (remplace la table mp3quran 134, d'un autre enregistrement)",
    "qua-abdulbasit_abdulsamad_warsh_qdc": "AbdelBasset en Warsh, lecture continue",
    "qua-saber_abdulhakam_warsh_way2quran": "Saber Abdulhakam en Warsh",
    # Qālūn.
    "qua-ahmed_deban_qalon_mp3quran": "Ahmed Deban",
    "qua-walid_al_naihi_qalon_mp3quran": "Walid an-Naihi",
    "qua-saber_abdulhakam_qalon_way2quran": "Saber Abdulhakam en Qālūn",
    # Shuʿba.
    "qua-abdur_rashid_sufi_shubah_qdc": "Abdur-Rashid Sufi",
    # Son serveur nomme 70 sourates « 97.mp3 » et les autres « 097.mp3 » :
    # l'application prend l'adresse dans la table (`audio`) depuis le 2026-09-25.
    "qua-saber_abdulhakam_shubah_way2quran": "Saber Abdulhakam en Shuʿba",
    # Qālūn, avec des sourates que la voix ne couvre pas (l'application ne la
    # propose pas sur celles-là) : 36 chez Rajab, 36 et 45 chez Moaz Hamed.
    "qua-ahmed_saleh_rajab_qalon_way2quran": "Ahmed Saleh Rajab",
    "qua-moaz_mahmoud_hamed_qalon_way2quran": "Moaz Hamed",
    # Hafs, voix nouvelles du 2026-09-25. Les sourates entre crochets manquent
    # (fichier absent ou verset non minuté) : la voix n'y est pas proposée.
    "qua-ahmed_talib_bin_humaid_mp3quran": "Ibn Humaid [9, 14, 16, 17, 23, 24, 33]",
    "qua-abdur_rashid_sufi_qdc": "Abdur-Rashid Sufi",
    "qua-ahmed_amer_tvquran": "Ahmed Amer",
    "qua-ahmed_shaheen_mp3quran": "Ahmed Shaheen",
    "qua-haitham_al_dukhain_mp3quran": "Haitham Al-Dukhain",
    "qua-mahmoud_abdul_hakam_mp3quran": "Mahmoud Abdul Hakam",
    "qua-mohammed_alghazali_archive": "Mohammed Al-Ghazali",
    "qua-imad_zuhair_hafez_mp3quran": "Imad Zuhair Hafez",
    "qua-abdullah_al_qarafi_mp3quran": "Abdullah Al-Qarafi [22]",
    "qua-abdulwadood_haneef_mp3quran": "Abdulwadood Haneef [1]",
    "qua-ahmed_issa_al_maasaraawi_mp3quran": "Ahmed Al-Maasaraawi [7, 41]",
    "qua-ahmed_kaseb_way2quran": "Ahmed Kaseb [37]",
    "qua-mohammed_al_luhaidan_mp3quran": "Mohammed Al-Luhaidan [1, 3]",
    "qua-muammar_zainal_al_sukaini_way2quran": "Muammar Al-Sukaini [7, 43, 48, 76, 77]",
    "qua-walid_atef_way2quran": "Walid Atef [2]",
    "qua-fatih_seferagic_way2quran": "Fatih Seferagic [1]",
    # Hafs, voix qui quittent everyayah (aucune licence commerciale) pour la même
    # prise chez mp3quran : chaque fichier au verset retrouvé dans le fichier de
    # sourate (`outil.reporter`, niveau « reporté »).
    "reporte-fares-abbad": "Fares Abbad",
    "reporte-neana": "Ahmed Neana",
    "reporte-suesy": "As-Suesy",
    "reporte-ajamy": "Al-Ajamy",
    "reporte-ghamadi": "Saad Al-Ghamadi (1:1 hors table, lu dans 004.mp3)",
    "reporte-qahtani": "Khalid Al-Qahtani (1:1 hors table, basmala d'al-Anfal lue dans 008.mp3)",
    # Groupe du 2026-12-29 : proposées à l'écoute, pas encore branchées dans l'application.
    "reporte-qasim": "Abdulmohsen Al-Qasim (5:51-66, 9:1-43 et 9:83-129 : autre séance)",
    "reporte-bukhatir": "Salah Bukhatir (2 sauf 100, et 100 à 102 : autre séance)",
    "reporte-husary-mujawwad": "Mahmoud Khalil Al-Husary (mujawwad ; 62, 2:242 et 75:27 : autre prise)",
    "reporte-jibreel": "Muhammad Jibreel (4:60-87, 8 et 22 à 26 : autre séance)",
    # Versets et mots de Voltaro Studio (`outil.voltaro`, CC BY 4.0), 2026-12-22.
    "voltaro-johany": "Abdullah Al-Juhany",
    "voltaro-baleela": "Bandar Baleela",
    "voltaro-alaqimy": "Akram Al-Alaqimy",
    "voltaro-qasim": "Abdulmohsen Al-Qasim",
    "voltaro-budair": "Salah Al-Budair",
    "voltaro-sahl-yassin": "Sahl Yassin",
    "voltaro-ali-jaber": "Ali Jaber",
    "voltaro-abdulkareem": "Muhammad AbdulKareem",
    "voltaro-bukhatir": "Salah Bukhatir",
    "voltaro-matroud": "Abdullah Al-Matroud",
    "voltaro-qatami": "Nasser Al-Qatami",
    "voltaro-hudhaify": "Ali Al-Hudhaify",
    "voltaro-basfar": "Abdullah Basfar",
    "voltaro-ayyoub": "Muhammad Ayyoub",
    "voltaro-akhdar": "Ibrahim Al-Akhdar",
    "voltaro-husary-mujawwad": "Mahmoud Khalil Al-Husary (mujawwad)",
    "voltaro-iraoui-warsh": "Muhammad Al-Iraoui",
    "voltaro-deban-warsh": "Ahmed Deban",
    "voltaro-belalia-warsh": "Rachid Belalia",
    "voltaro-benkirane-warsh": "Abdelmoujib Benkirane",
    "voltaro-gharbi-warsh": "Mustapha Gharbi",
    "voltaro-lharraz-warsh": "Hicham Lharraz",
    "voltaro-tarabulsi-qalun": "Ahmed At-Tarabulsi",
    "voltaro-daawob-qalun": "Tareq Abdul Ghani Daawob",
    "voltaro-akri-qalun": "Marwan Al-Akri",
    "voltaro-abusnaina-qalun": "Muhammad Abu Sneina",
    "voltaro-qeniwa-qalun": "Muhammad Al-Amin Qeniwa",
    "voltaro-kshidan-qalun": "Ibrahim Kshidan",
    "voltaro-deban-shuba": "Ahmed Deban",
    # Alignées ici avec le même outil (`outil/aligner_mots.py`).
    "voltaro-achoura-warsh": "Abdul Muttalib Ibn Achoura, 45 sourates (archive.org, sans licence : compte de l'utilisateur seul)",
    "voltaro-saadi-warsh": "Jaafar As-Saadi, 23 sourates (archive.org, sans licence : compte de l'utilisateur seul)",
    "voltaro-bentahar": "Ibrahim Bentahar, 76 sourates : 1 à 6, 18, 46 à 114 (sa chaîne, avec son accord, servie par notre espace Cloudflare R2)",
    "voltaro-bentahar-warsh": "Ibrahim Bentahar en Warsh, 49 sourates (sa chaîne, avec son accord, servie par notre espace Cloudflare R2)",
    "voltaro-maslati-qalun": "Nour Al-Din Al-Maslati, sans la 59 (fichier coupé)",
    "voltaro-abdulkareem-warsh": "Muhammad AbdulKareem en Warsh, voie d'al-Asbahani",
    "voltaro-saltani-shuba": "Muftah As-Saltani, sourates 1 à 77",
    "voltaro-souilass-warsh": "Younes Souilass, 62 sourates",
    "voltaro-ifrad-warsh": "Rachid Ifrad, 44 sourates",
    "voltaro-sheim-warsh": "Abdelaziz Sheim, 16 sourates",
}


def _relever(rec: str, s: int, verifier: bool) -> str | None:
    f = DONNEES / rec / f"{s:03d}.json"
    if not f.exists():
        return f"{rec} {s:03d} : table absente"
    t = lire_json(f)
    if t.get("octets") and not verifier:
        return None
    taille = taille_distante(t["audio"])
    if taille is None:
        return f"{rec} {s:03d} : taille illisible ({t['audio']})"
    if t.get("octets") and t["octets"] != taille:
        return f"{rec} {s:03d} : taille changée ({t['octets']} → {taille})"
    if not t.get("octets"):
        t["octets"] = taille
        ecrire_json(f, t)
    return None


def main(args: list[str]) -> None:
    verifier = "--verifier" in args
    recs = [a for a in args if not a.startswith("--")] or list(APPLICATION)
    for rec in recs:
        if not (DONNEES / rec).exists():
            print(f"{rec} : pas encore de données", flush=True)
            continue
        with ThreadPoolExecutor(max_workers=8) as ex:
            notes = [n for n in ex.map(lambda s: _relever(rec, s, verifier), range(1, 115)) if n]
        print(f"{rec} : {'rien à signaler' if not notes else f'{len(notes)} problème(s)'}", flush=True)
        for n in notes[:10]:
            print("   ", n, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
