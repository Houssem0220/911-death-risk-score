"""Refait, sans GPU, tous les chiffres du rapport et de la présentation à partir des données dérivées livrées.

    python reproduire_tout.py              toutes les étapes, dans l'ordre (DUREE_TOUT)
    python reproduire_tout.py --rapide     saute les trois étapes longues (sélection imbriquée, MIL, courbes du texte)
                                           et garde leurs sorties livrées (DUREE_RAPIDE)
    python reproduire_tout.py --liste      la liste des étapes, sans rien lancer
    python reproduire_tout.py --depuis 12  reprend à l'étape 12
    python reproduire_tout.py --comparer   compare les sorties refaites à nos sorties publiées (resultats_publies/)

Chaque étape écrit sa sortie écran dans sorties/<numéro>_<nom>.txt ; les fichiers de résultats sont réécrits dans
data/processed/. Nos sorties publiées sont dans resultats_publies/ pour comparer. Les notebooks sont exécutés à la fin,
dans des copies (sorties/notebooks/) : ceux de notebooks/ gardent nos sorties.
Avant : pip install -r requirements.txt, et les données brutes dans data/raw/ (voir REPRODUIRE.md).
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parent
PY = sys.executable
# (nom, commande, longue, ce que l'étape refait)
ETAPES = [
    ("appels", [PY, "src/comparer.py", "exporter"], False, "data/processed/appels.jsonl : les 700 appels, événements regroupés"),
    ("questions", [PY, "src/comparer.py"], False, "Laya et UltraBERT-JEV contre le BERT simple et TF-IDF"),
    ("vecteurs", [PY, "src/evaluer_embeddings.py"], False, "EmbeddingGemma, harrier et leurs contrôles de consigne"),
    ("selection_preparer", [PY, "src/selection_imbriquee.py", "preparer"], False, "entrées de la sélection imbriquée"),
    ("selection_calculer", [PY, "src/selection_imbriquee.py", "calculer"], True, "les 19 à 21 candidats, plis internes"),
    ("selection_analyser", [PY, "src/selection_imbriquee.py", "analyser"], False,
     "tableau principal, sélection imbriquée, calibration, prévalence"),
    ("ablation", [PY, "src/ablation_questions.py"], False, "nombre et qualité des questions (4, 12, 16, 36)"),
    ("mil_preparer", [PY, "src/mil.py", "preparer"], False, "entrées du MIL"),
    ("mil", [PY, "src/mil.py"], True, "apprentissage multi-instances (passages de 64 mots)"),
    ("reglage_fin", [PY, "src/reglage_fin.py", "analyser"], False, "réglage fin contre gelé + régression"),
    ("sons_90s", [PY, "src/sons_residuel.py"], False, "le son des 90 premières secondes ajouté au texte"),
    ("whisper_jev", [PY, "src/whisper_jev_evaluer.py"], False, "Whisper-Jev : le son seul, et texte + son"),
    ("courbes_texte", [PY, "src/cas_texte.py", "--tous"], True, "score du texte à chaque étape de chaque appel"),
    ("trous_cas", [PY, "src/trous.py"], False, "les trous de call_694 et des trois autres appels étudiés"),
    ("guidage", [PY, "src/guidage.py"], False, "le son guidé là où le texte est aveugle"),
    ("erreurs", [PY, "src/annotation.py", "evaluer"], False, "analyse des erreurs, fiabilité des questions"),
    ("son_seul", [PY, "src/son_seul_evaluer.py"], False, "notre transcription du son à la place du texte fourni"),
    ("son_acoustique", [PY, "src/son_acoustique_evaluer.py"], False, "le son sans les mots (voix, respiration, encodeurs)"),
    ("son_acoustique_residuel", [PY, "src/son_acoustique_residuel.py"], False, "le son sans les mots ajouté au texte"),
    ("latence", [PY, "src/latence_tableau.py"], False, "latence de chaque modèle et des combinaisons"),
    ("notebooks", [PY, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--output-dir", "sorties/notebooks",
                   "--ExecutePreprocessor.timeout=3600", *sorted(str(p.relative_to(RACINE)) for p in (RACINE / "notebooks").glob("0*.ipynb"))],
     False, "les 8 notebooks (figures et tableaux du rapport)"),
]

P, PUB = "data/processed/", "resultats_publies/"
# (sortie refaite, notre sortie publiée)
A_COMPARER = [(P + f, PUB + f) for f in (
    "selection_resultats.txt", "selection_choix.csv", "calibration_resultats.csv", "embeddings_resultats.csv",
    "comparaison_0.csv", "comparaison_100.csv", "comparaison_200.csv", "ablation_nombre.csv", "ablation_jeux.csv",
    "ablation_questions.csv", "mil_resultats.txt", "reglage_fin_resultats.txt")] + [
    ("sorties/11_sons_90s.txt", PUB + "sons_residuel.txt"),
    (P + "son_seul/resultats.txt", PUB + "son_seul_resultats.txt"),
    (P + "son_seul/resultats.csv", PUB + "son_seul_resultats.csv"),
    (P + "son_acoustique/resultats.txt", PUB + "son_acoustique_resultats.txt"),
    (P + "son_acoustique/residuel.txt", PUB + "son_acoustique_residuel.txt"),
    (P + "latence/latence.txt", PUB + "latence.txt"),
]
NOMBRE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?")


def comparer():
    """Pour chaque sortie : lignes identiques, et le plus grand écart entre deux nombres de lignes de même forme."""
    print(f"{'fichier':44s} {'lignes':>8s} {'identiques':>10s} {'écart max':>10s}")
    for refait, publie in A_COMPARER:
        a, b = RACINE / refait, RACINE / publie
        if not a.exists():
            print(f"{refait:44s} pas encore refait")
            continue
        la, lb = a.read_text(encoding="utf-8").splitlines(), b.read_text(encoding="utf-8").splitlines()
        pareilles, ecart, formes = sum(x == y for x, y in zip(la, lb)), 0.0, 0
        for x, y in zip(la, lb):
            if x != y and NOMBRE.sub("#", x) == NOMBRE.sub("#", y):
                ecart = max([ecart] + [abs(float(u) - float(v)) for u, v in zip(NOMBRE.findall(x), NOMBRE.findall(y))])
            elif x != y:
                formes += 1
        note = "" if len(la) == len(lb) else f" ({len(la)} lignes contre {len(lb)})"
        note += f" ; {formes} lignes de forme différente" if formes else ""
        print(f"{refait:44s} {len(lb):8d} {pareilles:10d} {ecart:10.1e}{note}")
    print("Un écart vient aussi des durées mesurées (secondes) que certaines sorties affichent.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapide", action="store_true")
    ap.add_argument("--liste", action="store_true")
    ap.add_argument("--comparer", action="store_true", help="compare les sorties refaites à resultats_publies/")
    ap.add_argument("--depuis", type=int, default=1)
    a = ap.parse_args()
    if a.comparer:
        return comparer()
    if a.liste:
        for k, (nom, cmd, longue, quoi) in enumerate(ETAPES, 1):
            print(f"{k:2d}  {nom:24s} {'(longue) ' if longue else ''}{quoi}")
        return
    sorties = RACINE / "sorties"
    sorties.mkdir(exist_ok=True)
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    for k, (nom, cmd, longue, quoi) in enumerate(ETAPES, 1):
        if k < a.depuis:
            continue
        if longue and a.rapide:
            print(f"{k:2d} {nom:24s} sautée (--rapide) : sortie livrée gardée", flush=True)
            continue
        t0 = time.time()
        print(f"{k:2d} {nom:24s} {quoi} ...", end=" ", flush=True)
        f = sorties / f"{k:02d}_{nom}.txt"
        with open(f, "w", encoding="utf-8") as h:
            r = subprocess.run(cmd, cwd=RACINE, stdout=h, stderr=subprocess.STDOUT, env=env)
        print(f"{'ok' if r.returncode == 0 else 'ÉCHEC'} en {time.time() - t0:.0f} s -> {f.relative_to(RACINE)}", flush=True)
        if r.returncode != 0:
            print(f"   voir {f} ; reprendre avec : python reproduire_tout.py --depuis {k}")
            sys.exit(1)


if __name__ == "__main__":
    main()
