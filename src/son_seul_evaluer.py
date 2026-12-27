"""Le son seul donne-t-il les mêmes résultats que la transcription fournie ? Évaluation sans GPU.

    python src/son_seul_evaluer.py   ->  data/processed/son_seul/resultats.txt, resultats.csv, scores.npz

Même protocole que tout le projet : 700 appels, 25 plis groupés par événement (commun.plis), mêmes classifieurs
(comparer.TEXTE, comparer.NOMBRES, evaluer_embeddings.VECTEURS), mêmes 1000 tirages d'événements pour les intervalles,
différences appariées. Les configurations sont celles du projet, figées avant ce test : aucune n'est re-sélectionnée.

Référence (transcription fournie) : les prédictions hors pli déjà calculées par selection_imbriquee.py.
Voie A (notre transcription du son, src/son_seul.py asr puis traits) : data/processed/son_seul/calcul/feats/<source>/.
  large-v3-exact : la recette de la transcription fournie ; fournie : le texte fourni passé par la même chaîne
  (contrôle, écart attendu 0) ; large-v3-turbo, small, base, tiny : Whisper plus petits.
Voie B (aucun texte à la prédiction) : calcul/enc_stats.npz (encodeur moyenné), calcul/eleve/pli*.npz (élève).
"""
import json
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from commun import PROCESSED, auc, charger, plis, tirages
from comparer import NOMBRES, TEXTE, _pli, ic, logit
from evaluer_embeddings import VECTEURS

S = PROCESSED / "son_seul"
CALCUL = S / "calcul"
LECTURES = {"m100": (100, "100 premiers mots"), "m200": (200, "200 premiers mots"), "complet": (0, "Appel complet")}
TEMPS = (30, 60, 90, 120, 180, 300)
REF_NOMS = {"TF-IDF": "TF-IDF (référence)", "harrier": "harrier 0.6B", "JEV16": "UltraBERT-JEV, 16 signaux"}


def sigmoide(z):
    return 1 / (1 + np.exp(-z))


def oof(modele, X, y, P, pool):
    s = np.zeros((5, len(y)))
    for (r, _, te), p in zip(P, pool(delayed(_pli)(modele, X, y, tr, te) for _, tr, te in P)):
        s[r, te] = p
    return s


def reference(base, P):
    """Prédictions hors pli de la transcription fournie, telles que publiées (selection_predictions.npz)."""
    R = dict(np.load(PROCESSED / "selection_predictions.npz"))
    out = {}
    for lec, (n, _) in LECTURES.items():
        for court, nom in REF_NOMS.items():
            nom = "harrier 0.6B, blocs" if (court == "harrier" and n == 0) else nom
            s = np.zeros((5, len(base)))
            for k, (r, tr, te) in enumerate(P):
                s[r, te] = R[f"{n}|{nom}|{k}|externe"]
            out[lec, court] = s
        out[lec, "harrier + JEV16"] = sigmoide(logit(out[lec, "harrier"]) + logit(out[lec, "JEV16"]))
    return out


def jev_matrice(fichiers, calls, colonnes):
    lignes = {}
    for f in fichiers:
        if f.exists():
            d = json.loads(f.read_text())
            lignes.update(zip(d["call"], d["lignes"]))
    if not all(c in lignes for c in calls):
        return None
    return np.array([[lignes[c][k] for k in colonnes] for c in calls])


def source(nom, calls):
    d = CALCUL / "feats" / nom
    if not (d / "harrier.npz").exists():
        return {}
    h, T = dict(np.load(d / "harrier.npz")), json.loads((d / "textes.json").read_text(encoding="utf-8"))
    assert list(h["call"]) == list(calls)
    return {lec: {"texte": np.array(T[lec], dtype=object), "harrier": h[lec], "jev_fichiers": [d / f"jev_{lec}.json"]}
            for lec in T if lec in h}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    base = charger()
    calls, y, g = list(base.call), base.y.values, base.groupe.values
    P, tir = plis(y, g), tirages(g)
    colonnes = list(pd.read_csv(PROCESSED / "ultrabert-jev_0.csv", index_col="call").columns)
    ref = reference(base, P)
    scores, lignes = {("fournie", *k): v for k, v in ref.items()}, []

    with Parallel(n_jobs=6, max_nbytes=None) as pool:
        # SON_CACHE=1 : reprend les scores hors pli de scores.npz (mêmes entrées) et ne calcule que les nouveaux
        cache = dict(np.load(S / "scores.npz")) if os.environ.get("SON_CACHE") and (S / "scores.npz").exists() else {}

        def calc(cle, modele, X):
            return cache["|".join(cle)] if "|".join(cle) in cache else oof(modele, X, y, P, pool)

        sources = {}
        for nom in ("large-v3-exact", "large-v3-turbo", "small", "base", "tiny"):
            sources[nom] = source(nom, calls)
        # contrôle de la chaîne : la transcription fournie passée par le même code que le son (écart attendu : 0)
        sources["fournie, même chaîne"] = source("fournie", calls)
        for src, lecs in sources.items():
            for lec, d in lecs.items():
                scores[src, lec, "TF-IDF"] = calc((src, lec, "TF-IDF"), TEXTE, d["texte"])
                scores[src, lec, "harrier"] = calc((src, lec, "harrier"), VECTEURS, d["harrier"])
                J = jev_matrice(d["jev_fichiers"], calls, colonnes)
                if J is not None:
                    scores[src, lec, "JEV16"] = calc((src, lec, "JEV16"), NOMBRES, J)
                    scores[src, lec, "harrier + JEV16"] = sigmoide(logit(scores[src, lec, "harrier"]) + logit(scores[src, lec, "JEV16"]))
                print(src, lec, {m: round(auc(y, scores[src, lec, m]), 3) for m in ("TF-IDF", "harrier", "JEV16", "harrier + JEV16")
                                 if (src, lec, m) in scores}, flush=True)

        # voie B : aucun texte à la prédiction
        if (CALCUL / "enc_stats.npz").exists():
            z = np.load(CALCUL / "enc_stats.npz")
            assert list(z["call"]) == calls
            scores["encodeur", "complet", "moyenne et écart-type"] = calc(("encodeur", "complet", "moyenne et écart-type"), VECTEURS, z["stats"])
        E = sorted((CALCUL / "eleve").glob("pli*.npz"))
        if len(E) == 5:
            Z = [dict(np.load(f)) for f in E]
            for lec in ["complet", *(f"t{p}" for p in TEMPS)]:
                v = {c: x for z in Z for c, x in zip(z["call"], z[lec])}
                scores["élève audio", lec, "harrier"] = calc(("élève audio", lec, "harrier"), VECTEURS, np.stack([v[c] for c in calls]))
            lignes.append("élève : cosinus avec harrier sur les fenêtres des appels jamais entendus, par pli : "
                          + ", ".join(f"{float(z['cos_test']):.3f}" for z in Z) + " ; R² : "
                          + ", ".join(f"{float(z['r2_test']):.3f}" for z in Z))

        # tableau : AUC, IC, et écart apparié avec la transcription fournie (même modèle, même lecture)
        def mesure(cle):
            s = scores[cle]
            l = {"source": cle[0], "lecture": cle[1], "modele": cle[2]}
            l["auc"], l["bas"], l["haut"] = ic(lambda i: auc(y[i], s[:, i]), tir)
            refk = ("fournie", cle[1], cle[2])
            if cle[0] != "fournie" and refk in scores:
                r = scores[refk]
                l["ecart"], l["ecart_bas"], l["ecart_haut"] = ic(lambda i: auc(y[i], s[:, i]) - auc(y[i], r[:, i]), tir)
            refh = ("fournie", "complet", "harrier")
            if cle[0] in ("encodeur", "élève audio") and cle[1] == "complet":
                r = scores[refh]
                l["ecart"], l["ecart_bas"], l["ecart_haut"] = ic(lambda i: auc(y[i], s[:, i]) - auc(y[i], r[:, i]), tir)
            return l

        R = pd.DataFrame(pool(delayed(mesure)(c) for c in scores))
    R.to_csv(S / "resultats.csv", index=False, encoding="utf-8")
    np.savez_compressed(S / "scores.npz", **{"|".join(c): v for c, v in scores.items()})
    for (src, lec), t in R.groupby(["source", "lecture"], sort=False):
        lignes.append(f"=== {src}, {lec}")
        for _, l in t.iterrows():
            e = "" if pd.isna(l.get("ecart")) else f"   écart avec la transcription fournie {l.ecart:+.3f} [{l.ecart_bas:+.3f}, {l.ecart_haut:+.3f}]"
            lignes.append(f"  {l.modele:<24} AUC {l.auc:.3f} [{l.bas:.3f}, {l.haut:.3f}]{e}")
    texte = "\n".join(lignes)
    (S / "resultats.txt").write_text(texte, encoding="utf-8")
    print(texte)


if __name__ == "__main__":
    main()
