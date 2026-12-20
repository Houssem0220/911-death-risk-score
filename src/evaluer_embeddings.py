"""Évalue les embeddings contre la référence TF-IDF : mêmes plis, mêmes événements, mêmes tirages que comparer.py.

    python src/evaluer_embeddings.py   ->  data/processed/embeddings_scores.npz  et  embeddings_resultats.csv

Comparaison principale, fixée avant de voir les résultats : EmbeddingGemma 2 lu par blocs contre TF-IDF, appel complet.
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # le parallélisme est entre les plis
    os.environ.setdefault(v, "1")
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from commun import PROCESSED, auc, auc_intra, charger, plis, premiers_mots, tirages
from comparer import REF, TEXTE, _pli, ic, logit

VECTEURS = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-6, 0, 9), cv=5, scoring="roc_auc", max_iter=5000))
FICHIERS = {"EmbeddingGemma 2": "embeddinggemma-2", "harrier 0.6B": "harrier-oss-v1-0.6b",
            "harrier sans consigne": "harrier-oss-v1-0.6b_sans-consigne", "Gemma 2 consigne décès": "embeddinggemma-2_consigne-deces"}
LECTURES = {"100 premiers mots": (100, ["m100"]), "200 premiers mots": (200, ["m200"]), "Appel complet": (0, ["blocs", "entier"])}


def vecteurs(base):
    """{modèle: {représentation: vecteurs}}, dans l'ordre de base."""
    E = {}
    for nom, f in FICHIERS.items():
        z = np.load(PROCESSED / f"emb_{f}.npz")
        assert (z["call"] == base.call.values).all(), f
        E[nom] = {k: z[k] for k in z.files if k != "call"}
    if all((PROCESSED / f"bert_{n}.npy").exists() for n in (0, 100, 200)):  # src/bert_embeddings.py
        E["gte-modernbert"] = {r: np.load(PROCESSED / f"bert_{n}.npy") for r, n in (("m100", 100), ("m200", 200), ("entier", 0))}
    return E


def mesurer(cle, v, ref, y, types, tir):
    viol = types == "Violence, arme"
    l = dict(zip(("lecture", "modele"), cle))
    for nom, f in {"auc": lambda i, s: auc(y[i], s[:, i]), "intra": lambda i, s: auc_intra(y[i], s[:, i], types[i])}.items():
        l[nom], l[nom + "_bas"], l[nom + "_haut"] = ic(lambda i: f(i, v), tir)
        if cle[1] != REF:
            l[nom + "_ecart"], l[nom + "_ecart_bas"], l[nom + "_ecart_haut"] = ic(lambda i: f(i, v) - f(i, ref), tir)
    l["violences"] = auc(y[viol], v[:, viol])
    return l


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    t0, base = time.time(), charger()
    y, g, types = base.y.values, base.groupe.values, base.type.values
    entrees = {}  # (lecture, modèle): (classifieur, données)
    for lecture, (n, reps) in LECTURES.items():
        entrees[lecture, REF] = TEXTE, np.array(premiers_mots(base.text, n) if n else list(base.text), dtype=object)
        for nom, d in vecteurs(base).items():
            for r in (r for r in reps if r in d):
                entrees[lecture, nom if n else f"{nom}, {r}"] = VECTEURS, d[r]
    P = plis(y, g)
    with Parallel(n_jobs=6, max_nbytes=None) as pool:
        taches = [(c, r, tr, te) for c in entrees for r, tr, te in P]
        S = {c: np.zeros((P[-1][0] + 1, len(y))) for c in entrees}
        for (c, r, _, te), p in zip(taches, pool(delayed(_pli)(*entrees[c], y, tr, te) for c, _, tr, te in taches)):
            S[c][r, te] = p
        print(f"apprentissage : {time.time() - t0:.0f} s", flush=True)
        for lecture, (n, _) in LECTURES.items():
            S[lecture, "TF-IDF + EmbeddingGemma 2"] = logit(S[lecture, REF]) + logit(S[lecture, "EmbeddingGemma 2" if n else "EmbeddingGemma 2, blocs"])
        tir = tirages(g)
        cles = sorted(S, key=lambda c: list(LECTURES).index(c[0]))
        R = pd.DataFrame(pool(delayed(mesurer)(c, S[c], S[c[0], REF], y, types, tir) for c in cles))
    np.savez_compressed(PROCESSED / "embeddings_scores.npz", call=base.call.values.astype(str), **{"|".join(c): S[c] for c in cles})
    R.to_csv(PROCESSED / "embeddings_resultats.csv", index=False, encoding="utf-8")
    print(R.round(3).to_string(index=False))
    print(f"total : {time.time() - t0:.0f} s")
