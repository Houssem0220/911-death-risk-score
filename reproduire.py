"""Refait le tableau principal (AUC de chaque modèle à 100 mots, 200 mots et sur l'appel complet), sans GPU.

    python reproduire.py            tout le tableau
    python reproduire.py --court    seulement TF-IDF, harrier, UltraBERT-JEV et leur combinaison

Part des vecteurs et des réponses des modèles gelés, déjà calculés dans data/processed. Réapprend toutes les têtes, avec les
mêmes 25 plis groupés par événement, compare à la valeur publiée et sort en erreur si l'écart dépasse 0,001.
Pour recalculer aussi les vecteurs (GPU) : voir README.md.
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # le parallélisme est entre les plis
    os.environ.setdefault(v, "1")
import sys
import time
from pathlib import Path

os.environ.setdefault("N_JOBS", str(min(8, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from commun import PROCESSED, auc, charger, premiers_mots, tirages  # noqa: E402
from comparer import NOMBRES, TEXTE, hors_pli, ic, logit  # noqa: E402
from evaluer_embeddings import VECTEURS  # noqa: E402

LECTURES = {100: "100 mots", 200: "200 mots", 0: "complet"}
# (nom, court, valeurs publiées à 100 mots, 200 mots, appel complet)
TABLEAU = [("TF-IDF (référence)", 1, 0.669, 0.711, 0.757), ("EmbeddingGemma 2", 0, 0.706, 0.733, 0.759),
           ("gte-modernbert (BERT)", 0, 0.733, 0.758, 0.767), ("UltraBERT-Embed", 0, 0.735, 0.756, 0.774),
           ("harrier 0.6B", 1, 0.735, 0.781, 0.801), ("Laya, question directe", 0, 0.640, 0.670, 0.689),
           ("Laya, 16 questions", 0, 0.701, 0.707, 0.727), ("UltraBERT-JEV, question directe", 0, 0.672, 0.683, 0.739),
           ("UltraBERT-JEV, 16 questions", 1, 0.713, 0.733, 0.790), ("UltraBERT-JEV 16 + TF-IDF", 0, 0.726, 0.751, 0.804),
           ("harrier + UltraBERT-JEV 16", 1, 0.738, 0.778, 0.822)]


def entree(nom, n, b):
    """(classifieur ou None, données) d'un modèle pour une lecture."""
    csv = lambda f: pd.read_csv(PROCESSED / f, index_col="call").loc[b.call]
    def emb(f):
        z = np.load(PROCESSED / f"emb_{f}.npz")
        assert (z["call"] == b.call.values).all()
        return z["blocs" if not n else f"m{n}"]
    return {"TF-IDF (référence)": lambda: (TEXTE, np.array(premiers_mots(b.text, n) if n else list(b.text), dtype=object)),
            "EmbeddingGemma 2": lambda: (VECTEURS, emb("embeddinggemma-2")),
            "harrier 0.6B": lambda: (VECTEURS, emb("harrier-oss-v1-0.6b")),
            "gte-modernbert (BERT)": lambda: (NOMBRES, np.load(PROCESSED / f"bert_{n}.npy")),
            "UltraBERT-Embed": lambda: (NOMBRES, np.load(PROCESSED / f"bert_ultra_{n}.npy")),
            "Laya, question directe": lambda: (None, csv(f"laya_512_{n}.csv")["deces__max"].values),
            "Laya, 16 questions": lambda: (NOMBRES, csv(f"laya_512_{n}.csv").values),
            "UltraBERT-JEV, question directe": lambda: (None, csv(f"ultrabert-jev_{n}.csv")["deces"].values),
            "UltraBERT-JEV, 16 questions": lambda: (NOMBRES, csv(f"ultrabert-jev_{n}.csv").values)}[nom]()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    t0, b, court = time.time(), charger(), "--court" in sys.argv
    y, g, tir = b.y.values, b.groupe.values, tirages(b.groupe)
    print(f"{len(b)} appels, {len(np.unique(g))} événements, {y.mean():.0%} liés à un décès ; {os.environ['N_JOBS']} cœurs")
    print(f"{'modèle':<34}" + "".join(f"{l + ' (publié)':>40}" for l in LECTURES.values()))
    S, pire = {}, 0.0
    for nom, dans_court, *publie in TABLEAU:
        if court and not dans_court:
            continue
        ligne = f"{nom:<34}"
        for n, ref in zip(LECTURES, publie):
            if " + " in nom:  # somme des log-cotes, aucun paramètre appris
                x, z = {"harrier + UltraBERT-JEV 16": ("harrier 0.6B", "UltraBERT-JEV, 16 questions"),
                        "UltraBERT-JEV 16 + TF-IDF": ("UltraBERT-JEV, 16 questions", "TF-IDF (référence)")}[nom]
                s = logit(S[x, n]) + logit(S[z, n])
            else:
                m, X = entree(nom, n, b)
                s = X[None, :] if m is None else hors_pli(m, X, y, g)
            S[nom, n] = s
            v = ic(lambda i: auc(y[i], s[:, i]), tir)
            pire = max(pire, abs(round(v[0], 3) - ref))
            ligne += f"{f'{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}] ({ref:.3f})':>40}"
        print(ligne, flush=True)
    print(f"plus grand écart avec le tableau publié : {pire:.3f} ; {time.time() - t0:.0f} s")
    sys.exit(pire > 0.0011)


if __name__ == "__main__":
    main()
