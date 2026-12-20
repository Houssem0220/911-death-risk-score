"""Compare Laya, UltraBERT, un BERT simple et la référence TF-IDF : mêmes plis, mêmes événements, mêmes tirages.

    python src/comparer.py exporter   ->  data/processed/appels.jsonl (texte seul, pour les modèles sur GPU)
    python src/comparer.py [0 200 100]  ->  data/processed/comparaison_<mots>.csv (0 = appel complet)

Lit les sorties présentes de laya_signaux.py, ultrabert_signaux.py et bert_embeddings.py, ignore celles qui manquent.
Tout ce qui est appris l'est à l'intérieur des plis d'entraînement.
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from commun import PROCESSED, auc, auc_intra, charger, plis, premiers_mots, tirages

TEXTE = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, strip_accents="unicode"),
                      LogisticRegression(C=1.0, max_iter=2000))
NOMBRES = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-4, 1, 8), cv=5, scoring="roc_auc", max_iter=5000))
REF = "TF-IDF (référence)"


def _pli(modele, X, y, tr, te):
    return clone(modele).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]


def hors_pli(modele, X, y, groupes):
    """Score de chaque appel par des modèles qui n'ont pas vu son événement. Une ligne par répétition."""
    taches = plis(y, groupes)
    s = np.zeros((taches[-1][0] + 1, len(y)))
    for (r, _, te), p in zip(taches, Parallel(n_jobs=int(os.environ.get("N_JOBS", 3)), max_nbytes=None)(delayed(_pli)(modele, X, y, tr, te) for _, tr, te in taches)):
        s[r, te] = p
    return s


def ic(f, tir):
    """Valeur sur tous les appels et IC 95 % sur les tirages d'événements."""
    return (f(slice(None)), *np.percentile([f(i) for i in tir], [2.5, 97.5]))


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def scores(base, n):
    """{modèle: scores} avec les n premiers mots (0 = appel complet)."""
    y, g = base.y.values, base.groupe.values
    textes = np.array(premiers_mots(base.text, n) if n else list(base.text), dtype=object)
    s = {REF: hors_pli(TEXTE, textes, y, g)}
    for f in sorted([*PROCESSED.glob(f"laya*_{n}.csv"), *PROCESSED.glob(f"ultrabert-jev_{n}.csv")]):
        m = re.match(r"(.+)_(\d+)_\d+$", f.stem)  # la fenêtre n'est indiquée que pour Laya
        nom = "{} ({})".format(*m.groups()) if m else f.stem.rsplit("_", 1)[0]
        X = pd.read_csv(f, index_col="call").loc[base.call]
        s[f"{nom} : question directe, sans entraînement"] = X["deces__max" if "deces__max" in X else "deces"].values[None, :]
        s[f"{nom} : signaux + régression"] = hors_pli(NOMBRES, X.values, y, g)
        s[f"{nom} : signaux + TF-IDF (moyenne)"] = logit(s[f"{nom} : signaux + régression"]) + logit(s[REF])
    for f, nom in ((f"bert_{n}.npy", "BERT simple"), (f"bert_ultra_{n}.npy", "UltraBERT simple")):
        if (PROCESSED / f).exists():
            s[f"{nom} : embeddings + régression"] = hors_pli(NOMBRES, np.load(PROCESSED / f), y, g)
    return s


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    base = charger()
    if sys.argv[1:] == ["exporter"]:
        with open(PROCESSED / "appels.jsonl", "w", encoding="utf-8", newline="\n") as h:
            h.writelines(json.dumps({"call": c, "text": t}, ensure_ascii=False) + "\n" for c, t in zip(base.call, base.text))
        sys.exit()
    y, types, tir = base.y.values, base.type.values, tirages(base.groupe)
    for n in [int(a) for a in sys.argv[1:]] or (0, 200, 100):
        s, lignes = scores(base, n), []
        for nom, v in s.items():
            l = {"mots": n or "tous", "modele": nom}
            l["auc"], l["bas"], l["haut"] = ic(lambda i: auc(y[i], v[:, i]), tir)
            l["intra_type"], l["intra_bas"], l["intra_haut"] = ic(lambda i: auc_intra(y[i], v[:, i], types[i]), tir)
            if nom != REF:
                l["ecart"], l["ecart_bas"], l["ecart_haut"] = ic(lambda i: auc(y[i], v[:, i]) - auc(y[i], s[REF][:, i]), tir)
            lignes.append(l)
        T = pd.DataFrame(lignes)
        T.to_csv(PROCESSED / f"comparaison_{n}.csv", index=False, encoding="utf-8")
        print(T.round(3).to_string(index=False), flush=True)
