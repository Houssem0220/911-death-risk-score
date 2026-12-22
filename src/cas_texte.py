"""Score des modèles texte (BERT simple, UltraBERT-JEV, harrier 0.6B) à chaque étape de chaque appel, hors pli.
CPU seulement (régressions), 25 plis x 3 modèles en parallèle.

    python src/cas_texte.py --tous   ->  data/processed/evolution_scores.npz   (entrée de src/guidage.py)
    python src/cas_texte.py          ->  data/processed/cas/texte_evolution_modeles.npz (les 4 appels de l'étude de cas)

Même calcul que evolution.scores_hors_pli et le notebook 07 (mêmes plis, mêmes lignes d'entraînement, mêmes réglages) :
on apprend sur les débuts de 40, 100, 200 et 400 mots et la fin de chaque appel, puis on note toutes les étapes.
Entrées : data/processed/evolution_{bert,jev,harrier}.npz (src/evolution.py).
"""
import argparse
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from commun import PROCESSED, charger, coeurs, plis
from evolution import REPERES

CAS = ["call_694", "call_270", "call_436", "call_96"]
REGLAGES = {"bert": [-5, -1], "jev": [-4, 1], "harrier": [-6, -1]}  # bornes de Cs (logspace, 6 valeurs), comme le notebook 07


def pli(m, r, tr, te, z):
    V, appel, choisi, y, groupes = z["V"], z["appel"], z["choisi"], z["y"], z["groupes"]
    k = np.where(np.isin(appel, te) & z["cas"])[0]
    if len(k) == 0:  # aucun appel étudié dans ce pli de test
        return m, r, k, np.zeros(0)
    i = np.where(choisi & np.isin(appel, tr))[0]
    cv = list(GroupKFold(5).split(i, groups=groupes[appel[i]]))
    lo, hi = REGLAGES[m]
    mod = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(lo, hi, 6), cv=cv, scoring="roc_auc", max_iter=3000))
    mod.fit(V[i], y[appel[i]])
    return m, r, k, mod.decision_function(V[k])


def main(tous):
    b = charger()
    y, g = b.y.values, b.groupe.values
    idx = [int(np.where(b.call == c)[0][0]) for c in CAS]
    gardes, Z = {}, {}
    for m in REGLAGES:
        z = np.load(PROCESSED / f"evolution_{m}.npz")
        e = z["phrase"] == "" if "phrase" in z.files else np.ones(len(z["mots"]), bool)
        V, a, k = z["V"][e], z["appel"][e], z["mots"][e]
        fin = np.array([k[a == i].max() for i in range(len(y))])
        choisi = np.isin(k, REPERES) | (k == fin[a])
        cas = np.ones(len(a), bool) if tous else np.isin(a, idx)
        garde = choisi | cas  # l'ordre relatif des lignes est conservé : mêmes plis internes qu'avec toutes les lignes
        gardes[m] = (a[garde], k[garde], cas[garde])
        Z[m] = {"V": V[garde].astype(np.float32), "appel": a[garde], "choisi": choisi[garde], "cas": cas[garde], "y": y, "groupes": g}
    taches = [(m, r, tr, te) for m in REGLAGES for r, tr, te in plis(y, g)]
    res = Parallel(n_jobs=min(len(taches), coeurs()), max_nbytes=None, verbose=5)(
        delayed(pli)(m, r, tr, te, Z[m]) for m, r, tr, te in taches)
    S = {m: np.zeros((5, len(gardes[m][0]))) for m in REGLAGES}
    for m, r, k, s in res:
        S[m][r, k] = s
    out = {}
    for m in REGLAGES:
        a, k, cas = gardes[m]
        P = (1 / (1 + np.exp(-S[m]))).mean(0)  # moyenne des probabilités sur les 5 répétitions, comme le notebook 07
        if tous:
            out[f"{m}|appel"], out[f"{m}|mots"], out[f"{m}|p"], out[f"{m}|logit"] = a[cas], k[cas], P[cas], S[m][:, cas]
            continue
        for c, i in zip(CAS, idx):
            s = (a == i) & cas
            out[f"{c}|{m}|mots"], out[f"{c}|{m}|p"] = k[s], P[s]
            print(m, c, np.round(P[s], 2).tolist())
    f = PROCESSED / ("evolution_scores.npz" if tous else "cas/texte_evolution_modeles.npz")
    f.parent.mkdir(exist_ok=True)
    np.savez(f, **out)
    print("écrit", f.name)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tous", action="store_true")
    main(ap.parse_args().tous)
