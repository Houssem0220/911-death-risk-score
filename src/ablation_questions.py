"""Ablation des questions posées à UltraBERT-JEV : nombre et qualité.

    python src/ablation_questions.py          (après ultrabert_signaux.py --questions questions_v2.json)

Plan fixé avant de voir les réponses aux nouvelles questions (2026-12-20) :

Questions : les 16 d'origine (questions.json) et les 28 de questions_v2.json, figées avant le calcul :
20 « précises » (questions clés de régulation, faits concrets), 4 « vagues » (même sujet, formulation floue),
4 « placebo » (sans lien attendu avec un décès). Une question = toutes ses colonnes (un choix à 7 options = 7 colonnes).

A. Jeux de questions. Même régression et mêmes plis que comparer.py (5 plis x 5 répétitions, événements séparés),
   IC 95 % et écart apparié avec les 16 d'origine sur les mêmes tirages d'événements.
B. Chaque question seule, et chaque question retirée des 36 (16 + 20 précises).
C. Nombre de questions : k questions tirées au hasard parmi les 36, 30 tirages par k, et k questions choisies
   dans chaque pli d'entraînement (meilleure AUC seule, mesurée sur ce pli), jamais sur le pli de test.
   B et C utilisent une régression rapide à C fixé (0,1, choisi d'avance) ; on vérifie qu'elle donne presque
   la même AUC que la régression de comparer.py sur les jeux de A.

Sorties : data/processed/ablation_{jeux,questions,nombre}.csv
"""
import json
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from commun import PROCESSED, RACINE, auc, charger, plis, tirages
from comparer import NOMBRES, hors_pli, ic

RAPIDE = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
TAILLES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 36)
TIRAGES_K = 30


def questions():
    """{question: groupe} pour les 16 d'origine et les 28 nouvelles."""
    v1 = json.loads((RACINE / "src" / "questions.json").read_text(encoding="utf-8"))
    v2 = json.loads((RACINE / "src" / "questions_v2.json").read_text(encoding="utf-8"))
    return {**{q: "origine" for q in v1}, **{q: d["groupe"] for q, d in v2.items() if not q.startswith("_")}}


def donnees(n, base, G):
    X = pd.concat([pd.read_csv(PROCESSED / f"ultrabert-jev{s}_{n}.csv", index_col="call").loc[base.call] for s in ("", "-v2")], axis=1)
    cols = {q: [j for j, c in enumerate(X.columns) if c == q or c.startswith(q + "=")] for q in G}
    assert all(cols.values()) and sum(map(len, cols.values())) == X.shape[1]
    return X.values, cols


def jeux(G):
    par = lambda *g: [q for q, x in G.items() if x in g]
    precis = [q for q, x in G.items() if x.startswith("precis")]
    directes = ["deces", "mort_dite", "deja_mort", "mourant"]
    J = {"16 d'origine": par("origine"),
         "20 précises": precis,
         "16 d'origine + 20 précises": par("origine") + precis,
         "les 44": list(G),
         "4 vagues": par("vague"),
         "4 placebo": par("placebo"),
         "16 d'origine + 4 vagues": par("origine", "vague"),
         "16 d'origine + 4 placebo": par("origine", "placebo"),
         "4 questions directes sur le décès": directes,
         "36 sans les 4 directes": [q for q in par("origine") + precis if q not in directes]}
    for g in sorted({x for x in G.values() if x.startswith("precis")}):
        J[f"précises : {g.removeprefix('precis_')}"] = par(g)
    return J


def cv_rapide(X, y, taches):
    """Scores hors pli avec RAPIDE, sans parallélisme (on parallélise au-dessus)."""
    s = np.zeros((taches[-1][0] + 1, len(y)))
    for r, tr, te in taches:
        s[r, te] = RAPIDE.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return auc(y, s)


def cv_selection(X, y, taches, cols, qs, tailles):
    """Pour chaque k : les k questions dont l'AUC seule est la meilleure sur le pli d'entraînement (ajustée et mesurée
    sur ce pli uniquement), puis la régression sur ces k questions. Le pli de test ne sert jamais au choix."""
    s = np.zeros((len(tailles), taches[-1][0] + 1, len(y)))
    for r, tr, te in taches:
        note = {q: auc(y[tr], RAPIDE.fit(X[tr][:, cols[q]], y[tr]).predict_proba(X[tr][:, cols[q]])[:, 1][None]) for q in qs}
        ordre = sorted(qs, key=note.get, reverse=True)
        for i, k in enumerate(tailles):
            garde = colonnes(cols, ordre[:k])
            s[i, r, te] = RAPIDE.fit(X[tr][:, garde], y[tr]).predict_proba(X[te][:, garde])[:, 1]
    return [auc(y, x) for x in s]


def colonnes(cols, qs):
    return sum((cols[q] for q in qs), [])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    base, G = charger(), questions()
    y, g, tir = base.y.values, base.groupe.values, tirages(base.groupe)
    taches = plis(y, g)
    J = jeux(G)
    pool = J["16 d'origine + 20 précises"]
    A, B, C = [], [], []
    for n in (100, 200, 0):
        X, cols = donnees(n, base, G)
        mots = n or "tous"
        # A. jeux de questions, régression de comparer.py
        S = {nom: hors_pli(NOMBRES, X[:, colonnes(cols, qs)], y, g) for nom, qs in J.items()}
        ref = S["16 d'origine"]
        for nom, s in S.items():
            l = {"mots": mots, "jeu": nom, "questions": len(J[nom]), "colonnes": len(colonnes(cols, J[nom]))}
            l["auc"], l["bas"], l["haut"] = ic(lambda i: auc(y[i], s[:, i]), tir)
            l["ecart"], l["ecart_bas"], l["ecart_haut"] = ic(lambda i: auc(y[i], s[:, i]) - auc(y[i], ref[:, i]), tir)
            l["auc_rapide"] = cv_rapide(X[:, colonnes(cols, J[nom])], y, taches)
            A.append(l)
        print(pd.DataFrame([a for a in A if a["mots"] == mots]).round(3).to_string(index=False), flush=True)
        # B. chaque question seule, et retirée des 36
        tout = cv_rapide(X[:, colonnes(cols, pool)], y, taches)
        seul = Parallel(n_jobs=6)(delayed(cv_rapide)(X[:, cols[q]], y, taches) for q in G)
        sans = Parallel(n_jobs=6)(delayed(cv_rapide)(X[:, colonnes(cols, [p for p in pool if p != q])], y, taches) for q in pool)
        sans = dict(zip(pool, sans))
        B += [{"mots": mots, "question": q, "groupe": G[q], "auc_seule": a, "perte_si_retiree": tout - sans[q] if q in sans else np.nan}
              for q, a in zip(G, seul)]
        # C. nombre de questions
        rng = np.random.default_rng(0)
        tir_k = [(k, d, list(rng.choice(pool, k, replace=False))) for k in TAILLES for d in range(TIRAGES_K if k < len(pool) else 1)]
        res = Parallel(n_jobs=6)(delayed(cv_rapide)(X[:, colonnes(cols, qs)], y, taches) for _, _, qs in tir_k)
        C += [{"mots": mots, "k": k, "tirage": d, "mode": "hasard", "auc": a} for (k, d, _), a in zip(tir_k, res)]
        res = cv_selection(X, y, taches, cols, pool, TAILLES)
        C += [{"mots": mots, "k": k, "tirage": 0, "mode": "choisies dans le pli", "auc": a} for k, a in zip(TAILLES, res)]
        print(pd.DataFrame(C).query("mots == @mots").groupby(["mode", "k"]).auc.describe()[["count", "mean", "min", "max"]].round(3), flush=True)
    for nom, T in (("jeux", A), ("questions", B), ("nombre", C)):
        pd.DataFrame(T).to_csv(PROCESSED / f"ablation_{nom}.csv", index=False, encoding="utf-8")
    print("écrit ablation_{jeux,questions,nombre}.csv")
