"""Échantillon d'appels annotés à l'aveugle : voir data/annotations/GUIDE.md.

    python src/annotation.py tirer   ->  data/annotations/echantillon.csv (cases du modèle, à ne pas ouvrir avant d'annoter)
    python src/annotation.py evaluer ->  origine des erreurs du modèle, fiabilité des questions (resultats.csv, fiabilite_questions.csv)
    python src/annotation.py accord  ->  accord entre une seconde annotation (annotations_2.csv, exportée par annoter.html) et annotations.csv
"""
import sys

import numpy as np
import pandas as pd

from commun import PROCESSED, RACINE, charger
from comparer import NOMBRES, hors_pli

DOSSIER = RACINE / "data" / "annotations"
PAR_CASE, MAX_MOTS, SEUIL = 16, 1500, 0.5
# Appels déjà lus ou dont l'issue était déjà connue pendant l'analyse : l'annotation n'y serait pas aveugle.
CONNUS = ("694 587 299 211 642 649 497 607 218 671 10 186 269 695 192 278 120 59 582 388 349 362 229 302 146 202 506 239 "
          "260 263 24 25 281 288 539 569 477 359").split()


def scores(base):
    X = pd.read_csv(PROCESSED / "ultrabert-jev_0.csv", index_col="call").loc[base.call]
    return hors_pli(NOMBRES, X.values, base.y.values, base.groupe.values).mean(0)


def cases(y, s):
    return np.select([(y == 1) & (s >= SEUIL), (y == 1), (s >= SEUIL)], ["décès repéré", "décès manqué", "fausse alerte"], "vrai négatif")


if __name__ == "__main__" and sys.argv[1:] == ["tirer"]:
    sys.stdout.reconfigure(encoding="utf-8")
    f = DOSSIER / "echantillon.csv"
    assert not f.exists(), f"{f} existe déjà"
    base = charger()
    base["score"] = scores(base)
    base["case"] = cases(base.y.values, base.score.values)
    ok = base[(base.n_mots <= MAX_MOTS) & ~base.call.isin([f"call_{k}" for k in CONNUS])].drop_duplicates("groupe")
    e = pd.concat([d.sample(PAR_CASE, random_state=0) for _, d in ok.groupby("case")]).sample(frac=1, random_state=1)
    e = e.assign(poids=e.case.map(base.case.value_counts()) / PAR_CASE)
    e[["call", "case", "score", "y", "poids"]].to_csv(f, index=False, encoding="utf-8")
    print("Cases sur 700 appels :", base.case.value_counts().to_dict())
    print("Admissibles :", len(ok), "| tirés :", len(e), "| mots à lire :", e.n_mots.sum())

if __name__ == "__main__" and sys.argv[1:] == ["evaluer"]:
    sys.stdout.reconfigure(encoding="utf-8")
    from sklearn.metrics import roc_auc_score

    e = pd.read_csv(DOSSIER / "echantillon.csv").merge(pd.read_csv(DOSSIER / "annotations.csv", dtype=str), on="call")
    e["gravite"] = e.gravite.astype(int)
    grave = (e.gravite >= 3) | (e.deces != "non")
    e["cause"] = np.select([(e.lisible == "non") & e.case.isin(["décès manqué", "fausse alerte"]), (e.case == "décès manqué") & grave, e.case == "décès manqué", (e.case == "fausse alerte") & grave, e.case == "fausse alerte"],
                           ["illisible", "erreur du modèle", "information absente de l'appel", "appel grave, issue différente", "erreur du modèle"], "bien classé")
    print(pd.crosstab(e.case, e.cause).to_string(), "\n")
    print("Gravité par case :\n" + pd.crosstab(e.case, e.gravite).to_string(), "\n")
    err = e[e.cause != "bien classé"]
    part = err.groupby("cause").poids.sum() / err.poids.sum()
    rng = np.random.default_rng(0)
    groupes = [g.index.values for _, g in e.groupby("case")]
    tir = [np.concatenate([rng.choice(g, len(g)) for g in groupes]) for _ in range(1000)]
    for c, p in part.items():
        v = [((d.cause == c) * d.poids).sum() / ((d.cause != "bien classé") * d.poids).sum() for d in (e.loc[i] for i in tir)]
        print(f"Part des erreurs, repondérée : {c} {p:.0%} [{np.percentile(v, 2.5):.0%} ; {np.percentile(v, 97.5):.0%}]")
    lecteur = e.gravite + 0.5 * (e.deces == "suppose") + (e.deces == "oui")

    def ic_auc(y, s, w):
        v = [roc_auc_score(y[i], s[i], sample_weight=w[i]) for i in tir if len(set(y[i])) == 2]
        return "{:.2f} [{:.2f} ; {:.2f}]".format(roc_auc_score(y, s, sample_weight=w), *np.percentile(v, [2.5, 97.5]))

    y, w = e.y.values, e.poids.values
    print("\nPrédire le décès (AUC repondérée) : gravité lue", ic_auc(y, lecteur.values, w), "| modèle", ic_auc(y, e.score.values, w))

    M = {"UltraBERT-JEV": ("ultrabert-jev_0.csv", ""), "Laya anglais": ("laya_512_0.csv", "__max"), "Laya multilingue": ("laya-multilingual_1024_0.csv", "__max")}
    X = {k: pd.read_csv(PROCESSED / f, index_col="call").loc[e.call] for k, (f, _) in M.items()}
    lignes = []
    for q in e.columns[e.columns.get_loc("mort_dite"):e.columns.get_loc("non_urgent") + 1]:
        ok = (e[q] != "?").values
        v = (e[q] == "1").values[ok].astype(int)
        l = {"question": q, "oui": v.sum(), "non": len(v) - v.sum()}
        for k, (_, suf) in M.items():
            p = X[k][q + suf].values[ok]
            l[k + " AUC"] = roc_auc_score(v, p) if 0 < v.sum() < len(v) else np.nan
            l[k + " oui si oui"], l[k + " oui si non"] = (p[v == 1] > .5).mean(), (p[v == 0] > .5).mean()
        lignes.append(l)
    R = pd.DataFrame(lignes)
    R.to_csv(DOSSIER / "fiabilite_questions.csv", index=False, encoding="utf-8")
    print("\n" + R.round(2).to_string(index=False))
    print("\nGravité, corrélation de rang :", {k: round(float(pd.Series(X[k]["gravite" + s].values).corr(e.gravite, method="spearman")), 2) for k, (_, s) in M.items()})
    T = {k: X[k][[c for c in X[k] if c.startswith("type=") and c.endswith(s)]] for k, (_, s) in M.items()}
    print("Type identique :", {k: round(float((t.columns.str.replace("type=", "").str.replace("__max", "").values[t.values.argmax(1)] == e.type).mean()), 2) for k, t in T.items()})
    e.to_csv(DOSSIER / "resultats.csv", index=False, encoding="utf-8")

if __name__ == "__main__" and sys.argv[1:] == ["accord"]:
    sys.stdout.reconfigure(encoding="utf-8")
    from sklearn.metrics import cohen_kappa_score

    h = pd.read_csv(DOSSIER / "annotations_2.csv", dtype=str, keep_default_na=False).set_index("call")
    c = pd.read_csv(DOSSIER / "annotations.csv", dtype=str).set_index("call").loc[h.index]
    for f in h.columns:
        ok = h[f] != ""
        print(f"{f:16s} {ok.sum():2d} appels, même réponse {(h[f] == c[f])[ok].mean():.0%}")
    ok = h.gravite != ""
    print("Gravité, kappa pondéré :", round(cohen_kappa_score(h.gravite[ok].astype(int), c.gravite[ok].astype(int), weights="quadratic"), 2))
    print("Grave (3 ou 4), même avis :", f"{((h.gravite >= '3') == (c.gravite >= '3'))[ok].mean():.0%}")
