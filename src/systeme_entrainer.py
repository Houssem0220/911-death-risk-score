"""Entraîne et enregistre le modèle utilisé par score_appel.py (dossier modele/).

    python src/systeme_entrainer.py vecteurs     GPU : harrier et JEV16 aux longueurs qui manquent (400, 800, 1600 mots)
    python src/systeme_entrainer.py entrainer    CPU : évaluation hors pli, choix, modèle final -> modele/

Entrées : transcription fournie ; vecteurs et réponses déjà calculés dans data/processed (appel complet, 100 et 200 mots,
débuts d'appel). En option, pour mesurer le système réel, les mêmes signaux sur nos transcriptions du son
(data/processed/systeme/sources/<transcription>/ : harrier.npz, jev_m100.json, jev_m200.json, jev_complet.json, textes.json).

Règles fixées avant de voir un résultat :
- Deux familles de signaux (harrier 0.6B lu par blocs de 256 mots, 16 questions d'UltraBERT-JEV), une tête logistique pour
  chacune ; score = somme des log-cotes, comme dans le projet. Mode léger : harrier seul.
- Une tête « unique », apprise sur des débuts de 40, 100, 200 et 400 mots et sur l'appel complet, est gardée partout où son
  AUC ne perd pas plus de 0,01 sur les têtes propres à chaque lecture. Résultat : oui à 100 et 200 mots, non sur l'appel
  complet (0,805 contre 0,822). D'où deux régimes :
    cours  appel non terminé : la tête unique ;
    fin    appel terminé : la tête du rapport, apprise sur les appels complets seulement.
- Mêmes 25 plis groupés par événement que tout le projet. La force de la pénalité est choisie dans le pli d'entraînement.
- Calibration de Platt sur les prédictions hors pli ; pour la mesurer, elle est apprise sans le pli noté. Régime fin : une
  seule. Régime cours : une par longueur (40, 100, 200, 400 mots, au-delà ; interpolée entre deux) si, sur l'appel complet,
  son AUC ne perd pas plus de 0,01 et son Brier n'est pas plus élevé que celui d'une calibration unique.
- Appels du jeu : pour chacun, un modèle appris sans son événement (5 modèles, plis de la répétition 0).
- Seuil de chaque fait : dépassé par 10 % des appels annotés « non » (data/annotations, 64 appels, pondérés).
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    if "entrainer" in sys.argv:
        os.environ.setdefault(v, "1")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from commun import PROCESSED, RACINE, auc, charger, plis, tirages  # noqa: E402
from comparer import ic, logit  # noqa: E402

sys.path.insert(0, str(RACINE))
import score_appel as A  # noqa: E402  (mêmes fonctions à l'apprentissage et au score)

S = PROCESSED / "systeme"
MODELE = RACINE / "modele"
REPERES = (40, 100, 200, 400)
SUITE = (800, 1600)  # évaluées, jamais apprises : la tête doit tenir au-delà de 400 mots avant la fin de l'appel
BLOC = 256
TOLERANCE = 0.01
CS = {"harrier": np.logspace(-6, 0, 9), "jev": np.logspace(-4, 1, 8)}  # grilles de VECTEURS et NOMBRES
SOURCES = ("large-v3-exact", "large-v3-turbo", "small", "base")


def journal(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# GPU

# ---------------------------------------------------------------------------------------------------------------------

def vecteurs():
    """{k}_appel, {k}_harrier, {k}_jev pour k = 400, 800, 1600 mots (harrier par blocs, comme score_appel.py)."""
    import torch

    b = charger()
    mots = [t.split() for t in b.text]
    lots = {400: [i for i, m in enumerate(mots) if len(m) > BLOC], **{k: [i for i, m in enumerate(mots) if len(m) > k] for k in SUITE}}
    textes = {k: [" ".join(mots[i][:k]) for i in l] for k, l in lots.items()}
    out = {}
    h = A.Harrier("cuda")
    for k, l in lots.items():
        out[f"{k}_appel"], out[f"{k}_harrier"] = np.array(l), h.vecteurs(textes[k])
        journal("harrier", k, out[f"{k}_harrier"].shape)
    del h
    torch.cuda.empty_cache()
    j = A.Jev("cuda")
    for k in SUITE:  # 400 mots : déjà dans evolution_jev.npz
        out[f"{k}_jev"] = j.reponses(textes[k])
        journal("jev", k, out[f"{k}_jev"].shape)
    out["colonnes"] = np.array(j.colonnes)
    S.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(S / "vecteurs.npz", **out)


# ---------------------------------------------------------------------------------------------------------------------
# Données : une ligne par (appel, longueur lue)

# ---------------------------------------------------------------------------------------------------------------------

def lignes(b):
    """X harrier, X jev, appel, repere (40 ... 1600, ou 0 pour l'appel complet), colonnes de JEV16."""
    import pandas as pd

    n = b.n_mots.values
    J0 = pd.read_csv(PROCESSED / "ultrabert-jev_0.csv", index_col="call").loc[b.call]
    colonnes = list(J0.columns)
    e = np.load(PROCESSED / "emb_harrier-oss-v1-0.6b.npz")
    assert (e["call"] == b.call.values).all()
    V = dict(np.load(S / "vecteurs.npz"))
    H, J, a, rep = [e["blocs"]], [J0.values], [np.arange(len(b))], [np.zeros(len(b), int)]
    eh, ej = (dict(np.load(PROCESSED / f"evolution_{m}.npz", allow_pickle=True)) for m in ("harrier", "jev"))
    assert sorted(map(str, ej["noms"])) == sorted(colonnes), "colonnes de evolution_jev.npz"
    ordre = [list(map(str, ej["noms"])).index(c) for c in colonnes]
    for x in (eh, ej):
        x["ligne"] = {(int(i), int(m)): k for k, (i, m, p) in enumerate(zip(x["appel"], x["mots"], x["phrase"])) if str(p) in ("", "None", "nan")}
    for k in REPERES:
        i = np.where(n > k)[0]
        i = np.array([c for c in i if (c, k) in ej["ligne"] and (c, k) in eh["ligne"]])
        h = eh["V"][[eh["ligne"][c, k] for c in i]].astype(np.float32)
        if k == 400:  # deux blocs, et non un seul vecteur
            pos = {c: q for q, c in enumerate(V["400_appel"])}
            h = V["400_harrier"][[pos[c] for c in i]]
        H.append(h)
        J.append(ej["V"][[ej["ligne"][c, k] for c in i]][:, ordre])
        a.append(i)
        rep.append(np.full(len(i), k))
    ov = [list(V["colonnes"]).index(c) for c in colonnes]
    for k in SUITE:
        H.append(V[f"{k}_harrier"])
        J.append(V[f"{k}_jev"][:, ov])
        a.append(V[f"{k}_appel"])
        rep.append(np.full(len(a[-1]), k))
    return {"harrier": np.concatenate(H).astype(np.float64), "jev": np.concatenate(J).astype(np.float64)}, np.concatenate(a), np.concatenate(rep), colonnes


def sources(b, colonnes):
    """{(transcription, lecture): {harrier, jev}} : nos transcriptions du son, lues comme la transcription fournie."""
    out = {}
    for s in SOURCES:
        d = S / "sources" / s
        if not (d / "harrier.npz").exists():
            continue
        h = dict(np.load(d / "harrier.npz"))
        assert list(h["call"]) == list(b.call)
        for lec in ("m100", "m200", "complet"):
            j = json.loads((d / f"jev_{lec}.json").read_text())
            l = dict(zip(j["call"], j["lignes"]))
            out[s, lec] = {"harrier": h[lec].astype(np.float64), "jev": np.array([[l[c][k] for k in colonnes] for c in b.call])}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Têtes

# ---------------------------------------------------------------------------------------------------------------------

def apprendre(X, y, g, tete):
    """(w, b) dans l'espace d'origine : log-cote = X @ w + b. g = None : réglages exacts de VECTEURS et NOMBRES."""
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    sc, cv = StandardScaler().fit(X), 5 if g is None else list(GroupKFold(5).split(X, y, g))
    m = LogisticRegressionCV(Cs=CS[tete], cv=cv, scoring="roc_auc", max_iter=5000).fit(sc.transform(X), y)
    w = m.coef_[0] / sc.scale_
    return w, float(m.intercept_[0] - sc.mean_ @ w), float(m.C_[0])


def platt(s, y):
    from sklearn.linear_model import LogisticRegression

    m = LogisticRegression(C=1e6, max_iter=1000).fit(np.asarray(s)[:, None], y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def ece(y, p, k=10):
    o = np.array_split(np.argsort(p), k)
    return float(sum(len(i) * abs(y[i].mean() - p[i].mean()) for i in o) / len(y))


def seuils_faits(colonnes):
    """Seuil par question : quantile pondéré à 90 % des réponses sur les appels annotés « non ». Et l'accord entre le
    type le plus probable et le type annoté."""
    import pandas as pd

    r = pd.read_csv(RACINE / "data" / "annotations" / "resultats.csv", dtype=str)
    J = pd.read_csv(PROCESSED / "ultrabert-jev_0.csv", index_col="call").loc[r.call]
    out, poids = {}, r.poids.astype(float).values
    for q in (c for c in colonnes if c in A.FAITS):
        p, v = J[q].values, r[q].values
        non, oui = v == "0", v == "1"
        o = np.argsort(p[non])
        cum = np.cumsum(poids[non][o]) / poids[non].sum()
        s = float(p[non][o][min(np.searchsorted(cum, 0.90), non.sum() - 1)])
        out[q] = {"seuil": s, "annotes_oui": int(oui.sum()), "annotes_non": int(non.sum()),
                  "faux_oui_a_0.5": float(np.average(p[non] >= 0.5, weights=poids[non])),
                  "faux_oui": float(np.average(p[non] > s, weights=poids[non])),
                  "oui_retrouves": float(np.average(p[oui] > s, weights=poids[oui]))}
    montre = {q: J[q].values > f["seuil"] for q, f in out.items()}
    vrais, faux = (sum((poids * (montre[q] & (r[q].values == v))).sum() for q in out) for v in ("1", "0"))
    T = [c for c in colonnes if c.startswith("type=")]
    m = r.type.isin([c[5:] for c in T]).values
    juste = np.array([c[5:] for c in T])[J[T].values.argmax(1)] == r.type.values
    return out, {"accord": float(np.average(juste[m], weights=poids[m])), "annotes": int(m.sum())}, float(faux / (vrais + faux))


def entrainer():
    from joblib import Parallel, delayed

    t0 = time.time()
    b = charger()
    y, g = b.y.values, b.groupe.values
    X, a, rep, colonnes = lignes(b)
    src = sources(b, colonnes)
    P, tir = plis(y, g), tirages(g)
    appris = np.isin(rep, (0, *REPERES))
    journal("lignes :", {int(k): int((rep == k).sum()) for k in np.unique(rep)}, "; sources :", sorted({s for s, _ in src}))

    # 1. évaluation hors pli de la tête unique
    def un(tete, tr, te):
        i = np.where(appris & np.isin(a, tr))[0]
        w, c, C = apprendre(X[tete][i], y[a[i]], g[a[i]], tete)
        k = np.where(np.isin(a, te))[0]
        return k, A.log_cote(X[tete][k], w, c), {cle: A.log_cote(d[tete][te], w, c) for cle, d in src.items()}, C, (w, c)

    taches = [(t, r, tr, te) for t in CS for r, tr, te in P]
    res = Parallel(n_jobs=int(os.environ.get("N_JOBS", 4)), max_nbytes=None)(delayed(un)(t, tr, te) for t, _, tr, te in taches)
    Z = {t: np.full((5, len(a)), np.nan) for t in CS}
    ZS = {(cle, t): np.zeros((5, len(b))) for cle in src for t in CS}
    sans = {t: [] for t in CS}
    for (t, r, tr, te), (k, z, zs, C, tetew) in zip(taches, res):
        Z[t][r, k] = z
        for cle, v in zs.items():
            ZS[cle, t][r, te] = v
        if r == 0:
            sans[t].append((te, tetew))
    assert all(np.isfinite(z).all() for z in Z.values())
    journal(f"hors pli : {time.time() - t0:.0f} s ; pénalités :", {t: sorted({round(q[3], 6) for (tt, *_), q in zip(taches, res) if tt == t}) for t in CS})

    # scores par lecture : au repère k, un appel plus court que k compte avec son texte complet
    modes = {"complet": Z["harrier"] + Z["jev"], "leger": Z["harrier"]}
    modesS = {"complet": {c: ZS[c, "harrier"] + ZS[c, "jev"] for c in src}, "leger": {c: ZS[c, "harrier"] for c in src}}
    ligne = {(int(i), int(k)): q for q, (i, k) in enumerate(zip(a, rep))}
    au_repere = {k: np.array([ligne.get((i, k), ligne[i, 0]) for i in range(len(b))]) for k in (*REPERES, *SUITE, 0)}

    ref_np = dict(np.load(PROCESSED / "selection_predictions.npz"))
    def reference(n, mode):
        def un_(nom):
            s = np.zeros((5, len(b)))
            for k, (r, _, te) in enumerate(P):
                s[r, te] = ref_np[f"{n}|{nom}|{k}|externe"]
            return logit(s)
        h = un_("harrier 0.6B" if n else "harrier 0.6B, blocs")
        return h if mode == "leger" else h + un_("UltraBERT-JEV, 16 signaux")

    L, tab, perte = [], {}, {}
    for mode, z in modes.items():
        L.append(f"=== mode {mode}, transcription fournie, tête unique (hors pli)")
        for k in (*REPERES, *SUITE, 0):
            s = z[:, au_repere[k]]
            v = ic(lambda i: auc(y[i], s[:, i]), tir)
            tab[f"{mode}|{k}"] = [round(q, 4) for q in v]
            l = f"  {k or 'complet':>8} : AUC {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
            if k in SUITE:
                m = b.n_mots.values > k
                l += f"   (dont {m.sum()} appels encore en cours : {auc(y[m], s[:, m]):.3f})"
            if k in (100, 200, 0):
                r0 = reference(k, mode)
                d = ic(lambda i: auc(y[i], s[:, i]) - auc(y[i], r0[:, i]), tir)
                l += f"   tête propre à cette lecture {auc(y, r0):.3f}, écart {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"
                perte[mode, k] = -d[0]
            L.append(l)
        for (s_, lec), v_ in modesS[mode].items():
            v = ic(lambda i: auc(y[i], v_[:, i]), tir)
            tab[f"{mode}|{s_}|{lec}"] = [round(q, 4) for q in v]
            L.append(f"  système réel, son transcrit par {s_}, {lec} : AUC {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]")
    L.append(f"règle (perte d'au plus {TOLERANCE}) : " + ", ".join(f"{m} {k or 'complet'} {'oui' if p <= TOLERANCE else 'NON'}" for (m, k), p in perte.items()))
    assert all(p <= TOLERANCE for (_, k), p in perte.items() if k), "la tête unique ne convient pas pendant l'appel"

    # 1 bis. tête du rapport, pour l'appel terminé
    plein = np.where(rep == 0)[0]
    assert (a[plein] == np.arange(len(b))).all()

    def un_fin(tete, tr, te):
        w, c, _ = apprendre(X[tete][plein[tr]], y[tr], None, tete)
        return A.log_cote(X[tete][plein[te]], w, c), {s_: A.log_cote(d[tete][te], w, c) for (s_, lec), d in src.items() if lec == "complet"}, (w, c)

    res = Parallel(n_jobs=int(os.environ.get("N_JOBS", 4)), max_nbytes=None)(delayed(un_fin)(t, tr, te) for t, _, tr, te in taches)
    noms = sorted({s for s, _ in src})
    ZF, ZFS, sans_fin = {t: np.zeros((5, len(b))) for t in CS}, {(s_, t): np.zeros((5, len(b))) for s_ in noms for t in CS}, {t: [] for t in CS}
    for (t, r, tr, te), (z, zs, tetew) in zip(taches, res):
        ZF[t][r, te] = z
        for s_, v in zs.items():
            ZFS[s_, t][r, te] = v
        if r == 0:
            sans_fin[t].append((te, tetew))
    somme = lambda D, mode: D["harrier"] + D["jev"] if mode == "complet" else D["harrier"]
    fin = {m: somme(ZF, m) for m in modes}
    finS = {m: {s_: somme({t: ZFS[s_, t] for t in CS}, m) for s_ in noms} for m in modes}

    # 2. calibration par longueur, apprise sans le pli noté
    ancres = np.array([*REPERES, 1000])  # 1000 : appels complets de plus de 400 mots
    n = b.n_mots.values
    def lignes_ancre(k):
        return np.where((rep == 0) & (n[a] > 400))[0] if k == 1000 else np.where(rep == k)[0]

    Q = {k: lignes_ancre(k) for k in ancres}

    def tables(z, garde):
        """(une ligne a, b par ancre ; la même calibration partout), apprises sur les appels « garde »."""
        q = {k: Q[k][np.isin(a[Q[k]], garde)] for k in ancres}
        t = np.array([platt(z[..., q[k]].ravel(), np.tile(y[a[q[k]]], z.shape[0] if z.ndim == 2 else 1)) for k in ancres])
        tout = np.concatenate(list(q.values()))
        u = platt(z[..., tout].ravel(), np.tile(y[a[tout]], z.shape[0] if z.ndim == 2 else 1))
        return t, np.tile(u, (len(ancres), 1))

    brier = lambda yy, p: float(np.mean((p - yy) ** 2))
    cal_ = lambda yy, p: f"Brier {brier(yy, p):.3f}, ECE {np.mean([ece(yy, p[r]) for r in range(5)]):.3f}"
    mots_src, table, table_fin = {}, {}, {}
    for s_ in noms:
        tx = json.loads((S / "sources" / s_ / "textes.json").read_text(encoding="utf-8"))["complet"]
        mots_src[s_] = (np.array([len(t.split()) for t in tx]), tx)
    for mode, z in modes.items():
        P_ = {m: np.zeros((5, len(b))) for m in ("par longueur", "unique")}
        PA = {(k, m): np.zeros((5, len(Q[k]))) for k in ancres for m in P_}
        pf, pfs = np.zeros((5, len(b))), {s_: np.zeros((5, len(b))) for s_ in noms}
        for r, tr, te in P:
            for m, t in zip(P_, tables(z[r], tr)):
                P_[m][r, te] = A.calibrer(z[r, plein[te]], n[te], t, ancres)
                for k in ancres:
                    f = np.isin(a[Q[k]], te)
                    PA[k, m][r, f] = A.calibrer(z[r, Q[k][f]], n[a[Q[k][f]]] if k == 1000 else np.full(f.sum(), k), t, ancres)
            A_, B_ = platt(fin[mode][r, tr], y[tr])
            pf[r, te] = A.sigmoide(A_ * fin[mode][r, te] + B_)
            for s_ in noms:
                pfs[s_][r, te] = A.sigmoide(A_ * finS[mode][s_][r, te] + B_)
        L.append(f"=== pendant l'appel, mode {mode} : calibration de la tête unique")
        for m in P_:
            L.append(f"  appel complet, calibration {m} : AUC {auc(y, P_[m]):.3f} (sans : {auc(y, z[:, plein]):.3f}), {cal_(y, P_[m])}")
        for k in ancres:
            yy = y[a[Q[k]]]
            L.append(f"    {'> 400' if k == 1000 else k:>6} mots ({len(yy)} appels, {yy.mean():.0%} de décès) : sans {cal_(yy, A.sigmoide(z[:, Q[k]]))} ; "
                     + " ; ".join(f"{m} {cal_(yy, PA[k, m])}" for m in P_))
        garde = "par longueur" if auc(y, P_["par longueur"]) >= auc(y, z[:, plein]) - TOLERANCE and brier(y, P_["par longueur"]) <= brier(y, P_["unique"]) else "unique"
        L.append(f"  règle : calibration {garde}")
        table[mode] = tables(z, np.arange(len(b)))[0 if garde == "par longueur" else 1]

        r0 = reference(0, mode)
        L.append(f"=== appel terminé, mode {mode} : tête du rapport")
        L.append(f"  log-cotes sans calibration : AUC {auc(y, fin[mode]):.3f}, publié {auc(y, r0):.3f}, plus grand écart entre log-cotes {np.abs(fin[mode] - r0).max():.4f}")
        assert abs(auc(y, fin[mode]) - auc(y, r0)) < 0.001
        for nom, p in {"transcription fournie": pf, **{f"son transcrit par {s_}": pfs[s_] for s_ in noms}}.items():
            v = ic(lambda i: auc(y[i], p[:, i]), tir)
            tab[f"{mode}|fin|{nom}"] = [round(q, 4) for q in v]
            L.append(f"  SCORE FINAL, {nom} : AUC {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}], {cal_(y, p)}")
        table_fin[mode] = np.tile(platt(fin[mode].ravel(), np.tile(y, 5)), (len(ancres), 1))

    # 3. reconnaissance des appels du jeu
    E = [A.empreintes(t) for t in b.text]
    toutes, qui = np.concatenate(E), np.concatenate([np.full(len(e), k, np.uint16) for k, e in enumerate(E)])
    def reconnus(textes, autre):
        """autre : on retire l'événement de l'appel, pour compter les fausses reconnaissances."""
        ok_, faux = 0, 0
        for k, t in enumerate(textes):
            e = A.empreintes(t)
            m = g[qui] != g[k] if autre else slice(None)
            r = A.reconnaitre(e, toutes[m], qui[m], len(b))[0]
            ok_ += r is not None and g[r] == g[k]
            faux += r is not None and g[r] != g[k]
        return ok_, faux
    L.append("=== reconnaissance des appels du jeu (même événement ; autre événement)")
    L.append(f"  transcription fournie : {reconnus(b.text, False)} sur {len(b)} ; si l'appel n'était pas dans le jeu : {reconnus(b.text, True)[1]} fausses")
    for s_, (_, tx) in mots_src.items():
        L.append(f"  son transcrit par {s_} : {reconnus(tx, False)} sur {len(b)}")

    S.mkdir(parents=True, exist_ok=True)
    (S / "resultats.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L), flush=True)

    # 4. modèles enregistrés : indice 0, appris sur les 700 appels ; 1 à 5, appris sans l'événement de l'appel
    F, pli = {}, np.zeros(len(b), int)
    for t in CS:
        i = np.where(appris)[0]
        w, c, C = apprendre(X[t][i], y[a[i]], g[a[i]], t)
        wf, cf, Cf = apprendre(X[t][plein], y, None, t)
        journal(f"modèle final {t} : C = {C:g} (pendant l'appel), {Cf:g} (appel terminé)")
        for regime, tout, autres in (("cours", (w, c), sans[t]), ("fin", (wf, cf), sans_fin[t])):
            F[f"{regime}_{t}_w"] = np.stack([tout[0], *(w_ for _, (w_, _) in autres)]).astype(np.float64)
            F[f"{regime}_{t}_b"] = np.array([tout[1], *(c_ for _, (_, c_) in autres)])
        for q, (te, _) in enumerate(sans_fin[t]):
            assert (te == sans[t][q][0]).all()
            pli[te] = q + 1
    assert (pli > 0).all()
    for mode in modes:
        F[f"cours_platt_{mode}"], F[f"fin_platt_{mode}"] = table[mode], table_fin[mode]
        F[f"ref_{mode}"] = np.sort(A.calibrer(fin[mode].mean(0), n, table_fin[mode], ancres)).astype(np.float32)
    F["empreintes"], F["empreintes_appel"], F["pli"], F["ancres"] = toutes, qui, pli.astype(np.uint8), ancres
    MODELE.mkdir(exist_ok=True)
    np.savez_compressed(MODELE / "modele.npz", **F)
    faits, types, part_faux = seuils_faits(colonnes)
    infos = {"appris_sur": f"{len(b)} appels, {len(np.unique(g))} événements, transcription fournie", "part_deces": float(y.mean()),
             "colonnes_jev": colonnes, "appels": list(b.call), "auc": tab, "faits": faits, "faits_faux": part_faux, "type": types,
             "sha256_modele": hashlib.sha256((MODELE / "modele.npz").read_bytes()).hexdigest(), "date": time.strftime("%Y-%m-%d")}
    (MODELE / "infos.json").write_text(json.dumps(infos, ensure_ascii=False, indent=1), encoding="utf-8")
    for q, f in faits.items():
        journal(f"{q:<20} seuil {f['seuil']:.3f} ; faux oui {f['faux_oui_a_0.5']:.0%} (à 0,5) -> {f['faux_oui']:.0%} ; oui retrouvés "
                f"{f['oui_retrouves']:.0%} ({f['annotes_oui']} oui, {f['annotes_non']} non)")
    journal("type le plus probable :", types)
    journal(f"écrit modele/ ({(MODELE / 'modele.npz').stat().st_size / 1e6:.1f} Mo), {time.time() - t0:.0f} s")

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"vecteurs": vecteurs, "entrainer": entrainer}[sys.argv[1]]()
