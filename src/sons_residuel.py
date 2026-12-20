"""Le son ajoute-t-il quelque chose au texte ? Modèle résiduel : score final = log-cote du texte (fixe) + correction audio.

La correction est une régression logistique pénalisée (L2) sur des signaux sonores qui ne viennent pas du texte
(data/processed/sons.npz, voir src/sons.py). Le log-cote du modèle texte hors pli est un décalage fixe : la
correction n'apprend que ce que le texte rate. La pénalité est choisie par validation croisée interne (par événements)
dans l'entraînement de chaque pli ; « pas de correction » est l'un des choix possibles.

    python src/sons_residuel.py      ->  data/processed/sons_residuel.npz, et le tableau à l'écran

Limite connue : le score texte d'un appel d'entraînement vient d'un modèle qui a vu le pli de test (empilement
classique) ; l'effet sur le test est indirect et faible.
"""
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from commun import PROCESSED, auc, auc_intra, charger, plis, tirages  # noqa: E402
from comparer import NOMBRES, hors_pli, ic, logit  # noqa: E402

AUDIOSET = ["Gunshot, gunfire", "Screaming", "Crying, sobbing", "Gasp", "Breathing", "Wheeze", "Snoring", "Groan",
            "Whimper", "Cough", "Shout", "Yell", "Siren", "Silence", "Speech", "Music", "Television", "Dog", "Baby cry, infant cry"]
LAMBDAS = [np.inf, 3000, 1000, 300, 100, 30, 10, 3]
HORIZONS = {30: 100, 60: 100, 90: 200}  # secondes d'audio -> nombre de mots du texte comparé (comme pour Whisper-Jev)


def familles(Z, h):
    """Signaux par appel sur les h premières secondes. Renvoie {famille: (X, noms)}."""
    k = sum(1 for s in range(0, 81, 2) if s + 10 <= h)  # fenêtres entièrement dans l'horizon
    lab = list(Z["labels"])
    A = Z["ast"][:, :k].astype(np.float32)
    idx = [lab.index(c) for c in AUDIOSET]
    la = logit(A[:, :, idx])
    ast = np.concatenate([la.max(1), la.mean(1)], 1)
    n_ast = [f"AST max {c}" for c in AUDIOSET] + [f"AST moy {c}" for c in AUDIOSET]

    C = Z["clap"][:, :k].astype(np.float32) @ Z["textes"].T  # (n, k, questions) cosinus
    clap = np.concatenate([C.max(1), C.mean(1)], 1)
    n_clap = [f"CLAP max {q}" for q in Z["questions"]] + [f"CLAP moy {q}" for q in Z["questions"]]

    F = h * 20
    rms, voix, f0 = Z["rms"][:, :F], Z["voix"][:, :F].astype(np.float32), Z["f0"][:, :F].astype(np.float32)
    db = 20 * np.log10(rms + 1e-5)
    dur = np.minimum(Z["duree"], h) * 20  # trames réelles
    P = []
    for i in range(len(rms)):
        n = max(int(dur[i]), 1)
        d, f = db[i, :n], f0[i, :n]
        v = np.isfinite(f)  # trame voisée selon pYIN (la probabilité brute reste basse sur le téléphone)
        pauses, run = [], 0
        for b in ~v:
            run = run + 1 if b else (pauses.append(run) or 0)
        pauses.append(run)
        pauses = np.array(pauses) / 20
        t = n // 3
        fv = f[np.isfinite(f)]
        P.append([v.mean(), pauses.max(), (pauses > 3).sum() / (n / 20) * 60, d.std(), np.percentile(d, 95) - np.percentile(d, 5),
                  np.log(np.median(fv)) if len(fv) > 20 else np.nan, np.subtract(*np.percentile(np.log(fv), [75, 25])) if len(fv) > 20 else np.nan,
                  v[-t:].mean() - v[:t].mean() if t else 0.0, d[-t:].mean() - d[:t].mean() if t else 0.0])
    pros = np.array(P, dtype=np.float32)
    n_pros = ["part de voix", "plus longue pause (s)", "pauses > 3 s par minute", "écart-type énergie (dB)", "dynamique 5-95 % (dB)",
              "hauteur médiane (log)", "étendue de hauteur (log)", "voix fin - début", "énergie fin - début (dB)"]
    tout = np.concatenate([ast, clap, pros], 1)
    return {"AST (AudioSet)": (ast, n_ast), "CLAP (questions)": (clap, n_clap), "voix et pauses": (pros, n_pros),
            "tous les signaux": (tout, n_ast + n_clap + n_pros)}


def preparer(X, tr):
    """Imputation par la moyenne et standardisation, apprises sur l'entraînement."""
    m = np.nanmean(X[tr], 0)
    X = np.where(np.isfinite(X), X, m)
    s = X[tr].std(0) + 1e-6
    return (X - X[tr].mean(0)) / s


def ajuster(X, y, off, lam):
    """Logistique avec décalage : P(y=1) = sigmoïde(off + b + X w), pénalité lam/2 |w|^2 (b libre)."""
    d = X.shape[1]

    def f(p):
        z = off + p[0] + X @ p[1:]
        e = np.logaddexp(0, z) - y * z
        g = 1 / (1 + np.exp(-z)) - y
        return e.sum() + lam / 2 * p[1:] @ p[1:], np.concatenate([[g.sum()], X.T @ g + lam * p[1:]])

    if np.isinf(lam):  # pas de correction : seulement le recalage b
        r = minimize(lambda b: (np.logaddexp(0, off + b[0]) - y * (off + b[0])).sum(), [0.0], method="L-BFGS-B")
        return np.concatenate([r.x, np.zeros(d)])
    return minimize(f, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": 2000}).x


def choisir(X, y, off, g):
    """Pénalité par validation interne groupée (déviance)."""
    dev = np.zeros(len(LAMBDAS))
    for itr, ite in StratifiedGroupKFold(4, shuffle=True, random_state=0).split(X, y, g):
        for j, lam in enumerate(LAMBDAS):
            p = ajuster(X[itr], y[itr], off[itr], lam)
            z = off[ite] + p[0] + X[ite] @ p[1:]
            dev[j] += (np.logaddexp(0, z) - y[ite] * z).sum()
    return LAMBDAS[int(np.argmin(dev))]


def un_pli(X, y, off, g, tr, te):
    Xs = preparer(X, tr)
    lam = choisir(Xs[tr], y[tr], off[tr], g[tr])
    p = ajuster(Xs[tr], y[tr], off[tr], lam)
    return te, Xs[te] @ p[1:], lam  # sans la constante b : un décalage propre à chaque pli changerait l'ordre entre plis


def residuel(X, y, T, g):
    """T : log-cote du texte hors pli, une ligne par répétition. Renvoie la correction hors pli et les pénalités choisies."""
    taches = plis(y, g)
    res = Parallel(n_jobs=3)(delayed(un_pli)(X, y, T[r], g, tr, te) for r, tr, te in taches)
    corr, lams = np.zeros_like(T), []
    for (r, _, _), (te, c, lam) in zip(taches, res):
        corr[r, te] = c
        lams.append(lam)
    return corr, lams


if __name__ == "__main__":
    b = charger()
    y, g, types = b.y.values, b.groupe.values, b.type.values
    tir = tirages(g)
    Z = dict(np.load(PROCESSED / "sons.npz"))
    pos = {c: i for i, c in enumerate(Z["appels"])}
    ok = np.array([c in pos for c in b.call])
    j = np.array([pos.get(c, 0) for c in b.call])
    for k in ("ast", "clap", "rms", "voix", "f0", "duree"):
        Z[k] = Z[k][j]
    print("appels sans audio :", list(b.call[~ok]))
    texte = {n: hors_pli(NOMBRES, np.load(PROCESSED / f"bert_{n}.npy"), y, g) for n in set(HORIZONS.values())}
    out = {}
    for h, n in HORIZONS.items():
        T = logit(texte[n])
        base = ic(lambda i: auc(y[i], T[:, i]), tir)
        print(f"\n=== {h} s d'audio, texte BERT {n} mots : AUC {base[0]:.3f} [{base[1]:.3f}, {base[2]:.3f}]")
        for nom, (X, noms) in familles(Z, h).items():
            X = np.where(ok[:, None], X, np.nan)
            seul = hors_pli(NOMBRES, preparer(X, np.arange(len(y))), y, g)
            corr, lams = residuel(X, y, T, g)
            S = T + corr
            gain = ic(lambda i: auc(y[i], S[:, i]) - auc(y[i], T[:, i]), tir)
            print(f"{nom:20s} seul {auc(y, seul):.3f} | texte + correction {auc(y, S):.3f} gain {gain[0]:+.3f} "
                  f"[{gain[1]:+.3f}, {gain[2]:+.3f}] | intra {auc_intra(y, S, types) - auc_intra(y, T, types):+.3f} "
                  f"| pas de correction choisie dans {sum(np.isinf(l) for l in lams)}/25 plis", flush=True)
            out[f"{h}|{nom}|seul"], out[f"{h}|{nom}|correction"] = seul, corr
            if nom == "tous les signaux":
                r = y - 1 / (1 + np.exp(-T.mean(0)))  # ce que le texte rate
                Xc = np.where(np.isfinite(X), X, np.nanmean(X, 0))
                rho = np.array([spearmanr(Xc[ok, k], r[ok])[0] for k in range(X.shape[1])])
                for k in np.argsort(-np.abs(rho))[:12]:
                    c = ic(lambda i: spearmanr(Xc[i][ok[i], k], r[i][ok[i]])[0], tir[:200])
                    print(f"   rho avec le résidu du texte {rho[k]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]  {noms[k]}")
                out[f"{h}|rho_residu"], out["noms"] = rho, np.array(noms, dtype=str)
        out[f"{h}|texte"] = T
    np.savez_compressed(PROCESSED / "sons_residuel.npz", **out, appels=np.array(b.call, dtype=str))
    print("écrit sons_residuel.npz")
