"""Guider la décision par le son là où le texte n'a plus d'influence (pistes 2 et 3 du brainstorming).

À chaque instant T de l'appel, seulement avec ce qui a été entendu jusqu'à T :
  - le score du modèle texte sur les mots déjà prononcés (courbes hors pli, data/processed/evolution_scores.npz) ;
  - des signaux sonores fixés à l'avance, tirés des « trous » (pas de voix, ou texte non fiable) ; voix = Silero VAD
    (seuil 0.15) ou passage transcrit de façon fiable par Whisper :
      part_trous, chute_voix, sans_reponse, detresse_trous, detresse_max, boucles, silence_long.
Score guidé = log-cote du texte (fixe) + correction sonore (régression pénalisée, apprise hors pli sur des instantanés
à 1, 2, 3, 5, 8 et 12 min ; « pas de correction » est un choix possible).

Mesures : AUC du texte seul et du texte guidé à chaque instant (appels encore en cours), IC par tirage d'événements ;
et délai d'alerte sur les décès, au même taux de fausses alertes sur les survivants.

    python src/guidage.py      (après src/complets.py et src/cas_texte.py --tous)
"""
import difflib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from commun import PROCESSED, auc, charger, plis, tirages  # noqa: E402
from sons_residuel import ajuster, choisir  # noqa: E402
from trous import DETRESSE  # noqa: E402

COMPLETS = PROCESSED / "complets"
VAD = "0.15"  # Silero sous-estime fortement la parole sur ces lignes (call_150 : 2 002 mots, 0 s de parole à 0.5)
GRILLE = np.arange(30, 1801, 30)  # instants évalués (s)
INSTANTANES = [60, 120, 180, 300, 480, 720]  # instants d'apprentissage de la correction
NOMS = ["part_trous", "chute_voix", "sans_reponse", "detresse_trous", "detresse_max", "boucles", "silence_long"]
MODELES = {"bert": "BERT simple", "jev": "UltraBERT-JEV", "harrier": "Harrier 0.6B"}
norm = lambda w: re.sub(r"[^a-z0-9']", "", w.lower())


def instants_des_mots(texte, mots_w, duree):
    """Instant (fin) de chaque mot de la transcription du jeu, par alignement sur la retranscription horodatée."""
    A, B = [norm(w) for w in texte.split()], [norm(m[2]) for m in mots_w]
    t = np.full(len(A), np.nan)
    for blk in difflib.SequenceMatcher(None, A, B, autojunk=False).get_matching_blocks():
        for i in range(blk.size):
            t[blk.a + i] = mots_w[blk.b + i][1]
    i = np.arange(len(A))
    ok = np.isfinite(t)
    return np.interp(i, i[ok], t[ok]) if ok.sum() >= 2 else np.linspace(0, duree, len(A)), ok.mean()


def douteux(segs):
    rep = Counter(s["text"].strip().lower() for s in segs)
    return np.array([s["no_speech_prob"] > 0.5 or s["avg_logprob"] < -1 or not s["text"].strip(" .")
                     or (rep[s["text"].strip().lower()] >= 4 and len(s["text"].split()) <= 3) for s in segs], bool)


def signaux(j, z, det, T):
    """Les 7 signaux à l'instant T, avec seulement ce qui précède T."""
    n = int(min(T, j["duree"])) + 1
    voix = np.zeros(n)
    for a, b in j["parole"][VAD]:
        voix[int(a):int(min(b, n - 1)) + 1] = 1
    segs = [s for s in j["segments"] if s["end"] <= T]
    dt = douteux(segs) if segs else np.zeros(0, bool)
    fiable = np.zeros(n)
    for s, d in zip(segs, dt):
        if not d:
            fiable[int(s["start"]):int(min(s["end"], n - 1)) + 1] = 1
    voix = np.maximum(voix, fiable)  # voix = Silero (seuil bas) ou passage transcrit de façon fiable par Whisper
    deb = z["debuts"]
    k = deb + 10 <= T
    if k.sum() == 0:
        return np.zeros(len(NOMS))
    v = np.array([voix[int(s):int(s) + 10].mean() for s in deb[k]])
    f = np.array([fiable[int(s):int(s) + 10].mean() for s in deb[k]])
    trou, clair = (v < 0.10) | (f < 0.05), (v >= 0.20) & (f >= 0.30)
    L = z["ast"][k][:, det].astype(np.float64)
    if clair.sum() >= 3 and trou.sum():
        zd = ((L - L[clair].mean(0)) / (L[clair].std(0) + 0.25)).mean(1)
        d_moy, d_max = zd[trou].mean(), zd[trou].max()
    else:
        d_moy = d_max = 0.0
    debut = voix[:min(60, n)].mean()
    fin = voix[max(0, n - 120):].mean()
    q = 0
    for s, d in zip(segs, dt):  # question fiable suivie de 5 s sans voix
        if not d and s["text"].strip().endswith("?") and s["end"] + 5 <= T and voix[int(s["end"] + 0.5):int(s["end"] + 5) + 1].sum() == 0:
            q += 1
    run = best = 0
    for x in trou:
        run = run + 1 if x else 0
        best = max(best, run)
    rep = Counter(s["text"].strip().lower() for s in segs)
    boucles = sum(c for t, c in rep.items() if c >= 4 and len(t.split()) <= 3)
    return np.array([trou.mean(), (fin - debut) if T >= 90 else 0.0, q, d_moy, d_max, boucles / (T / 60), best * 4.0])


def score_texte(etapes, instants, T, base):
    """Log-cote du texte à l'instant T : dernière étape (mots) déjà prononcée ; avant la première, le taux de base."""
    m, lg = etapes
    vus = instants[np.minimum(m, len(instants)) - 1] <= T
    return lg[vus][-1] if vus.any() else base


if __name__ == "__main__":
    b = charger()
    y, g, n = b.y.values, b.groupe.values, len(b)
    lab = json.load(open(PROCESSED / "ast_labels.json", encoding="utf-8"))
    det = [lab.index(d) for d in DETRESSE if d in lab]
    E = np.load(PROCESSED / "evolution_scores.npz")
    base = np.log(y.mean() / (1 - y.mean()))
    duree, X, TXT, alignes = np.zeros(n), {}, {m: {} for m in MODELES}, []
    for i, c in enumerate(b.call):
        if not (COMPLETS / f"{c}.npz").exists():
            continue
        j, z = json.load(open(COMPLETS / f"{c}.json", encoding="utf-8")), np.load(COMPLETS / f"{c}.npz")
        duree[i] = j["duree"]
        inst, part = instants_des_mots(b.text[i], j["mots"], j["duree"])
        alignes.append(part)
        for T in GRILLE[GRILLE <= duree[i] + 30]:
            X[i, T] = signaux(j, z, det, T)
            for m in MODELES:
                s = E[f"{m}|appel"] == i
                ordre = np.argsort(E[f"{m}|mots"][s])
                etapes = (E[f"{m}|mots"][s][ordre], E[f"{m}|logit"][:, s].mean(0)[ordre])
                TXT[m][i, T] = score_texte(etapes, inst, T, base)
        if i % 100 == 0:
            print(i, c, flush=True)
    print(f"appels avec son : {int((duree > 0).sum())} ; mots du jeu retrouvés dans la retranscription : {np.mean(alignes):.0%} en moyenne")
    np.savez(PROCESSED / "guidage_signaux.npz", cles=np.array(list(X)), X=np.array(list(X.values())),
             **{f"txt_{m}": np.array([TXT[m][k] for k in X]) for m in MODELES})

    # ----- correction apprise hors pli sur les instantanés -----
    cles = list(X)
    appel = np.array([k[0] for k in cles])
    temps = np.array([k[1] for k in cles])
    Xa = np.array([X[k] for k in cles])
    tir = tirages(g, B=500)
    taches = plis(y, g)
    for m, nom in MODELES.items():
        off = np.array([TXT[m][k] for k in cles])
        app = np.isin(temps, INSTANTANES)

        def un(tr, te):
            i_tr = np.where(app & np.isin(appel, tr))[0]
            mu, sd = Xa[i_tr].mean(0), Xa[i_tr].std(0) + 1e-6
            Xs = (Xa - mu) / sd
            lam = choisir(Xs[i_tr], y[appel[i_tr]], off[i_tr], g[appel[i_tr]])
            p = ajuster(Xs[i_tr], y[appel[i_tr]], off[i_tr], lam)
            i_te = np.where(np.isin(appel, te))[0]
            return i_te, Xs[i_te] @ p[1:], lam, p[1:]

        res = Parallel(n_jobs=3)(delayed(un)(tr, te) for _, tr, te in taches)
        corr = np.zeros((5, len(cles)))
        for (r, _, _), (i_te, c_, lam, w) in zip(taches, res):
            corr[r, i_te] = c_
        poids = np.mean([w for *_, w in res], 0)
        print(f"\n=== {nom} : pas de correction choisie dans {sum(np.isinf(l) for *_, l, _ in res)}/25 plis ; poids moyens (standardisés) :",
              ", ".join(f"{a} {w:+.2f}" for a, w in zip(NOMS, poids)))
        print(f"{'T':>6} {'appels':>6} {'texte':>7} {'guidé':>7}  gain [IC 95 %]")
        for T in [60, 120, 180, 300, 480, 720, 1080]:
            s = np.where(temps == T)[0]
            a = appel[s]
            if len(np.unique(y[a])) < 2 or len(s) < 40:
                continue
            t_, gd = off[s], off[s][None] + corr[:, s]
            pos = {c: k for k, c in enumerate(a)}
            tt = [np.array([pos[c] for c in t if c in pos]) for t in tir]
            gain = [auc(y[a][k], gd[:, k]) - auc(y[a][k], t_[k]) for k in tt if len(k) and len(np.unique(y[a][k])) == 2]
            print(f"{T // 60:>4}min {len(s):>6} {auc(y[a], t_):7.3f} {auc(y[a], gd):7.3f}  {np.mean(gain):+.3f} "
                  f"[{np.percentile(gain, 2.5):+.3f}, {np.percentile(gain, 97.5):+.3f}]")
        # délai d'alerte : seuil fixé pour que 20 % des survivants aient une alerte à un moment de l'appel
        for etiquette, S in (("texte", off[None].repeat(5, 0)), ("guidé", off[None] + corr)):
            Sm = S.mean(0)
            pic = {i: Sm[appel == i].max() for i in np.unique(appel)}
            seuil = np.quantile([pic[i] for i in pic if y[i] == 0], 0.80)
            premiers = []
            for i in pic:
                if y[i] == 1:
                    k = np.where((appel == i) & (Sm >= seuil))[0]
                    premiers.append(temps[k].min() if len(k) else np.inf)
            premiers = np.array(premiers)
            print(f"   alerte {etiquette:6s} (20 % des survivants alertés) : {np.isfinite(premiers).mean():.0%} des décès alertés ; "
                  f"à 2 min {np.mean(premiers <= 120):.0%}, à 5 min {np.mean(premiers <= 300):.0%}")
        np.savez(PROCESSED / f"guidage_{m}.npz", appel=appel, temps=temps, texte=off, correction=corr)
    i694 = int(np.where(b.call == "call_694")[0][0])
    print("\ncall_694 (instant : texte -> guidé, UltraBERT-JEV) :")
    G = np.load(PROCESSED / "guidage_jev.npz")
    s = np.where(G["appel"] == i694)[0]
    sig = lambda v: 1 / (1 + np.exp(-v))
    print("  ", ", ".join(f"{G['temps'][k] // 60}:{G['temps'][k] % 60:02d} {sig(G['texte'][k]):.2f}->{sig(G['texte'][k] + G['correction'][:, k].mean()):.2f}" for k in s[::2]))
