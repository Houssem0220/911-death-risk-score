"""Idée : écouter le son là où le texte est aveugle (pas de voix, ou Whisper qui doute ou se répète), et comparer
chaque appel à lui-même (trous contre passages de parole claire) pour que le bruit propre à l'enregistrement s'annule.

    python src/trous.py [call_694 call_270 ...]    (après src/cas.py)  -> tableau à l'écran
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

CAS = Path(__file__).resolve().parent.parent / "data" / "processed" / "cas"
# fixées avant de regarder les résultats : sons du corps en détresse dans l'ontologie AudioSet
DETRESSE = ["Groan", "Gasp", "Breathing", "Wheeze", "Snoring", "Pant", "Whimper", "Crying, sobbing", "Screaming",
            "Cough", "Sigh", "Grunt", "Moan", "Whimper (dog)", "Wail, moan"]


def segments_douteux(segs):
    """Passages non fiables : Whisper doute, passage vide, ou phrase courte répétée au moins 4 fois (boucle)."""
    rep = Counter(s["text"].strip().lower() for s in segs)
    return [s for s in segs if s["no_speech_prob"] > 0.5 or s["avg_logprob"] < -1 or not s["text"].strip(" .")
            or (rep[s["text"].strip().lower()] >= 4 and len(s["text"].split()) <= 3)]


def analyser(c):
    z, j = np.load(CAS / f"{c}.npz"), json.load(open(CAS / f"{c}.json", encoding="utf-8"))
    lab = list(z["labels"])
    P = np.clip(z["ast"].astype(np.float64), 1e-6, 1 - 1e-6)
    L = np.log(P / (1 - P))  # log-cote : les petites probabilités restent lisibles
    deb = z["debuts"]
    voise = np.isfinite(z["f0"])
    v = np.array([voise[int(s * 20):int((s + 10) * 20)].mean() for s in deb])  # part de voix dans chaque fenêtre
    douteux = segments_douteux(j["segments"])
    fiables = [s for s in j["segments"] if s not in douteux]
    couvre = lambda S, s: sum(max(0, min(x["end"], s + 10) - max(x["start"], s)) for x in S) / 10
    cf = np.array([couvre(fiables, s) for s in deb])
    trou = (v < 0.10) | (cf < 0.05)
    parole = (v >= 0.20) & (cf >= 0.30)
    base_m, base_s = L[parole].mean(0), L[parole].std(0) + 0.25
    zt = (L[trou].mean(0) - base_m) / base_s  # combien les trous s'écartent de la parole claire du même appel
    det = [lab.index(d) for d in DETRESSE if d in lab]
    return {"trou": trou.mean(), "parole": parole.mean(), "n_trou": int(trou.sum()), "douteux": len(douteux), "segments": len(j["segments"]),
            "z": zt, "lab": lab, "det": det, "L": L, "masque": trou, "deb": deb, "base": (base_m, base_s)}


if __name__ == "__main__":
    appels = sys.argv[1:] or ["call_694", "call_270", "call_436", "call_96"]
    R = {c: analyser(c) for c in appels}
    print("Temps en « trou » (pas de voix, ou texte non fiable) et sons qui y montent le plus, par rapport à la parole claire du même appel\n")
    for c, r in R.items():
        top = np.argsort(-r["z"])[:8]
        print(f"{c}: trous {r['trou']:.0%} du temps ({r['n_trou']} fenêtres), parole claire {r['parole']:.0%}, passages douteux {r['douteux']}/{r['segments']}")
        print("   les plus en hausse :", ", ".join(f"{r['lab'][k]} {r['z'][k]:+.1f}" for k in top))
        d = r["det"]
        print(f"   sons de détresse (liste fixée) : moyenne {r['z'][d].mean():+.2f} ; " + ", ".join(f"{r['lab'][k]} {r['z'][k]:+.1f}" for k in d))
    print("\nScore « détresse dans les trous » (moyenne des écarts, liste fixée) :",
          {c: round(float(r['z'][r['det']].mean()), 2) for c, r in R.items()})
