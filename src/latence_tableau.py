"""Tableau des latences (mesures de src/latence.py sur une carte NVIDIA, plus TF-IDF mesuré ici sur le CPU).

    python src/latence_tableau.py   ->  data/processed/latence/latence.txt

Lot de 1, modèles chargés. Médiane et 90e centile sur les appels de l'échantillon. Combinaisons :
  en direct      la transcription suit l'appel ; quand le texte est lu (100e mot, 200e mot, raccroché), il reste à
                 transcrire le dernier morceau de 30 s, puis à passer le ou les modèles de texte
  après l'appel  tout l'enregistrement est transcrit d'un coup, puis les modèles de texte
  harrier + JEV16 sur un seul GPU : les deux à la suite ; sur deux GPU : le plus lent des deux
"""
import json
import sys
import time

import numpy as np

from commun import PROCESSED, charger
from comparer import TEXTE

L = PROCESSED / "latence"
LEC = {"m100": "100 mots", "m200": "200 mots", "complet": "appel complet"}


def q(v, p=50):
    return float(np.percentile(list(v), p))


def tfidf():
    """TF-IDF + régression logistique (comparer.TEXTE) : un appel à la fois, sur le CPU de cette machine."""
    base = charger()
    T = json.loads((PROCESSED / "son_seul" / "calcul" / "feats" / "large-v3-exact" / "textes.json").read_text(encoding="utf-8"))
    out = {}
    for lec in LEC:
        X = np.array(T[lec], dtype=object)
        m = TEXTE.fit(X, base.y.values)
        m.predict_proba(X[:1])
        t = []
        for x in X[:200]:
            t0 = time.perf_counter()
            m.predict_proba(np.array([x], dtype=object))
            t.append(time.perf_counter() - t0)
        out[lec] = t
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    nouveau = PROCESSED / "son_seul" / "calcul" / "latence.json"  # src/latence.py ; sinon nos mesures publiées
    R = json.loads((nouveau if nouveau.exists() else L / "latence.json").read_text())
    A = R["appels"]
    d = R["duree"]
    tf = tfidf()
    aucs = json.loads((L / "auc.json").read_text(encoding="utf-8")) if (L / "auc.json").exists() else {}
    out = [f"Matériel : {R['materiel']} ; {len(A)} appels de {min(d.values()):.0f} s à {max(d.values()):.0f} s "
           f"(médiane {q(d.values()):.0f} s)"]
    # 1. modèles seuls
    out.append("\n=== Whisper (faster-whisper, recette exacte), appel entier : secondes de calcul par minute d'audio")
    for dev in ("cuda", "cpu"):
        for nom, v in R.get(f"asr_{dev}", {}).items():
            r = [v[c] / (d[c] / 60) for c in v]
            out.append(f"  {dev:<4} {nom:<15} {q(r):6.2f} s/min [90e c. {q(r, 90):.2f}] ; {len(v)} appels ; "
                       f"appel de 5 min : {5 * q(r):.1f} s")
    for nom, v in R.get("morceau_30s", {}).items():
        out.append(f"  cuda {nom:<15} morceau de 30 s : {q(v):.2f} s [90e c. {q(v, 90):.2f}]")
    out.append("\n=== Modèles de texte, un appel : secondes (médiane [90e centile])")
    for mod in ("harrier", "jev"):
        for dev in ("cuda", "cpu"):
            v = R.get(f"{mod}_{dev}", {})
            out.append(f"  {mod:<8}{dev:<5}" + "".join(f"{LEC[l]} {q(v[l].values()):.3f} [{q(v[l].values(), 90):.3f}]   "
                                                    for l in LEC if l in v))
    out.append("  tfidf   cpu  " + "".join(f"{LEC[l]} {q(tf[l]) * 1000:.1f} ms   " for l in LEC) + "(CPU de cette machine)")
    w = R["attente"]
    for k in ("100", "200"):
        v = [x[k] for x in w.values() if k in x]
        out.append(f"\n  attente du {k}e mot : médiane {q(v):.0f} s, 90e centile {q(v, 90):.0f} s ({len(v)} appels sur {len(w)} l'atteignent)")
    # 2. combinaisons, en direct et après l'appel
    G = {m: R[f"{m}_cuda"] for m in ("harrier", "jev")}
    C = {m: R.get(f"{m}_cpu", {}) for m in ("harrier", "jev")}
    morceau = q(R["morceau_30s"]["large-v3"])
    asr = R["asr_cuda"]["large-v3"]
    out.append("\n=== Combinaisons (GPU : tranche 1g.10gb ; Whisper large-v3), secondes, médiane sur les appels")
    out.append(f"  {'lecture':<14}{'modèles':<26}{'AUC son seul':<14}{'en direct':<12}{'après l appel':<16}{'2 GPU, en direct'}")
    for lec in LEC:
        for nom, parts in [("TF-IDF", []), ("harrier", ["harrier"]), ("JEV16", ["jev"]), ("harrier + JEV16", ["harrier", "jev"])]:
            def tot(c, base):
                t = [G[p][lec][c] for p in parts] or [q(tf[lec])]
                return base + sum(t), base + max(t)
            direct = [tot(c, morceau) for c in A]
            apres = [tot(c, asr[c]) for c in A if c in asr]
            a = aucs.get(f"{lec}|{nom}")
            out.append(f"  {LEC[lec]:<14}{nom:<26}{'' if a is None else f'{a:.3f}':<14}{q([x[0] for x in direct]):<12.2f}"
                       f"{q([x[0] for x in apres]):<16.1f}{q([x[1] for x in direct]):.2f}")
    (L / "latence.txt").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
