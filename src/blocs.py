"""Un vecteur harrier 0.6B par passage (lecture par blocs sans moyenne), pour l'apprentissage multi-instances (src/mil.py).

    python src/blocs.py        ->  data/processed/blocs_harrier.npz       (GPU : environ 3 min sur une A10G)

Passages de 64 mots, pas de 32 (recouvrement de moitié), plus un passage « de queue » finissant exactement au mot 100
et au mot 200 de chaque appel, pour que les lectures 100 / 200 premiers mots ne voient jamais de mots futurs.
Même modèle, même révision et même consigne que embeddings.py.
"""
import json
import sys
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent.parent
TAILLE, PAS, QUEUES = 64, 32, (100, 200)


def decouper(textes):
    """(texte du passage, indice d'appel, mot de début, mot de fin, est une queue)."""
    out = []
    for k, t in enumerate(textes):
        mots = t.split()
        n = len(mots)
        debuts = list(range(0, max(n - TAILLE, 0) + 1, PAS))
        if debuts[-1] + TAILLE < n:
            debuts.append(n - TAILLE)
        for d in debuts:
            out.append((" ".join(mots[d:d + TAILLE]), k, d, min(d + TAILLE, n), 0))
        for q in QUEUES:
            if n > q:
                d = max(0, q - TAILLE)
                out.append((" ".join(mots[d:q]), k, d, q, 1))
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    import embeddings as E

    appels = [json.loads(l) for l in open(RACINE / "data" / "processed" / "appels.jsonl", encoding="utf-8")]
    P = decouper([a["text"] for a in appels])
    m = E.charger_modele("harrier-oss-v1-0.6b")
    v, n = E.encoder(m, [p[0] for p in P], E.CONSIGNES["harrier-oss-v1-0.6b"])
    print(f"{len(P)} passages, {n.sum()} tokens", flush=True)
    f = RACINE / "data" / "processed" / "blocs_harrier.npz"
    np.savez_compressed(f, call=np.array([a["call"] for a in appels]), v=v.astype(np.float16),
                        appel=np.array([p[1] for p in P]), debut=np.array([p[2] for p in P]),
                        fin=np.array([p[3] for p in P]), queue=np.array([p[4] for p in P]))
    print("écrit", f)
