"""Un vecteur par appel avec des modèles d'embedding gelés (aucun entraînement).

    python src/embeddings.py embeddinggemma-2 harrier-oss-v1-0.6b      ->  data/processed/emb_<modele>.npz
    python src/embeddings.py variantes                                  ->  les deux contrôles de consigne (VARIANTES)

Lit data/processed/appels.jsonl (texte seul) et models/<modele>. Quatre représentations par appel :
    m100, m200   les 100 ou 200 premiers mots
    blocs        moyenne des vecteurs de blocs successifs de 256 mots : tout l'appel est lu
    entier       un seul vecteur pour tout le texte, tronqué à 8192 tokens
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from materiel import DEVICE, memoire_max_go, vider

RACINE = Path(__file__).resolve().parent.parent
BLOC, MAX_TOKENS = 256, 8192

# Consignes fixées d'avance, non optimisées. Celle d'EmbeddingGemma est la consigne officielle de classification.
CONSIGNES = {
    "embeddinggemma-2": "task: classification | query: ",
    "harrier-oss-v1-0.6b": "Instruct: Classify whether someone died in this emergency call\nQuery: ",
}


def charger_modele(nom, device=DEVICE):
    # float32 : EmbeddingGemma 2 se dégrade en float16 sans message d'erreur
    m = SentenceTransformer(str(RACINE / "models" / nom), device="cpu", model_kwargs={"dtype": torch.float32})
    for partie in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):  # texte seul : libère la mémoire
        for module in list(m.modules()):
            if getattr(module, partie, None) is not None:
                setattr(module, partie, None)
    m.max_seq_length = MAX_TOKENS
    return m.to(device).eval()


def encoder(m, textes, consigne, par_lot=8192):
    """Vecteurs normalisés. Les lots regroupent des textes de longueur voisine et sont bornés en tokens."""
    textes = [consigne + t for t in textes]
    n = np.array([min(len(m.tokenizer(t)["input_ids"]), MAX_TOKENS) for t in textes])
    ordre, v, i = np.argsort(-n), [None] * len(textes), 0
    while i < len(ordre):
        lot = ordre[i:i + max(1, min(32, par_lot // n[ordre[i]]))]
        for k, x in zip(lot, m.encode([textes[k] for k in lot], batch_size=len(lot), normalize_embeddings=True, show_progress_bar=False)):
            v[k] = x
        i += len(lot)
    v = np.asarray(v, dtype=np.float32)
    assert np.isfinite(v).all(), "valeurs non finies"
    return v, n


def representations(m, textes, consigne):
    yield "m100", *encoder(m, [" ".join(t.split()[:100]) for t in textes], consigne)
    yield "m200", *encoder(m, [" ".join(t.split()[:200]) for t in textes], consigne)
    blocs, appel, poids = [], [], []
    for k, t in enumerate(textes):
        mots = t.split()
        for i in range(0, len(mots), BLOC):
            blocs.append(" ".join(mots[i:i + BLOC]))
            appel.append(k)
            poids.append(len(mots[i:i + BLOC]))
    v, n = encoder(m, blocs, consigne)
    somme = np.zeros((len(textes), v.shape[1]), dtype=np.float32)
    np.add.at(somme, appel, v * np.array(poids)[:, None])  # moyenne pondérée par le nombre de mots
    yield "blocs", somme / np.linalg.norm(somme, axis=1, keepdims=True), n
    yield "entier", *encoder(m, textes, consigne)


# Contrôle : le gain vient-il du modèle ou de la consigne ? fichier: (modèle, consigne)
VARIANTES = {
    "harrier-oss-v1-0.6b_sans-consigne": ("harrier-oss-v1-0.6b", ""),
    "embeddinggemma-2_consigne-deces": ("embeddinggemma-2", "task: Classify whether someone died in this emergency call | query: "),
}


if __name__ == "__main__":
    appels = [json.loads(l) for l in open(RACINE / "data" / "processed" / "appels.jsonl", encoding="utf-8")]
    demandes = sys.argv[1:] or list(CONSIGNES)
    if demandes == ["variantes"]:
        demandes = list(VARIANTES)
    for fichier in demandes:
        nom, consigne = VARIANTES.get(fichier) or (fichier, CONSIGNES[fichier])
        m, t0, res = charger_modele(nom), time.time(), {}
        for rep, v, n in representations(m, [a["text"] for a in appels], consigne):
            res[rep] = v
            print(f"{fichier} {rep}: {v.shape}, {n.sum()} tokens, {(n == MAX_TOKENS).sum()} textes tronqués, "
                  f"{time.time() - t0:.0f} s, mémoire GPU max {memoire_max_go():.1f} Go", flush=True)
            if fichier in VARIANTES and rep == "blocs":
                break  # la lecture « entier », la plus coûteuse, ne sert pas au contrôle
        np.savez_compressed(RACINE / "data" / "processed" / f"emb_{fichier}.npz", call=np.array([a["call"] for a in appels]), **res)
        del m
        vider()
