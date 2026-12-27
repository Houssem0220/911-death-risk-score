"""Matériel et poids, partagés par toutes les étapes qui utilisent un réseau de neurones.

- DEVICE : « cuda » si une carte NVIDIA est visible, sinon « cpu ». Forcer avec ESENSIA_DEVICE=cpu (ou cuda).
- autocast(dtype) : précision réduite sur GPU (comme lors de nos calculs), calcul en float32 sur CPU.
- modele(nom) : dossier local des poids (models/<nom>), rempli par src/telecharger_modeles.py.

Sur CPU, tout fonctionne mais beaucoup plus lentement (voir les temps dans le README), et les sorties peuvent différer
des nôtres au millième près (float32 au lieu de float16 ou bfloat16).
"""
import contextlib
import os
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
MODELES = RACINE / "models"


def _device():
    choix = os.environ.get("ESENSIA_DEVICE")
    if choix:
        return choix
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


DEVICE = _device()


def autocast(dtype=None):
    """torch.autocast sur GPU, rien sur CPU."""
    import torch

    if DEVICE != "cuda":
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=dtype or torch.float16)


def vider():
    import torch

    if DEVICE == "cuda":
        torch.cuda.empty_cache()


def memoire_max_go():
    import torch

    return torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else 0.0


def modele(nom):
    """Dossier local d'un modèle. S'il manque, le message dit quelle commande le télécharge."""
    d = MODELES / nom
    if not d.exists():
        raise FileNotFoundError(f"{d} absent : lancer d'abord  python src/telecharger_modeles.py {nom}")
    return d


def whisper_rapide(taille):
    """Dossier faster-whisper (CTranslate2) d'une taille : large-v3, large-v3-turbo, small, base, tiny."""
    return str(modele(f"faster-whisper-{taille}"))


def type_calcul_whisper():
    """float16 sur GPU (nos calculs), int8 sur CPU (float16 n'y existe pas : les transcriptions peuvent différer un peu)."""
    return "float16" if DEVICE == "cuda" else "int8"
