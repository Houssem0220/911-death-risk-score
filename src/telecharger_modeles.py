"""Télécharge les poids de tous les modèles utilisés, à la révision exacte de nos calculs, et vérifie leur empreinte.

    python src/telecharger_modeles.py              tous les modèles (environ 17 Go)
    python src/telecharger_modeles.py harrier-oss-v1-0.6b gte-modernbert-base     seulement ceux-là
    python src/telecharger_modeles.py --liste      la liste, sans rien télécharger

Chaque modèle va dans models/<nom>/. Un modèle déjà présent et dont l'empreinte est bonne n'est pas retéléchargé.
EmbeddingGemma 2 est soumis à la licence Gemma : l'accepter sur sa page Hugging Face, puis définir HF_TOKEN.
Seuls les étapes « niveau 2 » (recalcul depuis les enregistrements et les transcriptions) en ont besoin.
"""
import hashlib
import shutil
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
MODELES = RACINE / "models"
TEXTE = ["*.json", "*.txt", "*.model", "model.safetensors"]
CT2 = ["*.json", "*.txt", "model.bin"]  # faster-whisper (CTranslate2)

# nom: (dépôt, révision, fichier de poids, sha256 de ce fichier, motifs à télécharger, motifs exclus, licence, sert à)
LISTE = {
    "harrier-oss-v1-0.6b": ("microsoft/harrier-oss-v1-0.6b", "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee", "model.safetensors",
                            "6bb124227f33c3dbf7fbbd38119b2afa8be959e93666d3c9be7142b66708b66c", None, ["onnx/*", "images/*"],
                            "MIT", "vecteurs de texte (meilleur modèle)"),
    "embeddinggemma-2": ("google/embeddinggemma-2", "f9972ac22e696a105c482202646979e33e4b5a1e", "model.safetensors",
                         "197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79", None, ["onnx/*", "images/*"],
                         "Gemma (accès à demander)", "vecteurs de texte"),
    "gte-modernbert-base": ("Alibaba-NLP/gte-modernbert-base", "e7f32e3c00f91d699e8c43b53106206bcc72bb22", "model.safetensors",
                            "3e85899d5728cb7de79781c0c3acfb91ccef9f875f1f7e0b3c9f3dd4b6a724ba", TEXTE, ["onnx/*"],
                            "Apache 2.0", "BERT simple, réglage fin, suivi pendant l'appel"),
    "ultrabert-jev": ("Athekunal/ultrabert-jev-380m-sigmoid-norm", "2f333c6d8357032372d25a77b498632efdf771e7", "model.safetensors",
                      "f018fc23d47f0186dfc9a1498efde89bd17066c207f94305f4db97d090cb1419", ["*.json", "model.safetensors"],
                      ["evidence_head/*"], "Apache 2.0", "les 16 questions"),
    "ultrabert-embed": ("dmis-lab/UltraBERT-Embed-150M", "b06b36724c5417a1ec1b7863dd4fa542b74e4899", "model.safetensors",
                        "da8be29564b69e4f90fc8f2683e1f369c3d3575e75f7fe798643e28de02e2b9c", ["*.json", "model.safetensors"],
                        ["evidence_head/*"], "Apache 2.0", "vecteurs de texte"),
    "laya": ("convaiinnovations/laya", "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5", "model.safetensors",
             "891102d372688fc2a094dac56a384bc537b87c63f21f9f3dac0be2b7cbc8d86c", None, None, "voir la page du modèle",
             "les 16 questions (Laya)"),
    "laya-multilingual": ("convaiinnovations/laya", "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5", "model.safetensors",
                          "9d628fd971b700382ac6f65920a86f149777b2e748e0c955fb3b19695aa8f204", None, None, "voir la page du modèle",
                          "Laya multilingue (candidat de la sélection imbriquée)"),
    "whisper-small": ("openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d", "model.safetensors",
                      "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b",
                      ["*.json", "merges.txt", "vocab.json", "model.safetensors"], None, "Apache 2.0", "Whisper-Jev"),
    "whisper-large-v3": ("openai/whisper-large-v3", "06f233fe06e710322aca913c1bc4249a0d71fce1", "model.safetensors",
                         "64ab5cd606647467fcfa2efed9595ba5fb510f7cd573259f06554c90189892ff", ["*.json", "*.txt", "model.safetensors"],
                         None, "Apache 2.0", "encodeur du son seul (voie B)"),
    "ast": ("MIT/ast-finetuned-audioset-10-10-0.4593", "f826b80d28226b62986cc218e5cec390b1096902", "model.safetensors",
            "c8fbb9045765cfcd09a7dfc2fc1212bc67ae7da796b71f6f60ebd1a8a24fc1ae", ["*.json", "model.safetensors"], None,
            "BSD-3", "527 classes de sons AudioSet"),
    "clap": ("laion/clap-htsat-unfused", "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a", "pytorch_model.bin",
             "507379e46863103428bd3b8c553cee0cfe123628307b7ca4ed41cb8f6fe9b559", ["*.json", "*.txt", "pytorch_model.bin"], None,
             "Apache 2.0", "sons décrits en mots"),
    "wavlm-large": ("microsoft/wavlm-large", "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c", "pytorch_model.bin",
                    "6995f3af077c22b165f83242a3c217f6d1864442182e5a4cf6546c39e48bc5df", ["*.json", "pytorch_model.bin"], None,
                    "voir la page du modèle", "son sans les mots"),
    "emotion": ("audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim", "6eba34a2485ea31cb03600241787c3a5edab8626",
                "model.safetensors", "1ce0d235ddc7862eb95078903664dd92aedc4871f8d7d46237018ade1614ee6e",
                ["*.json", "*.txt", "model.safetensors"], None, "CC BY-NC-SA 4.0 (non commercial)", "émotion de la voix"),
    "faster-whisper-large-v3": ("Systran/faster-whisper-large-v3", "edaa852ec7e145841d8ffdb056a99866b5f0a478", "model.bin",
                                "28bbcc8f4671df0a8411524f1973dbc978d276b79cac96059a737abadf3c134a", CT2, None, "MIT",
                                "transcription du son"),
    "faster-whisper-large-v3-turbo": ("mobiuslabsgmbh/faster-whisper-large-v3-turbo", "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
                                      "model.bin", "b5de55e781fd93b7d472c8ca3f7d40d870a3be764f8bb1a9c4a0511c55f9ca5b", CT2, None,
                                      "MIT", "transcription (latence)"),
    "faster-whisper-small": ("Systran/faster-whisper-small", "536b0662742c02347bc0e980a01041f333bce120", "model.bin",
                             "429ffc84492c1122da005d7274fc397bf142fe12066eb7e4612dc25c579db2ea", CT2, None, "MIT", "transcription (latence)"),
    "faster-whisper-base": ("Systran/faster-whisper-base", "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66", "model.bin",
                            "0c4d8d814973160f53608ff0aa1618a90abbce9ed632bbc54930475ba82ce973", CT2, None, "MIT", "transcription (latence)"),
    "faster-whisper-tiny": ("Systran/faster-whisper-tiny", "d90ca5fe260221311c53c58e660288d3deb8d356", "model.bin",
                            "95d706516af777831fff6b2c35837dfb450afca078db361910d44a435b24dc2c", CT2, None, "MIT", "transcription (latence)"),
}


def empreinte(f):
    h = hashlib.sha256()
    with open(f, "rb") as s:
        for b in iter(lambda: s.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def present(nom):
    f = MODELES / nom / LISTE[nom][2]
    return f.exists() and empreinte(f) == LISTE[nom][3]


def laya():
    """Le dépôt Laya contient les deux modèles : l'anglais à la racine, le multilingue dans multilingual/."""
    from huggingface_hub import snapshot_download

    depot, revision = LISTE["laya"][:2]
    fichiers = ["rl_agent_config.json", "encoder/*", "tokenizer/*", "model.safetensors"]
    d = Path(snapshot_download(depot, revision=revision, local_dir=str(MODELES / "_laya_depot"),
                               allow_patterns=["rl_common.py", *fichiers, *("multilingual/" + f for f in fichiers)]))
    for nom, source in (("laya", d), ("laya-multilingual", d / "multilingual")):
        shutil.rmtree(MODELES / nom, ignore_errors=True)
        shutil.copytree(source, MODELES / nom, ignore=shutil.ignore_patterns("multilingual", ".cache"))
    shutil.copy(d / "rl_common.py", MODELES / "laya-multilingual" / "rl_common.py")


def telecharger(nom):
    from huggingface_hub import snapshot_download

    depot, revision, poids, attendu, motifs, exclus = LISTE[nom][:6]
    if present(nom):
        print(f"{nom} : déjà là, empreinte bonne")
        return
    print(f"{nom} : {depot} @ {revision[:10]}", flush=True)
    if nom.startswith("laya"):
        laya()
    else:
        snapshot_download(depot, revision=revision, local_dir=str(MODELES / nom), allow_patterns=motifs, ignore_patterns=exclus)
    h = empreinte(MODELES / nom / poids)
    assert h == attendu, f"{nom} : empreinte {h} au lieu de {attendu}"
    print(f"{nom} : empreinte vérifiée")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if "--liste" in sys.argv:
        for nom, v in LISTE.items():
            print(f"{nom:30s} {v[0]:55s} {v[1][:10]}  {v[6]:32s} {v[7]}")
        sys.exit()
    noms = sys.argv[1:] or list(LISTE)
    inconnus = set(noms) - set(LISTE)
    assert not inconnus, f"modèles inconnus : {inconnus} ; voir --liste"
    MODELES.mkdir(exist_ok=True)
    for nom in noms:
        telecharger(nom)
    shutil.rmtree(MODELES / "_laya_depot", ignore_errors=True) if all(present(n) for n in ("laya", "laya-multilingual")) else None
