# Refaire nos résultats

Deux niveaux :

1. **Sans GPU** : refaire tous les chiffres de la présentation et du rapport à partir des données dérivées livrées
   (vecteurs de texte, réponses aux questions, signaux du son, prédictions des modèles). Une commande.
2. **Avec GPU** : refaire aussi ces données dérivées à partir des mp3 et des transcriptions fournies.

Tous les chiffres sont des AUC hors pli : 5 plis × 5 répétitions, plis groupés par événement (`src/commun.py`), avec des
intervalles de confiance à 95 % obtenus par 1000 tirages d'événements.

## 1. Ce que contient le dossier

| Dossier | Contenu |
|---|---|
| `src/` | tout le code : un script par étape, `commun.py` (données, plis, AUC, tirages), `materiel.py` (choix GPU ou CPU) |
| `notebooks/` | les 8 notebooks du rapport (exploration, modèles de texte, évolution au fil de l'appel, nombre de questions) |
| `data/raw/` | les transcriptions fournies (`transcriptions/`) et les métadonnées Kaggle (`911_metadata.csv`, étiquette `deaths`) |
| `data/processed/` | les données dérivées, produites par les étapes GPU (section 4) |
| `data/annotations/` | l'analyse des erreurs : guide d'annotation, échantillon tiré, annotations, résultats |
| `resultats_publies/` | nos sorties, telles que publiées, pour comparer |
| `reproduire_tout.py` | refait le niveau 1 dans l'ordre |

Ne sont pas dans le dossier : les mp3 (3,7 Go, à télécharger, section 4), les poids des modèles (environ 17 Go, téléchargés
par `src/telecharger_modeles.py` aux révisions exactes utilisées) et les états de l'encodeur Whisper (plus de 10 Go,
recalculables).

## 2. Installation

Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt    # niveau 1
pip install -r requirements-gpu.txt  # niveau 2 seulement (PyTorch pour CUDA 12.8)
```

Sans carte NVIDIA, installer d'abord `torch==2.11.0` et `torchaudio==2.11.0` depuis https://download.pytorch.org/whl/cpu, puis le
reste du fichier. Le niveau 2 demande aussi `ffmpeg` dans le PATH (lecture des mp3 par `openai-whisper` dans `src/cas.py`).

## 3. Niveau 1 : refaire les chiffres sans GPU

```bash
python reproduire_tout.py            # toutes les étapes
python reproduire_tout.py --rapide   # sans les trois étapes longues (leurs sorties livrées sont gardées)
python reproduire_tout.py --liste    # la liste des étapes
python reproduire_tout.py --depuis 9 # reprendre à une étape
```

Chaque étape écrit sa sortie écran dans `sorties/<numéro>_<nom>.txt` et ses fichiers dans `data/processed/`.
DUREES_NIVEAU_1

### Où trouver chaque chiffre

| Chiffre de la présentation | Étape | Fichier à lire |
|---|---|---|
| Tableau complet des AUC (annexe), meilleur modèle harrier + UltraBERT-JEV 0,822 | 6 `selection_analyser` | `data/processed/selection_resultats.txt` |
| Sélection imbriquée 0,724, 0,773, 0,816 ; optimisme du choix après coup ; gain sur TF-IDF +0,059 | 6 | `selection_resultats.txt` |
| Calibration, coût d'une alerte, valeur prédictive à 1, 5 et 20 % de décès | 6 | `selection_resultats.txt`, `calibration_resultats.csv` |
| Question directe 0,739 contre 16 questions 0,790 ; UltraBERT-JEV à type égal 0,691 | 2 `questions` | `comparaison_0.csv`, `comparaison_100.csv`, `comparaison_200.csv` |
| harrier à type égal 0,710 [0,655 ; 0,761] ; parmi les violences 0,697 | 3 `vecteurs` | `embeddings_resultats.csv` |
| Le type seul 0,741 ; AUC dans chaque type d'événement | 21 `notebooks` | `notebooks/01_exploration.ipynb` |
| Nombre et qualité des questions (4, 12, 16, 36) | 7 `ablation` | `ablation_nombre.csv`, `ablation_jeux.csv`, `ablation_questions.csv` |
| Lecture par passages (MIL) | 9 `mil` | `mil_resultats.txt` |
| Réglage fin contre modèle gelé | 10 `reglage_fin` | `reglage_fin_resultats.txt` |
| Les sons des 90 premières secondes ajoutés au texte (AST, CLAP, voix et pauses) | 11 `sons_90s` | `sorties/11_sons_90s.txt` |
| Whisper-Jev : son seul 0,583 [0,54 ; 0,63], texte + son | 12 `whisper_jev` | `sorties/12_whisper_jev.txt` |
| Les trous de call_694 | 14 `trous_cas` | `sorties/14_trous_cas.txt` |
| Le son guidé là où le texte est aveugle | 15 `guidage` | `sorties/15_guidage.txt` |
| Analyse des erreurs : part des erreurs du modèle, des cas hors de portée | 16 `erreurs` | `data/annotations/resultats.csv`, `sorties/16_erreurs.txt` |
| Courbes du score au fil de l'appel | 21 `notebooks` | `notebooks/06_evolution.ipynb`, `07_evolution_modeles.ipynb` |

Les étapes 17 à 20 donnent des résultats qui ne sont pas dans la présentation : notre propre transcription du son à la
place du texte fourni (`son_seul_resultats.txt`), le son sans les mots (voix, respiration, encodeurs de son :
`son_acoustique/resultats.txt` et `residuel.txt`) et la latence de chaque modèle (`latence/latence.txt`).

ECARTS_NIVEAU_1

## 4. Niveau 2 : tout refaire depuis le son et le texte

Données brutes : le jeu Kaggle `louisteitelbaum/911-recordings`, décompressé dans `data/raw/kaggle/`
(on doit avoir `data/raw/kaggle/911_recordings/call_1.mp3`). Les transcriptions fournies sont déjà dans `data/raw/`.

Le code choisit seul le GPU s'il y en a un (`src/materiel.py` ; `ESENSIA_DEVICE=cpu` pour forcer le CPU). Les étapes
sont dans l'ordre ; chaque ligne écrit les fichiers que le niveau 1 lit.

```bash
python src/telecharger_modeles.py        # 18 modèles, révisions fixées, empreintes sha256 vérifiées
                                         # (Whisper large-v3 de src/cas.py est téléchargé par openai-whisper)
                                         # (EmbeddingGemma demande un jeton Hugging Face : HF_TOKEN=...)
python src/comparer.py exporter          # data/processed/appels.jsonl, le texte pour les modèles

# Texte
python src/embeddings.py embeddinggemma-2 harrier-oss-v1-0.6b
python src/embeddings.py variantes
python src/blocs.py
python src/bert_embeddings.py --mots 0 100 200
python src/laya_signaux.py --modele laya --mots 0 100 200
python src/laya_signaux.py --modele laya-multilingual --mots 0 100 200
python src/ultrabert_signaux.py
python src/ultrabert_signaux.py --questions questions_v2.json
python src/reglage_fin.py entrainer
python src/evolution.py bert             # puis phrases, harrier, jev, questions

# Son
python src/audio_extraits.py             # CPU : les 90 premières secondes en FLAC
python src/sons.py
python src/complets.py
python src/cas.py --appels call_694,call_270,call_436,call_96
python src/audio_encoder.py
python src/whisper_jev.py preparer
python src/whisper_jev.py plis 5

# Notre transcription du son, le son sans les mots, la latence (hors présentation)
python src/son_seul.py entrees
python src/son_seul.py asr --modele large-v3-exact     # puis small, base, tiny, large-v3-turbo
python src/son_seul.py traits --source large-v3-exact  # puis --source fournie et --source large-v3
python src/son_seul.py encodeur
python src/son_seul.py eleve
python src/son_seul.py qualite
python src/son_acoustique.py modeles
python src/son_acoustique.py extraire
python src/latence.py
```

Puis `python reproduire_tout.py`.

Mémoire GPU : le réglage fin tient dans 7,2 Go ; l'élève de `son_seul.py` demande 24 Go. Temps mesurés sur nos
machines : DUREES_NIVEAU_2

Ce qui peut changer d'une machine à l'autre : les modèles tournent en demi-précision sur GPU, donc les vecteurs et les
réponses aux questions peuvent différer dans les derniers chiffres ; les AUC qui en sortent bougent alors à la troisième
décimale. Les étapes sans GPU sont déterministes (graines fixées).
