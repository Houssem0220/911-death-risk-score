# Score de risque pour un appel d'urgence

À partir d'un enregistrement ou d'une transcription en anglais, le programme donne un score entre 0 et 1 : à quel point
l'appel ressemble à ceux du jeu Kaggle qui sont liés à un décès. Il signale aussi ce qui doit rendre prudent
(texte très court, autre langue, répétitions de Whisper).

<p align="center"><img src="docs/captures/page_pendant_appel.png" width="820" alt="La page locale pendant l'analyse de call_133 : score provisoire 0,94 à 2:50 et courbe du score toutes les 10 s"></p>
<p align="center"><em>La page locale sur un vrai appel du jeu (<code>call_133</code>, 6 min 24 s), sur processeur, pendant la
transcription. Le score passe dans la zone élevée vers 1:20.</em></p>

| | AUC hors pli [IC 95 %] |
|---|---|
| Meilleur modèle, appel complet (harrier + UltraBERT-JEV) | **0,822** [0,791 ; 0,847] |
| Même chiffre corrigé du choix du modèle (sélection imbriquée) | **0,816** [0,786 ; 0,841] |
| Gain sur la référence TF-IDF | **+0,059** [+0,029 ; +0,089] |
| À partir du son seul, avec notre transcription | **0,815** [0,784 ; 0,841] |
| Après 100 mots (environ 50 s d'appel), corrigé du choix du modèle | **0,724** |

700 appels, 5 plis × 5 répétitions groupés par événement (deux appels du même drame ne sont jamais l'un en
apprentissage, l'autre en test), intervalles obtenus par 1000 tirages d'événements.

Le score sert à **classer** des appels. Ce n'est pas une probabilité de décès, et le programme n'est pas un outil de
décision.

## Démarrage rapide

Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate                # Windows : .venv\Scripts\activate
pip install -r requirements-cpu.txt      # sans GPU, ou bien :
pip install -r requirements-score.txt    # avec un GPU NVIDIA

python serveur.py                        # page web locale : http://127.0.0.1:8050
python score_appel.py appel.mp3 --suivi  # en ligne de commande : le score au fil de l'appel
```

Au premier lancement, les poids des modèles publics sont téléchargés dans `models/` (environ 6 Go en mode complet,
1,7 Go en mode léger). Leur version est figée et, pour harrier et UltraBERT-JEV, leur empreinte est vérifiée. Ensuite,
tout se passe sur la machine : aucun appel n'est envoyé ailleurs.

## L'approche

Trois façons de lire un appel, toutes avec des modèles **gelés** (aucun réseau réentraîné : 700 appels, c'est trop peu)
et une régression logistique par-dessus. On combine deux modèles en additionnant leurs log-cotes, sans paramètre appris.

<p align="center"><img src="docs/images/approches.png" width="720" alt="Trois approches"></p>

La voie « faits » pose 16 questions fermées de régulation à UltraBERT-JEV, un BERT de 380 M de paramètres qui répond à
des questions à choix. Il lit tout l'appel d'un seul passage (contexte de 32 768 tokens) et répond par le mot qu'il
prédit sous chaque masque : aucun paramètre ajouté, chaque réponse est lisible.

<p align="center"><img src="docs/images/ultrabert_jev.png" width="620" alt="Principe d'UltraBERT-JEV"></p>

## Résultats

Sur l'appel complet, le vecteur de harrier et les 16 réponses d'UltraBERT-JEV se complètent : 0,822. Demander
directement « y a-t-il un mort ? » fait moins bien que 16 faits concrets (0,739 contre 0,790).

<p align="center"><img src="docs/images/resultats.png" width="820" alt="AUC sur l'appel complet"></p>

Tous les modèles gagnent avec la longueur entendue ; à 200 mots, harrier seul vaut déjà la combinaison.

<p align="center"><img src="docs/images/longueur.png" width="640" alt="AUC selon la longueur entendue"></p>

Le score au fil de huit appels, vus par trois modèles. Sur `call_133`, le score monte d'un coup entre 150 et 200 mots.
Sur `call_694` et `call_587`, aucun modèle ne voit venir le décès : on y revient plus bas.

<p align="center"><img src="docs/images/trajectoires.png" width="860" alt="Trajectoires du score sur huit appels"></p>

Les réponses aux questions au fil de l'appel montrent ce que le modèle a compris à chaque instant : sur `call_133`,
« mort dite dans l'appel » passe au plus haut au moment où le score monte.

<p align="center"><img src="docs/images/questions_au_fil.png" width="860" alt="Réponses aux questions au fil de l'appel"></p>

## Ce que le modèle ne peut pas voir

Sur 64 appels tirés et annotés à l'aveugle, 27,4 % d'erreurs, dont 14,1 points ne viennent pas du modèle :
l'information manque dans l'appel, ou un appel grave finit autrement. Il reste 13,3 % de vraies erreurs du modèle.

<p align="center"><img src="docs/images/erreurs.png" width="820" alt="Origine des erreurs"></p>

Le cas le plus parlant : `call_694`. Après 1 min 38, plus aucune phrase fiable ; dans le silence, Whisper n'écrit plus
que « Thank you. ». harrier et le BERT simple finissent à 0,24 : le décès est manqué. Nous avons donc écouté le son
lui-même (sons AudioSet, voix et pauses, encodeurs de parole) : sur les 700 appels, il n'ajoute rien de mesurable au
texte.

<p align="center"><img src="docs/images/call_694.png" width="760" alt="call_694"></p>

## Proposition pour le régulateur

Plutôt qu'un score seul, afficher des **faits vérifiables**, chacun relié au passage à réécouter :

```
Maquette : appel en cours, 2 min 10          risque : rang 8 sur 10 parmi les appels déjà vus
  Respire mal                « breathing problems »
  Seule à domicile           « Are you home alone? Yes. »
  Ne répond plus depuis 30 s question sans réponse, voix absente
                             (chaque fait renvoie au passage, à réécouter)
```

Le programme livré ne les affiche pas encore : lues une à une, les réponses de JEV sont trop peu fiables (voir
Limites). Avant tout usage réel, trois vérifications : chaque fait est-il juste (annotation par deux personnes) ? Aide-t-il à
décider (étude hors ligne avec des régulateurs) ? Aide-t-il en vrai (déploiement silencieux, puis essai) ?

## Page web locale

```bash
python serveur.py
```

La page s'ouvre sur http://127.0.0.1:8050 et fonctionne sur CPU. On y dépose un enregistrement ou on y colle une
transcription. Le score provisoire et sa courbe avancent pendant la transcription, avec un point toutes les 10 s
d'appel (réglable : 5 s, 30 s ou 1 min) ; un clic sur la courbe ou sur une phrase fait écouter le passage. Sous
Windows, `lancer_site.bat` fait la même chose.

<p align="center"><img src="docs/captures/page_appel_termine_page_entiere.png" width="820" alt="La page entière à la fin de l'analyse de call_133 : score complet 0,96, courbe du score et transcription horodatée"></p>
<p align="center"><em>Le même appel à la fin : score complet 0,96, plus haut que 98 % des appels du jeu, après 4 min de
calcul sur processeur. Sous la courbe, la transcription horodatée ; un clic sur une phrase fait écouter le passage.</em></p>

<p align="center"><img src="docs/captures/page_pendant_appel_sombre.png" width="820" alt="La page en mode sombre pendant l'analyse de call_133 : score provisoire 0,94 à 2:50, zones de risque bas, moyen et élevé"></p>
<p align="center"><em>En mode sombre, pendant l'appel : score provisoire 0,94 à 2:50, avec les zones de risque bas, moyen et
élevé sur la courbe.</em></p>

La page n'est accessible que depuis l'ordinateur qui la lance. L'enregistrement déposé est effacé à la fin de
l'analyse, ou au lancement suivant si le programme est fermé avant.

Mesures sur CPU, avec 4 cœurs :

| Réglage | Temps | AUC à partir du son |
|---|---|---|
| Whisper small (par défaut) | 53 s pour un appel de 1 min 27 s | 0,776 |
| Whisper base | plus rapide, non chronométré | 0,748 |
| Whisper small, score complet (harrier + JEV) | 2 min 30 s pour un texte collé de 900 mots, chargement du modèle compris | 0,802 |

Prévoir 6 Go de mémoire libre. La courbe vient toujours du mode léger ; avec « Score complet » (coché par défaut), le
score final est celui du mode complet et peut donc s'écarter un peu du dernier point.

## En ligne de commande

```bash
python score_appel.py appel.mp3                # un enregistrement terminé
python score_appel.py transcription.txt        # une transcription
python score_appel.py appel.mp3 --suivi        # rejoue l'appel : le score au fil du temps
python score_appel.py debut.mp3 --en-cours     # l'appel n'est pas terminé
python score_appel.py a.mp3 b.mp3 --json sortie.json
```

Exemple, avec un appel du jeu (`call_133`, 6 min 24 s) et `--suivi` :

```
call_133.mp3 : 6:24 min, 906 mots, mode complet (Whisper large-v3, transcrit en 39,1 s)
  Appel du jeu reconnu (call_133) : noté par un modèle qui n'a pas appris cet événement.
  SCORE 0,95   plus haut que 95 % des 700 appels du jeu
  Si 5 % des appels étaient liés à un décès, ce score correspondrait à un risque de 41,3 % (hypothèse, non vérifiée sur de vrais appels).
  Au fil de l'appel :
     0:30     55 mots   0,32  #############
     1:00    129 mots   0,34  ##############
     1:30    192 mots   0,94  ######################################
     ...
     6:24    906 mots   0,95  ######################################   appel terminé
```

**Temps de calcul** sur une petite carte (1/7 d'A100, 10 Go) : environ 6 s de transcription par minute d'appel, puis
1 à 2 s pour le score. En mode léger sur 4 cœurs : environ 30 s de transcription par minute d'appel. Charger les
modèles prend en plus quelques dizaines de secondes à chaque lancement : donner plusieurs fichiers à la fois est donc
plus rapide.

| Mode | Chaîne | Matériel | AUC, appel complet, à partir du son |
|---|---|---|---|
| `complet` (par défaut avec un GPU) | Whisper large-v3, puis harrier 0.6B et 16 questions posées à UltraBERT-JEV | GPU | 0,815 [0,784 ; 0,841] |
| `leger` (par défaut sans GPU) | Whisper small, puis harrier 0.6B | CPU | 0,776 [0,742 ; 0,806] |

**Modèle retenu : le mode complet (harrier + UltraBERT-JEV).** Dans la sélection imbriquée sur les 25 plis, cette
combinaison a été choisie dans 22 plis sur 25. Le mode léger est la solution de repli sans GPU. Son AUC a été mesurée avec un réglage de Whisper small un peu différent de celui
du programme (horodatage des mots, reprise du texte précédent, calcul sur GPU).

## Comment le score est calculé

1. **Transcription** avec Whisper, dans les réglages de la transcription fournie avec le jeu.
2. **Deux modèles gelés** lisent le texte : harrier en fait un vecteur, UltraBERT-JEV répond à 16 questions fermées
   (« la victime respire-t-elle ? »). Ses réponses servent au score ; elles ne sont pas affichées (voir Limites).
3. **Deux régressions logistiques** apprises sur les 700 appels, dont on additionne les log-cotes.
4. **Calibration** (Platt) sur des prédictions faites sans avoir appris l'appel.

Il y a deux jeux de régressions :

| | Appris sur | AUC, transcription fournie |
|---|---|---|
| Appel terminé | les appels complets | 0,822 |
| Appel en cours (`--suivi`, `--en-cours`) | des débuts de 40, 100, 200 et 400 mots et les appels complets | 0,744 à 100 mots ; 0,776 à 200 ; 0,796 à 400 |

Un seul jeu pour tout aurait donné 0,805 sur l'appel terminé : la perte était trop forte.

**Essayer sur un appel du jeu :** le programme le reconnaît à son texte et utilise un modèle qui n'a pas appris cet
événement. Le score n'est donc pas embelli.

## Refaire nos résultats

```bash
python reproduire.py                 # tableau principal, sans GPU, en quelques minutes
python reproduire_tout.py            # tous les chiffres du rapport et de la présentation, sans GPU
python reproduire_tout.py --comparer # compare chaque sortie refaite à nos sorties publiées
```

`reproduire.py` affiche chaque AUC à côté de la valeur publiée et sort en erreur si l'écart dépasse 0,001.
[REPRODUIRE.md](REPRODUIRE.md) explique les deux niveaux (sans GPU depuis les données dérivées livrées, avec GPU depuis
les mp3), et donne pour chaque chiffre de la présentation la commande et le fichier qui le refont.

## Limites à connaître

- **Prévalence.** 59 % des appels du jeu sont liés à un décès, contre très peu dans un vrai centre. La ligne « si 5 %
  des appels » décale le score vers ce taux. Elle suppose que les appels se ressemblent dans les deux cas, ce qui n'est
  pas vérifié.
- **Données.** Ce sont des appels américains, en anglais, souvent médiatisés. Rien ne garantit les mêmes résultats sur
  des appels français ou ordinaires.
- **Étiquette.** « Lié à un décès » vient des métadonnées du jeu. L'issue est connue après l'appel et n'est pas toujours
  prévisible en l'écoutant.
- **Réponses de JEV non affichées.** Lues une à une, les réponses aux 16 questions ne sont pas fiables : sur 64 appels
  annotés, environ une réponse « oui » sur trois était fausse (32 %), et le modèle ne repérait que 32 % des victimes qui
  ne respirent pas, 33 % des victimes inconscientes et 43 % des décès annoncés (7 à 13 cas chacun). Prises ensemble par
  la régression, elles améliorent pourtant le score (0,801 pour harrier seul, 0,822 avec JEV, sur la transcription
  fournie). Le programme s'en sert donc pour le score et ne les montre pas. Sous 40 mots ou dans une autre langue que
  l'anglais, le score complet n'est pas calculé : le programme donne celui de harrier seul.
- **Annotation.** Les 64 appels ont été annotés à l'aveugle (sans l'issue, le titre ni le score), selon des règles
  écrites avant la lecture (`data/annotations/GUIDE.md`) ; leur empreinte a été enregistrée avant l'ouverture des
  étiquettes. Il n'y a qu'une annotation, sans seconde lecture : les taux ci-dessus mesurent l'accord avec elle, pas avec
  un consensus de plusieurs annotateurs.
- **Suivi pendant l'appel.** `--suivi` rejoue un appel déjà transcrit en entier. En direct, la transcription du dernier
  passage pourrait être un peu différente.
- **Whisper hésite.** Sur un passage difficile, il tire des mots au hasard. Le tirage est fixé : sur la même machine, le
  même enregistrement donne le même score. Mais ce score reste un tirage parmi d'autres : selon le tirage et la machine,
  `call_587` a donné de 0,32 à 0,48.
- **Whisper** peut aussi inventer ou répéter du texte sur les silences. Le programme signale les répétitions et les
  passages sans parole de plus de 30 s.

## Fichiers

| Fichier | Rôle |
|---|---|
| `score_appel.py` | le programme |
| `serveur.py`, `web/index.html`, `lancer_site.bat` | la page web locale |
| `modele/` | régressions, calibration, AUC mesurées (2,7 Mo) |
| `reproduire.py` | refait le tableau principal |
| `reproduire_tout.py`, `REPRODUIRE.md` | refait tous les chiffres, et explique comment |
| `src/` | un script par étape ; `commun.py` : données, plis groupés par événement, AUC et intervalles |
| `src/systeme_entrainer.py` | apprend et évalue `modele/` |
| `src/questions.json` | les 16 questions |
| `notebooks/` | les 8 notebooks du rapport |
| `data/` | transcriptions fournies, données dérivées, annotations |
| `resultats_publies/` | nos sorties, pour comparer |
| `docs/images/`, `src/figures_readme.py` | les figures de ce fichier, et le script qui trace les graphiques |
| `docs/captures/` | captures de la page locale sur `call_133` : pendant l'appel, à la fin, page entière, mode sombre |
