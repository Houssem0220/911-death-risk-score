# Guide d'annotation (fixé avant de lire les appels)

On juge **seulement ce qui s'entend dans la transcription**. L'annotateur ne voit ni l'étiquette, ni le titre, ni la description, ni le score d'un modèle.

| Champ | Valeurs | Règle |
|---|---|---|
| `lisible` | oui, partiel, non | peut-on comprendre la situation ? |
| `gravite` | 0 à 4 | pire état décrit : 0 personne n'est blessé, 1 léger, 2 sérieux, 3 vie en danger, 4 mort ou arrêt cardiaque |
| `deces` | oui, suppose, non | quelqu'un dit qu'une personne est morte (oui), le pense ou le décrit sans certitude (suppose), ou non |
| `type` | violence, medical, accident, fire, water, crime, other | nature de l'urgence |
| 13 questions fermées | 1, 0, ? | mêmes questions que `src/questions.json` ; « ? » si l'appel ne permet pas de savoir |
| `preuve` | texte court | passage qui justifie la gravité |

Précision : une personne touchée par une balle, sans autre information, vaut 3.

## Règle d'analyse des erreurs (fixée avant les résultats)

Modèle étudié : UltraBERT-JEV, 16 questions + régression, appel complet, score hors pli, seuil 0,5.

- **Décès manqué**, gravité 0 à 2 et décès non annoncé : l'information **n'est pas dans l'appel**.
- **Décès manqué**, gravité 3 ou 4, ou décès annoncé ou supposé : **erreur du modèle**.
- **Fausse alerte**, gravité 3 ou 4, ou décès annoncé ou supposé : appel **réellement grave**, l'issue seule diffère.
- **Fausse alerte**, gravité 0 à 2 et décès non annoncé : **erreur du modèle**.
- Transcription non lisible : classée à part.

## Échantillon

64 appels : 16 par case (décès repérés, décès manqués, fausses alertes, vrais négatifs), mélangés. Appels de 1 500 mots au plus. Les appels déjà lus ou dont l'issue était déjà connue de l'annotateur sont exclus. Les résultats globaux sont repondérés par la taille de chaque case.

## Précisions ajoutées pendant la lecture (avant d'ouvrir les étiquettes)

- Un danger physique immédiat (pris dans un feu, emporté par l'eau) compte comme « vie en danger » (3), même sans blessure décrite.
- Une menace par une personne armée ou un enlèvement, sans blessure, ne change pas la gravité : c'est noté dans `menace_armee` et `type`.
- Une personne touchée par balle qui marche encore ou s'enfuit vaut 2.
- Ordre des 13 questions dans le code : mort_dite, ne_respire_pas, inconscient, saignement, blesse_balle, blesse_lame, menace_armee, rcp, plusieurs_victimes, danger_collectif, aveu, victime_parle, non_urgent.
- Deux affaires ont été reconnues à la lecture car très médiatisées (`call_35`, `call_734`) : leur annotation n'est pas totalement aveugle.

Empreinte sha256 de `annotations.csv`, prise avant l'ouverture des étiquettes : `4438dd32e5b2e675326844c1376dad743da9fc3ede23c7b71cc63c4031179d1d`
