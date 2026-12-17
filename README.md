# Défi Pathfinder — équipe Pronote team

Segmentation du serpent relié au disque (Défi IA, Master MAS, Rennes 2).

**Meilleur résultat : Dice 0,9888 sur le test public** (0,9923 en validation), avec la fusion d'un U-Net d'élagage et d'un traceur de tirets (`fuse.py`).

## Méthode en bref

1. **Proposition sans apprentissage.** Le disque est localisé au maximum de la transformée de distance des pixels allumés (seuil 127). On dilate l'image seuillée avec un carré 9×9 (dilatation d = 4), on garde la composante connexe qui contient le disque, puis seulement les pixels allumés de cette composante. Cette « candidate » contient tout le bon serpent, plus des distracteurs qui y sont soudés.
2. **Élagage par réseau.** Un U-Net à 6 niveaux (8,4 M paramètres) reçoit 3 canaux (image, disque, candidate) et apprend à retirer les distracteurs. La BCE est calculée sur les pixels de la candidate seulement, plus un Dice « soft », et la sortie est multipliée par la candidate. À l'inférence : moyenne sur les 8 symétries du carré (TTA), puis on garde la composante reliée au disque.
3. **Traceur de tirets.** Partant du tiret collé au disque, il suit le serpent tiret par tiret en exploitant la géométrie mesurée sur les masques d'entraînement :
   - tirets droits d'environ 20 px ;
   - charnière de 2,8 px entre deux tirets consécutifs ;
   - virage de 50° au plus ;
   - 14 tirets au plus.

   Une recherche en faisceau (30 chemins) explore les suites possibles. Chaque tiret candidat est noté par un classifieur (gradient boosting, 19 mesures géométriques) appris sur les images d'entraînement en suivant le vrai serpent ; chaque étape est notée par rapport aux autres options au même endroit.
4. **Fusion.** Quand le masque du U-Net et celui du traceur concordent (Dice entre eux ≥ 0,8), on garde le U-Net, plus précis au pixel. Sinon, on suit le traceur, qui se trompe moins souvent de branche aux croisements.

Le détail de la démarche et des diagnostics se trouve dans le rapport.

## Fichiers

| Fichier | Rôle |
| --- | --- |
| `pathfinder_data.py` | Chargeur fourni par le défi (téléchargement, métrique, écriture de la soumission) |
| `train_d4.py` | Entraînement du U-Net d'élagage (dilatation 4) et soumission du U-Net seul |
| `tracer.py` | Traceur de tirets : géométrie, candidats, recherche en faisceau, rendu du masque |
| `train_tracer.py` | Entraînement du classifieur des candidats du traceur |
| `fuse.py` | **Pipeline de la meilleure soumission** : U-Net + traceur sur la validation et le test, fusion, soumission |
| `pf_common.py` | Fonctions communes du U-Net (candidates, modèle, prédiction avec TTA), utilisées par `fuse.py` |
| `train_d4_hard.py` | Variante testée : tirage préférentiel des images difficiles (pas retenue) |

## Installation

Python 3.10 ou plus récent, avec :

```
pip install numpy scipy torch scikit-learn opencv-python-headless
```

PyTorch doit être installé avec le support CUDA. Le U-Net utilise le format bf16 : il faut un GPU qui le gère (NVIDIA Ampere ou plus récent, par exemple A100, L4, RTX 30xx). Le traceur tourne sur CPU.

## Reproduire la meilleure soumission

Placer tous les fichiers dans le même dossier, puis lancer les trois étapes dans l'ordre :

```
python train_d4.py 60      # 1. U-Net d'élagage (GPU, environ 3 h 20)
python train_tracer.py     # 2. classifieur du traceur (CPU, environ 2 min)
python fuse.py             # 3. fusion et soumission (GPU + CPU, environ 10 min)
```

| Étape | Ce qu'elle fait | Fichier produit |
| --- | --- | --- |
| `train_d4.py 60` | Télécharge les données dans `./data` au premier lancement (environ 90 Mo), prépare les candidates, entraîne le U-Net 60 époques en gardant la meilleure époque sur la validation | `elagage_d4_best.pt` |
| `train_tracer.py` | Suit le vrai serpent sur les 4 500 images d'entraînement, collecte les tirets candidats et entraîne le classifieur | `tracer_model.pkl` |
| `fuse.py` | Prédit la validation et le test avec les deux méthodes, affiche les scores, fusionne, écrit la soumission | `submission_fusion.zip` |

Pour lancer le long entraînement en arrière-plan et garder un journal :

```
nohup python train_d4.py 60 > train_d4.log 2>&1 &
```

`python fuse.py --sans-unet` évalue le traceur seul, sur CPU.

### Où sont écrits les fichiers

Si un dossier `../bucket` existe, les modèles et les soumissions y sont écrits ; sinon, dans le dossier courant. `fuse.py` y cherche aussi `elagage_d4_best.pt` et `tracer_model.pkl`.

## Matériel et durée

| Élément | Valeur |
| --- | --- |
| GPU | NVIDIA L4, 24 Go (environ 17 Go utilisés avec des batchs de 16) |
| RAM | 31 Go disponibles (environ 6 Go utilisés au maximum) |
| Entraînement du U-Net | environ 188 s par époque, environ 3 h 20 pour 60 époques |
| Traceur | environ 0,07 s par image sur un cœur de CPU |

Avec un GPU de 16 Go, réduire `BS = 16` à `BS = 8` au début de `train_d4.py`.

## Protocole d'évaluation

- Découpage fixe : 4 500 images d'entraînement, 500 de validation (`np.random.default_rng(0)`), identique à celui du notebook de démarrage.
- Métrique : Dice moyen par image (`dice_score` de `pathfinder_data.py`).
- Pour le traceur, une mesure complémentaire sur 2 250 images d'entraînement jamais vues : son classifieur est entraîné sur les 2 250 autres.

## Résultats

| Méthode | Dice validation | Images ratées en validation (Dice < 0,8) | Dice test public |
| --- | --- | --- | --- |
| U-Net du notebook de démarrage (5 époques) | 0,644 | — | — |
| Candidate seule, sans réseau (dilatation 3) | 0,779 | — | — |
| Élagage, dilatation 3, 60 époques | 0,953 | — | 0,961 |
| Élagage, dilatation 4, 60 époques (1er run) | 0,977 | — | 0,982 |
| Élagage, dilatation 4, 60 époques (2e run) | 0,985 | 12 | 0,986 |
| Variante avec images difficiles (`train_d4_hard.py`) | 0,981 | 14 | — |
| Combinaison des deux U-Net dilatation 4 | 0,984 | 12 | — |
| Fusion U-Net + traceur v1 | 0,991 | 5 | 0,987 |
| **Fusion U-Net + traceur v2** | **0,992** | **4** | **0,989** |

### Pourquoi la fusion fonctionne

Les deux U-Net ratent presque les mêmes images, alors que le U-Net et le traceur se trompent sur des images différentes. En validation, seules 2 images sont ratées par les deux. Sur les 13 images où leurs masques divergent, le traceur a raison 10 fois et le U-Net 2 fois.

### Une validation trop optimiste pour le traceur

Plusieurs réglages du traceur ont été choisis en regardant la validation, qui ne compte que 500 images. Mesuré sur 2 250 images jamais vues, son taux d'échec réel est plus élevé :

| Traceur | Images ratées en validation | Images ratées sur 2 250 images jamais vues |
| --- | --- | --- |
| v1 | 5 sur 500 (1,0 %) | 48 (2,1 %) |
| v2 | 4 sur 500 (0,8 %) | 26 (1,2 %) |

C'est ce qui explique l'écart entre le gain de la fusion en validation et sur le test public. Les échecs restants se situent presque tous au départ du disque : deux tirets accrochés au disque, ou une bifurcation au premier tiret.

### Variabilité entre deux entraînements

Aucune graine n'est fixée pour l'initialisation du U-Net ni pour l'ordre des batchs. Deux lancements identiques de `train_d4.py` ont donné 0,9767 et 0,9846 en validation. Un nouveau lancement donne donc un modèle de même niveau, mais pas identique au bit près ; le découpage entraînement / validation, lui, est fixe.

## Respect du règlement

- Seules les données fournies par le défi ont servi à l'entraînement, du U-Net comme du classifieur du traceur.
- Aucun modèle pré-entraîné n'est utilisé.
- Aucune annotation manuelle du jeu de test.
- Le traceur exploite des règles géométriques mesurées sur les masques d'entraînement, sans aucune autre source de données.
