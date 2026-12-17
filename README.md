# Défi Pathfinder — équipe Pronote team

Segmentation du serpent relié au disque (Défi IA, Master MAS, Rennes 2).

**Meilleur résultat : Dice 0,9846 en validation** (500 images) et **0,9863 sur le test public**, avec le script `train_d4.py`.

## Méthode en bref

1. **Proposition sans apprentissage.** Le disque est localisé au maximum de la transformée de distance des pixels allumés (seuil 127). On dilate l'image seuillée avec un carré 9×9 (dilatation d = 4), on garde la composante connexe qui contient le disque, puis seulement les pixels allumés de cette composante. Cette « candidate » contient tout le bon serpent, plus des distracteurs qui y sont soudés.
2. **Élagage par réseau.** Un U-Net à 6 niveaux (8,4 M paramètres) reçoit 3 canaux (image, disque, candidate) et apprend à retirer les distracteurs. La BCE est calculée sur les pixels de la candidate seulement, plus un Dice « soft », et la sortie est multipliée par la candidate.
3. **Inférence.** Moyenne sur les 8 symétries du carré (TTA), puis on garde la composante reliée au disque.

Le détail de la démarche et des diagnostics se trouve dans le rapport.

## Fichiers

| Fichier | Rôle |
| --- | --- |
| `pathfinder_data.py` | Chargeur fourni par le défi (téléchargement, métrique, écriture de la soumission) |
| `train_d4.py` | **Pipeline du meilleur modèle** : candidates, entraînement, choix du post-traitement, soumission |
| `train_d4_hard.py` | Variante testée : tirage préférentiel des images difficiles (pas retenue) |
| `pf_common.py` | Fonctions communes pour l'analyse et la combinaison de modèles (non nécessaire pour reproduire la soumission) |

## Installation

Python 3.10 ou plus récent, avec :

```
pip install numpy scipy torch
```

PyTorch doit être installé avec le support CUDA. Le script utilise le format bf16 : il faut un GPU qui le gère (NVIDIA Ampere ou plus récent, par exemple A100, L4, RTX 30xx).

## Reproduire la meilleure soumission

Placer `train_d4.py` et `pathfinder_data.py` dans le même dossier, puis :

```
python train_d4.py 60
```

L'argument est le nombre d'époques (60 par défaut).

Le script :

1. télécharge les données dans `./data` au premier lancement (environ 90 Mo) ;
2. prépare les candidates des 5 000 images d'entraînement et des 2 000 images de test (environ 3 min 30) ;
3. entraîne le modèle en gardant la meilleure époque sur la validation ;
4. choisit le post-traitement (dilatation 4, 5 ou 8) sur la validation ;
5. écrit la soumission.

Pour lancer en arrière-plan et garder un journal :

```
nohup python train_d4.py 60 > train_d4.log 2>&1 &
```

### Où sont écrits les fichiers

Si un dossier `../bucket` existe, le modèle et la soumission y sont écrits ; sinon, dans le dossier courant :

- `elagage_d4_best.pt` : poids du meilleur modèle ;
- `submission_d4.zip` : soumission pour les 2 000 images de test.

## Matériel et durée

| Élément | Valeur |
| --- | --- |
| GPU | NVIDIA L4, 24 Go (environ 17 Go utilisés avec des batchs de 16) |
| RAM | 31 Go disponibles (environ 6 Go utilisés au maximum) |
| Durée d'une époque | environ 188 s |
| Durée totale | environ 3 h 20 pour 60 époques |

Avec un GPU de 16 Go, réduire `BS = 16` à `BS = 8` au début du script.

## Protocole d'évaluation

- Découpage fixe : 4 500 images d'entraînement, 500 de validation (`np.random.default_rng(0)`), identique à celui du notebook de démarrage.
- Métrique : Dice moyen par image (`dice_score` de `pathfinder_data.py`).

## Résultats

| Modèle | Dice validation | Dice test public |
| --- | --- | --- |
| U-Net du notebook de démarrage (5 époques) | 0,644 | — |
| Candidate seule, sans réseau (dilatation 3) | 0,779 | — |
| Élagage, dilatation 3, 60 époques | 0,953 | 0,961 |
| Élagage, dilatation 4, 60 époques (1er run) | 0,977 | 0,982 |
| **Élagage, dilatation 4, 60 époques (2e run)** | **0,985** | **0,986** |
| Variante avec images difficiles (`train_d4_hard.py`) | 0,981 | — |
| Combinaison des deux modèles dilatation 4 | 0,984 | — |

### Variabilité entre deux entraînements

Aucune graine n'est fixée pour l'initialisation du réseau ni pour l'ordre des batchs. Deux lancements identiques de `train_d4.py` ont donné 0,9767 et 0,9846 en validation. Un nouveau lancement donne donc un modèle de même niveau, mais pas identique au bit près ; le découpage entraînement / validation, lui, est fixe.

## Respect du règlement

- Seules les données fournies par le défi ont servi à l'entraînement.
- Aucun modèle pré-entraîné n'est utilisé.
- Aucune annotation manuelle du jeu de test.
