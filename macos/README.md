# Guide Mac

**Prérequis pour compiler** — Mac avec puce Apple, macOS 15 ou ultérieur, outils en ligne de commande de Xcode avec Swift 6 et SDK macOS 15 ou ultérieur. Les commandes partent de la racine du dépôt. La construction utilise le Python 3 fourni par les outils Apple pour lire l’échantillon avec la bibliothèque standard. L’app et le programme natif fonctionnent ensuite sans Python.

## Lancer l’expérience

```sh
make -C macos app
open "macos/build/MoE Forecast.app"
```

Le mode **Auto** essaie Metal à l’ouverture, puis Accelerate si l’initialisation de Metal échoue. **Metal** exige le GPU. **CPU** force Accelerate. Les choix du cache ou du moteur démarrent un nouveau calcul. ⌘R permet de l’arrêter ou de le relancer. ⌘S enregistre un CSV une fois l’essai terminé. Les mesures et les poids restent sur le Mac. La signature ad hoc convient à une compilation locale. Le paquet n’a pas été notarié par Apple.

Pour lancer le même calcul dans Terminal et obtenir une ligne JSON, utilise `make -C macos run`. Pour préciser le moteur et le nombre d’emplacements, lance directement le programme.

```sh
make -C macos cli
macos/build/moe-replay models/qwen3.8-flash-next-q6_k_xl.seccf2.bin \
    macos/build/sample.trace metal 1927
```

Le programme accepte `auto`, `metal` ou `accelerate` et de 512 à 24 576 emplacements. Le champ `mean_prediction_ms` mesure le travail moyen du prédicteur et du calcul des priorités. Le temps total `replay_ms` inclut aussi la lecture de la trace et la simulation des deux caches. Ce temps dépend de la machine et des autres tâches en cours.

## Interpréter les compteurs

L’[échantillon](../data/README.md) contient trois réponses et quatre débuts de requête. Pour chaque couche et chaque fenêtre, un accès est compté par expert distinct. Une absence compte pour un chargement en mémoire. Le coût réel peut couvrir plusieurs opérations sur le SSD. Le test suppose des tailles égales pour les 24 576 experts et une taille totale approximative de 102 Gio. Le nombre d’emplacements vaut `floor(24576 × budget_Gio / 102)`. Ce budget est simulé.

| Cache | Emplacements | Lectures classiques | Avec prédiction | Réduction |
|---:|---:|---:|---:|---:|
| 4 Gio | 963 | 1 143 487 | 804 226 | 29,7 % |
| 8 Gio | 1 927 | 670 696 | 563 079 | 16,0 % |
| 12 Gio | 2 891 | 503 858 | 415 375 | 17,6 % |
| 16 Gio | 3 855 | 386 212 | 316 546 | 18,0 % |
| 20 Gio | 4 818 | 301 985 | 246 408 | 18,4 % |

Résultats observés avec Metal et Accelerate sur un Mac. Des différences d’arrondi peuvent modifier certains choix. Les paramètres de remplacement ont été choisis sur cette trace. Il faudra d’autres enregistrements et une mesure sur un modèle complet pour estimer les gains en usage courant.

Les deux caches démarrent avec les mêmes experts populaires. La règle classique remplace le moins récemment utilisé (LRU). La [règle avec prédiction](include/Policy.hpp) compare ce candidat à un groupe tournant de 32 emplacements. Elle conserve de préférence les experts dont le score `R1 + 0,5 × R2 + 0,125 × R3` est élevé. Chaque terme compte les utilisations attendues dans une plage de fenêtres à venir. Une couche garde ses experts actifs jusqu’à la fin de ses accès. La première fenêtre de chaque requête utilise LRU. Les scores de la fenêtre courante ne sont disponibles que pour la suivante.

Le simulateur ne modélise ni les lectures anticipées ni les files d’attente du SSD. L’[adaptateur Strata](strata/README.md) applique la politique au cache de chargement à la demande du moteur. Il conserve ses protections pour le GPU et les lectures en cours.

## Vérifier le portage

```sh
make -C macos test
```

Cette cible compile et vérifie l’app, produit deux aperçus dans `macos/build`, contrôle le CSV, vérifie le scénario où tout tient en cache et rejette des traces tronquées ou incohérentes. La [conversion](pack_sample.py) accepte uniquement le fichier NPZ d’origine vérifié par SHA-256.

Le code Python reste facultatif. Utilise un Python arm64 de version 3.10 ou ultérieure. Dans un environnement virtuel, les commandes suivantes comparent la sortie native à la référence NumPy.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e . pytest
make -C macos lib
MF_FULL_PARITY=1 python -m pytest -qs tests/test_macos.py
python -m expert_forecast.simulate --backend metal
```

Sans PyTorch les tests d’entraînement sont ignorés. La comparaison complète couvre 137 134 080 valeurs par moteur, avec une erreur absolue maximale observée inférieure à 0,00006. Le module `simulate` garde les scénarios de cartes graphiques et de transferts du projet d’origine. Le choix du moteur y change uniquement le calcul des prévisions. Pour mesurer le cache simulé du Mac, utilise `moe-replay` ou l’app.

## Réutiliser le prédicteur

L’[interface C](include/Forecast.h) et la [classe Python](../expert_forecast/macos.py) utilisent une session par flux séquentiel. Le modèle pris en charge est SECCF2 v2 avec FiLM, 48 couches, 512 experts par couche et un état caché de 2 560 valeurs. Le chargeur natif contrôle la géométrie et les empreintes SHA-256 des tenseurs. Le format est décrit dans la [fiche du modèle](../models/README.md).

```python
from expert_forecast.macos import MacForecaster
from expert_forecast.simulate import MODEL, SAMPLE
from expert_forecast.trace import Trace

trace = Trace.load(SAMPLE)
with MacForecaster(MODEL, "auto") as model:
    model.update(trace.window(0))
    print(model.backend, model.forecast().shape)  # (24576, 4)
```

Le moteur Metal prépare l’historique et les projections du contexte avec Accelerate, puis exécute les trois couches du réseau et les activations dans un tampon de commandes Metal. Accelerate peut aussi calculer le réseau complet sur CPU.

## Vérifier l’entraînement avec PyTorch sur MPS

Avec `--device auto`, PyTorch utilise CUDA s’il est disponible, puis MPS, puis le CPU. Le réglage MPS utilise huit flux par défaut. Après `make -C macos strata` pour obtenir le profil d’experts compatible, cet essai court vérifie l’entraînement, la validation et l’export dans un dossier séparé.

```sh
python -m pip install -e '.[train]'
PROFILE=macos/build/strata/source/terminal/data/expert-profile.bin
python -m expert_forecast.train data/sample_trace.npz --profile "$PROFILE" \
    --device mps --out runs/mac-test --steps 4 --eval-every 2 --warm 128
python -m expert_forecast.export runs/mac-test/best.pt --profile "$PROFILE" \
    --out runs/mac-test/forecaster.bin
python -m pytest -q
```

Quatre étapes sur trois réponses servent seulement à valider le parcours. L’app continue d’utiliser les poids d’origine. Pour nettoyer les fichiers générés par Make, `make -C macos clean` supprime le dossier `macos/build`, y compris la copie locale de Strata.
