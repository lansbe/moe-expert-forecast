# MoE Forecast pour Mac

Une app macOS en français pour voir comment un petit réseau anticipe les experts dont Qwen aura bientôt besoin. Le prédicteur tourne localement sur le GPU Apple avec **Metal** ou sur le CPU avec **Accelerate**. L’app compare les lectures simulées de deux caches à partir des mêmes [trois réponses enregistrées](data/README.md).

![Simulation de 1 395 fenêtres avec un cache de 8 Gio et le moteur Metal](docs/figures/mac-forecast.png)

## Ouvrir l’app

Sur un Mac avec puce Apple, macOS 15 ou version ultérieure et les outils en ligne de commande de Xcode, exécuter les commandes suivantes. Si les outils manquent, Apple propose leur installation avec `xcode-select --install`.

```sh
git clone https://github.com/lansbe/moe-expert-forecast.git
cd moe-expert-forecast
make -C macos app
open "macos/build/MoE Forecast.app"
```

Le premier calcul démarre à l’ouverture. Choisis une taille de cache, puis survole le graphique pour voir les deux compteurs. Tu peux exporter la progression en CSV. L’app est autonome une fois compilée. Elle utilise le prédicteur de 10 Mo inclus, sans serveur, compte ni téléchargement du modèle de langage.

## Que mesure le résultat ?

Avec un cache simulé de 8 Gio, le test Metal a compté **563 079 lectures avec prédiction contre 670 696 avec la règle classique**. Cela représente **16,0 % de lectures simulées en moins** pour les 1 334 639 accès de cet échantillon. La taille indiquée fixe le nombre d’experts dans la simulation. L’app ne réserve pas 8 Gio de mémoire.

La règle de remplacement a été choisie sur ce même échantillon. Les résultats ne permettent pas de déduire un débit en jetons par seconde. Le modèle de langage complet n’a pas été testé dans ce portage. Les mesures NVIDIA publiées par l’auteur concernent son moteur CUDA.

## Aller plus loin

- [Guide Mac](macos/README.md) pour le programme en ligne de commande, les tests de concordance avec NumPy, l’API C et l’entraînement PyTorch sur MPS.
- [Intégration expérimentale dans Strata Metal](macos/strata/README.md) pour tester les lecteurs du moteur et utiliser, au choix, un pack Qwen3.8-Flash-Next UD-Q6_K_XL déjà préparé.
- [Présentation originale en anglais](README.upstream.md), [fonctionnement du réseau](docs/HOW_IT_WORKS.md) et [fiche du prédicteur](models/README.md).

Ce fork conserve [le projet de Filip Požar](https://github.com/grdi1/moe-expert-forecast), ses poids, sa trace et sa [licence MIT](LICENSE). L’intégration optionnelle utilise [Strata de Niko1221 et ses contributeurs](https://github.com/Niko1221/Strata) sous [licence MIT](macos/strata/LICENSE.Strata).
