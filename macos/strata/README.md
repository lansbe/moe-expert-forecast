# Brancher le prédicteur dans Strata Metal

L’intégration expérimentale vise le chargement des experts depuis le SSD sur un Mac avec puce Apple. Elle intervient dans le vrai cache de [Strata](https://github.com/Niko1221/Strata/tree/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/metal). La simulation de l’app et ce module partagent le même prédicteur et la [règle de remplacement](../include/Policy.hpp).

## Construire et vérifier le moteur

Ces cibles facultatives demandent Git, les outils en ligne de commande de Xcode et CMake 3.24 ou ultérieur. Depuis la racine du fork, la commande suivante construit le moteur, teste les lecteurs puis crée une archive autonome.

```sh
make -C macos kit
```

Le premier lancement télécharge une sélection des sources de Strata à la révision `464a7bde8c67caf98a65a971fa8bc9856720941c` et les en-têtes [metal-cpp 26 d’Apple](https://developer.apple.com/metal/cpp/). Le [script](build.sh) vérifie la révision Git et la somme SHA-256 des en-têtes. Il applique le [correctif](strata.patch) dans `macos/build/strata/source`. Il ne touche à aucune autre installation de Strata et ne télécharge aucun GGUF.

| Commande depuis la racine | Ce qu’elle fait |
|---|---|
| `make -C macos strata` | Construit le moteur et vérifie quatre scénarios courts, dont la lecture anticipée |
| `make -C macos strata-test` | Ajoute la comparaison avec l’app sur les 1 395 fenêtres |
| `make -C macos kit` | Ajoute `macos/build/Strata-Metal-Mac.zip` avec les exécutables, les ressources Metal, le prédicteur, la trace et les licences |

Le moteur brut se trouve dans `macos/build/strata/bin/strata`. Pour le tester hors du dossier source, décompresse l’archive et double-clique sur `Tester.command` ou lance `./strata-forecast --test` dans le dossier décompressé.

## Ce que vérifie le test

Le test court crée un fichier temporaire. Chaque expert contient trois marques distinctes, une par fragment de poids. Le programme lit les marques dans les tampons Metal en passant par la table des emplacements de Strata. Il vérifie chaque accès, y compris quand les lectures anticipées s’exécutent en parallèle. Le démarrage sans profil dans les scénarios courts est volontaire.

Le test long rejoue le routage enregistré, avec le profil initial de Strata et 1 927 emplacements. Il utilise les mêmes états cachés que le simulateur et un remplissage en une passe. Les fréquences sont connues, l’ordre exact des jetons ne l’est pas. Les identifiants sont donc présentés dans l’ordre croissant par couche. Les lectures anticipées sont coupées pour la comparaison. Le test vérifie les compteurs **après chaque fenêtre** et le contenu de **5 410 080 fragments par mode**, répétitions comprises.

Ces tests couvrent la prédiction, le remplacement, les lectures concurrentes et l’adressage. La génération avec le modèle complet, les états produits en direct et l’effet sur le débit restent à mesurer. De petits fragments de quatre octets ne reproduisent pas la charge d’un vrai SSD.

## Essayer avec des poids déjà préparés

Le lanceur de l’archive attend, dans l’ordre, le dossier de pack Strata, le GGUF Metal réassemblé et le GGUF contenant la table PLE. Utilise un pack **Qwen3.8-Flash-Next UD-Q6_K_XL** préparé selon le [guide Mac de Strata](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/metal/setup_mac.py). Les fichiers d’origine représentent environ 169 Go à télécharger. Le réassemblage exige un espace disque supplémentaire important.

Ces exemples utilisent des identifiants de jetons de démonstration. Remplace les trois chemins et conserve le nom d’origine du GGUF.

```sh
PACK="/chemin/vers/packs/unsloth-ud-q6_k_xl"
GGUF="/chemin/vers/unsloth-ud-q6_k_xl-metal.gguf"
PLE="/chemin/vers/la-table-ple.gguf"
./strata-forecast "$PACK" "$GGUF" "$PLE" --tokens "1,2,3" --max-new 8
```

Le [lanceur](strata-forecast) active le chargement depuis le SSD, utilise un contexte de 4 096 jetons et sélectionne `shadow`. Le message `Mac forecast: first prediction complete` confirme qu’une fenêtre complète a été observée. Le moteur seul laisse le prédicteur éteint tant que `STRATA_MAC_FORECAST` ne pointe pas vers un fichier SECCF2.

| `STRATA_MAC_FORECAST_MODE` | Effet |
|---|---|
| `off` | Désactive le prédicteur |
| `shadow` | Calcule les scores et conserve les décisions de Strata |
| `apply` | Autorise le choix d’un autre emplacement en cas d’absence |

Pour comparer les modes, répète la même commande en la faisant précéder de `STRATA_MAC_FORECAST_MODE=off`, puis `STRATA_MAC_FORECAST_MODE=apply`. Vérifie les jetons obtenus et les octets réellement lus. Une mesure du débit doit inclure le coût des prédictions et plusieurs exécutions dans les mêmes conditions.

## Limites techniques

- Le prédicteur a appris les identifiants d’un seul modèle. Le module filtre le nom du fichier et les dimensions, sans authentifier les poids GGUF. Renommer un autre modèle ne le rend pas compatible.
- Le module traite le décodage séquentiel par fenêtres de 1 à 8 lignes, avec 48 couches et 10 experts parmi 512 par couche. Une fenêtre incomplète, un changement de requête ou une position discontinue empêche de réutiliser la prédiction précédente.
- Seuls les emplacements de la même classe de taille, présents dans la liste active, sans lecture en cours et libérés par le GPU sont candidats. Les lectures anticipées continuent d’utiliser la règle de Strata. Le module ne change ni le routeur ni le calcul des experts.
- Une erreur du prédicteur le désactive. Pour revenir au moteur sans intégration, il suffit d’omettre `MOE_FORECAST_DIR` lors d’une nouvelle configuration de Strata ou d’utiliser l’installation d’origine.
