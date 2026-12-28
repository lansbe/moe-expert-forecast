#!/bin/sh
set -eu
cd "$(dirname "$0")"
echo "Test local de MoE Forecast et de Strata Metal"
echo "Les experts du modèle de langage sont remplacés par de petits blocs de test."
./strata-forecast --test
echo "Vérification réussie. Tu peux fermer cette fenêtre."
