"""
Lanceur du projet — reconstruit le snapshot d'événements culturels.

POINT D'ENTRÉE du projet. On le lance en une commande :
    python scripts/build_snapshot.py
Il enchaîne les 3 briques de src/data_preparation.py :
    récupérer  ->  nettoyer  ->  sauvegarder
"""

# --- Bloc 1 : rendre le dossier src/ visible pour l'import ---
import sys
import os
import logging

# On ajoute la racine du projet au chemin de recherche de Python.
# Sinon "import src..." échoue quand on lance depuis le dossier scripts/.
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from src.data_preparation import recuperer_evenements, nettoyer, sauvegarder


# --- Bloc 2 : configurer les logs (le lanceur est l'APPLICATION) ---
# "les bibliothèques loggent, les applications configurent" :
# src/ se contente de logger ; c'est ICI qu'on décide de l'affichage.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


# --- Bloc 3 : l'orchestration (le main) ---
def main():
    """Enchaîne les 3 étapes dans l'ordre, puis sauvegarde le résultat."""
    df = recuperer_evenements()   # 1. récupère depuis l'API Open Agenda
    df = nettoyer(df)             # 2. nettoie le texte et les colonnes
    sauvegarder(df)              # 3. écrit le CSV figé sur le disque
    print("Terminé !")


# --- Bloc 4 : le garde-barrière ---
# Lance main() SEULEMENT si on exécute ce fichier directement
# (et pas si quelqu'un l'importe).
if __name__ == "__main__":
    main()