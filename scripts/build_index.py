"""
Lanceur de l'indexation — reconstruit l'index Faiss à partir du snapshot propre.

POINT D'ENTRÉE. On le lance en une commande :
    python scripts/build_index.py
Il enchaîne : charger le snapshot -> construire les documents -> vectoriser + indexer
-> sauvegarder l'index.
"""

# --- Bloc 1 : rendre le dossier src/ visible pour l'import ---
import sys
import os
import logging
import pandas as pd

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)

from src.indexation import construire_documents, vectoriser_et_indexer, sauvegarder_index


# --- Bloc 2 : configurer les logs (le lanceur est l'APPLICATION) ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


# --- Bloc 3 : l'orchestration (le main) ---
def main():
    """Enchaîne : charger -> documents -> vectoriser + indexer -> sauvegarder."""
    df = pd.read_csv("data/processed/evenements_paris_propre.csv", sep=";").fillna("")
    documents = construire_documents(df)            # 1. DataFrame -> Documents
    vectorstore = vectoriser_et_indexer(documents)  # 2. vectorise + construit l'index (~5 min)
    sauvegarder_index(vectorstore)                  # 3. écrit data/index_faiss/ sur le disque
    print("Terminé !")


# --- Bloc 4 : le garde-barrière ---
if __name__ == "__main__":
    main()