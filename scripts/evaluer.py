"""
Évaluation du RAG — Étape 2 : faire passer l'examen au bot.

Lit le jeu de test annoté, pose chaque question à repondre(), et sauvegarde
les réponses du bot dans un NOUVEAU fichier (le corrigé reste intact).
Résultat : un CSV prêt pour la classification manuelle (étape 3).
"""
import logging
import sys
from pathlib import Path

import pandas as pd

# --- rendre le package src importable quand on lance depuis la racine ---
RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

# --- couper les logs techniques (httpx...) pour un affichage lisible ---
logging.basicConfig(level=logging.WARNING)

from src.rag import repondre          # import APRÈS le sys.path

ENTREE = "data/jeu_test_annote.csv"          # le corrigé (questions + réponses attendues)
SORTIE = "data/evaluation_resultats.csv"     # les résultats (nouveau fichier)


def main():
    # 1) Lire le jeu annoté
    df = pd.read_csv(ENTREE, sep=";")
    print(f"{len(df)} questions chargées depuis {ENTREE}\n")

    # 2) Poser chaque question au bot (avec indicateur de progression)
    reponses = []
    for i, question in enumerate(df["question"], start=1):
        print(f"q{i}/{len(df)} : {question}")
        try:
            reponses.append(repondre(question))
        except Exception as e:
            # une question qui échoue (réseau, quota) ne casse pas tout le run
            reponses.append(f"ERREUR : {e}")

    # 3) Ajouter la réponse du bot + 2 colonnes vides à remplir à la main (étape 3)
    df["reponse_bot"] = reponses
    df["classification"] = ""     # correcte / partielle / incorrecte
    df["commentaire"] = ""        # pourquoi (facultatif)

    # 4) Sauvegarder dans un NOUVEAU fichier (le corrigé d'origine reste intact)
    df.to_csv(SORTIE, sep=";", index=False)
    print(f"\nTerminé ! Résultats écrits dans {SORTIE}")


if __name__ == "__main__":
    main()