"""
Chatbot RAG en ligne de commande (Étape 4 - Partie C).

Interface simple : une boucle lit une question, appelle le moteur RAG (repondre)
et affiche la réponse, jusqu'à ce que l'utilisateur quitte.
Le "cerveau" reste dans src/rag.py ; ce script n'est que l'enveloppe.
"""
import logging
import sys
from pathlib import Path

# --- rendre le package src importable quand on lance depuis la racine ---
RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

# --- UX : couper les logs techniques (httpx...) pour un affichage lisible ---
logging.basicConfig(level=logging.WARNING)

from src.rag import repondre          # import APRÈS le sys.path (sinon introuvable)

SORTIES = {"quit", "exit", "q"}       # mots qui font quitter la boucle


def main():
    # 1) Accueil (affiché une fois)
    print("\n🎭  Assistant événements culturels — Paris")
    print("    Pose ta question. Tape 'quit' (ou Ctrl+C) pour sortir.\n")

    # 2) La boucle : on répond tant que l'utilisateur ne quitte pas
    while True:
        try:
            question = input("Toi > ").strip()
        except (KeyboardInterrupt, EOFError):
            # Ctrl+C / Ctrl+D : on sort proprement, sans grosse erreur rouge
            print("\n\nÀ bientôt ! ")
            break

        if not question:              # ligne vide -> on redemande, on ne quitte pas
            continue
        if question.lower() in SORTIES:
            print("\nÀ bientôt ! ")
            break

        # --- le moteur RAG fait tout le travail : R -> A -> G ---
        try:
            reponse = repondre(question)
        except Exception as e:
            # une question qui échoue (ex. coupure réseau) ne tue pas la session
            print(f"\n  Une erreur est survenue : {e}\n")
            continue

        print(f"\nAssistant >\n{reponse}\n")


if __name__ == "__main__":
    main()