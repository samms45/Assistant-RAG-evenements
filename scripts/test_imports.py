"""
Test des imports duprojet RAG.
Lancer :  uv run python scripts/test_imports.py
Si toutes les lignes affichent OK, l'environnement est pret.
"""

# Liste des imports a verifier : (description lisible, instruction d'import)
tests = [
    ("Faiss (base vectorielle)",       "import faiss"),
    ("FAISS via LangChain",            "from langchain_community.vectorstores import FAISS"),
    ("Embeddings Mistral (LangChain)", "from langchain_mistralai import MistralAIEmbeddings"),
    ("LLM Mistral (LangChain)",        "from langchain_mistralai import ChatMistralAI"),
    ("Chargement du .env",             "from dotenv import load_dotenv"),
    ("FastAPI",                        "import fastapi"),
    ("Pandas",                         "import pandas"),
    ("Requests",                       "import requests"),
]

erreurs = 0                                 # compteur d'imports qui echouent
for description, instruction in tests:      # on parcourt chaque import a tester
    try:
        exec(instruction)                   # execute reellement la ligne d'import
        print(f"OK   | {description}")       # pas d'erreur -> OK
    except Exception as e:                   # si l'import echoue, on capture l'erreur
        print(f"FAIL | {description} -> {type(e).__name__}: {e}")
        erreurs += 1                        # on compte l'echec

print("-" * 45)
if erreurs == 0:
    print("Environnement pret : tous les imports fonctionnent.")
else:
    print(f"{erreurs} import(s) en echec - verifiez l'installation.")