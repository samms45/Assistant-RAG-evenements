# Assistant RAG — Événements culturels (Puls-Events)

POC d'un assistant intelligent qui répond en langage naturel à des questions sur des événements culturels (Île-de-France), à partir de l'API **Open Agenda**, via un système **RAG** (Retrieval-Augmented Generation).

## Objectif

Démontrer qu'un chatbot peut s'appuyer sur une base d'événements à jour pour fournir des réponses fiables et sourcées, sans réentraîner le modèle.

## Stack technique

| Rôle | Outil |
|------|-------|
| Orchestration RAG | LangChain |
| Embeddings + génération | Mistral (`langchain-mistralai`) |
| Base vectorielle | Faiss (`faiss-cpu`) |
| API REST | FastAPI + Uvicorn |
| Données | Open Agenda (API), pandas, requests |
| Dépendances | uv |
| Secrets | python-dotenv (`.env`) |
| Tests | pytest |

## Structure du projet

```
Assistant-RAG-evenements/
├── api/          # API REST (FastAPI) : /ask, /rebuild, /metadata, /health
├── scripts/      # récupération, nettoyage, indexation, test_imports.py
├── src/          # modules réutilisables (data_loader, vector_store, config...)
├── tests/        # tests unitaires (pytest)
├── data/         # données et index Faiss (non versionnés)
├── docs/         # rapport technique, schémas
├── .env.example  # modèle de .env (sans secret)
├── pyproject.toml / uv.lock   # dépendances (source de vérité)
├── requirements.txt           # dépendances (version lisible)
└── README.md
```

## Prérequis

- Python ≥ 3.11
- [uv](https://docs.astral.sh/uv/) installé
- Une clé API Mistral

## Installation (reproduction)

```bash
# 1. Cloner le dépôt
git clone https://github.com/samms45/Assistant-RAG-evenements.git
cd Assistant-RAG-evenements

# 2. Installer les dépendances (uv recrée le .venv avec les versions exactes)
uv sync
#    Derrière un proxy d'entreprise (inspection SSL) : uv sync --native-tls

# 3. Configurer la clé API
#    Copier .env.example en .env, puis y renseigner votre clé Mistral

# 4. Vérifier l'environnement
uv run python scripts/test_imports.py
```

## Étapes du projet

1. Configurer l'environnement *(fait)*
2. Pré-processing des données Open Agenda
3. Base vectorielle Faiss
4. Intégration LangChain (RAG)
5. API REST (FastAPI)
6. Conteneurisation (Docker) + démo