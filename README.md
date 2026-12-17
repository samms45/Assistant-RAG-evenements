# Assistant RAG — Événements culturels (Puls-Events)

POC d'un assistant intelligent qui répond en langage naturel à des questions sur des
événements culturels (Paris / Île-de-France), à partir de l'API **Open Agenda**,
via un système **RAG** (Retrieval-Augmented Generation).

## Objectif
Démontrer qu'un chatbot peut s'appuyer sur une base d'événements à jour pour fournir
des réponses fiables et sourcées, **sans réentraîner le modèle**.

## Stack technique
| Rôle | Outil |
|------|-------|
| Orchestration RAG | LangChain |
| Embeddings + génération | Gemini (`langchain-google-genai`) |
| Base vectorielle | Faiss (`faiss-cpu`) |
| API REST | FastAPI + Uvicorn |
| Conteneurisation | Docker |
| Données | Open Agenda (API), pandas, requests |
| Dépendances | uv |
| Secrets | python-dotenv (`.env`) |
| Tests / évaluation | pytest, Ragas |

## Structure du projet
​```
Assistant-RAG-evenements/
├── api/          # API REST (FastAPI) : /statut, /ask, /rebuild
├── src/          # moteur RAG : rag.py, indexation.py, data_preparation.py
├── scripts/      # build snapshot/index, chatbot CLI, évaluation
├── tests/        # tests unitaires (pytest)
├── data/         # index Faiss + jeu de test annoté
├── docs/         # rapport technique, schémas
├── Dockerfile / .dockerignore
├── .env.example  # modèle de .env (sans secret)
├── pyproject.toml / uv.lock   # dépendances (source de vérité)
├── requirements.txt           # dépendances (version lisible, pour Docker)
└── README.md
​```

## Prérequis
- Python ≥ 3.11 et [uv](https://docs.astral.sh/uv/)
- Docker (pour le lancement conteneurisé)
- Une clé API **Gemini** (Google AI Studio)

## Installation
​```bash
# 1. Cloner
git clone https://github.com/samms45/Assistant-RAG-evenements.git
cd Assistant-RAG-evenements

# 2. Dépendances (uv recrée le .venv avec les versions exactes)
uv sync

# 3. Clé API : copier .env.example en .env, puis renseigner GOOGLE_API_KEY

# 4. Vérifier l'environnement
uv run python scripts/test_imports.py

# 5. (si l'index n'est pas présent) construire l'index Faiss
uv run python scripts/build_index.py
​```

## Lancer en local
​```bash
uv run uvicorn api.main:app --reload
​```
API : http://localhost:8000 · doc interactive (Swagger) : http://localhost:8000/docs

## Lancer avec Docker
​```bash
docker build -t assistant-rag .
docker run -p 8000:8000 -e GOOGLE_API_KEY=ta_cle assistant-rag
​```

## Endpoints
| Méthode | Route | Rôle |
|---|---|---|
| GET | `/statut` | vérifier que l'API tourne |
| POST | `/ask` | poser une question → réponse générée |
| POST | `/rebuild` | reconstruire l'index vectoriel |
| GET | `/docs` | documentation Swagger (auto) |

Exemple :
​```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d "{\"question\": \"des concerts de jazz à Paris ?\"}"
​```

## Tests
​```bash
uv run pytest -m "not integration"   # tests unitaires (rapides)
uv run pytest -m integration         # test d'intégration (vrai appel API)
uv run python api_test.py            # test fonctionnel (serveur lancé requis)
​```

## Étapes du projet
1. Environnement (uv, structure, secrets)
2. Pré-processing des données Open Agenda
3. Base vectorielle Faiss
4. Intégration LangChain (RAG)
5. API REST (FastAPI)
6. Conteneurisation (Docker) + démo