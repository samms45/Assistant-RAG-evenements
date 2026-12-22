# Assistant RAG — Événements culturels (Puls-Events)

Assistant conversationnel qui répond en langage naturel à des questions sur des **événements culturels à Paris**, à partir d'une base **Open Agenda**. Système **RAG** (Retrieval-Augmented Generation) : il **cherche** les événements pertinents puis **rédige** une réponse ancrée dans ces événements (sans inventer), exposé via une **API REST**.

> Documentation technique complète (architecture, choix, résultats) : [`docs/rapport_technique_final.md`](docs/rapport_technique_final.md)

---

## Stack technique

| Rôle | Outil |
|---|---|
| Récupération des données | API Open Agenda (OpenDataSoft) |
| Embeddings + génération | Google Gemini (`gemini-embedding-001` + `gemini-3.5-flash-lite`) |
| Base vectorielle | Faiss |
| Orchestration RAG | LangChain |
| API REST | FastAPI + Uvicorn |
| Conteneurisation | Docker |
| Tests | pytest |
| Évaluation | Ragas |
| Intégration continue | GitHub Actions |
| Dépendances / environnement | uv |

---

## Prérequis

- **Python 3.11**
- **[uv](https://docs.astral.sh/uv/)** (gestion des dépendances)
- Une **clé API Google Gemini** (gratuite sur [Google AI Studio](https://aistudio.google.com/))

---

## Installation

```bash
# 1. Cloner le dépôt
git clone https://github.com/samms45/Assistant-RAG-evenements.git
cd Assistant-RAG-evenements

# 2. Installer les dépendances
uv sync

# 3. Configurer la clé API
#    copier le modèle, puis y mettre VOTRE clé Gemini
cp .env.example .env
#    éditer .env :  GOOGLE_API_KEY=votre_cle_ici
```

> **L'index Faiss est déjà commité** (`data/index_faiss/`) : rien à reconstruire pour démarrer. Voir [Données & index](#données--index) pour le reconstruire.

---

## Lancer en local

```bash
uv run uvicorn api.main:app --reload
```

- API : <http://127.0.0.1:8000>
- Documentation interactive (Swagger) : <http://127.0.0.1:8000/docs>

Exemple d'appel :
```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "des concerts de jazz à Paris ?"}'
```

---

## Lancer avec Docker

```bash
# Construire l'image
docker build -t assistant-rag .

# Lancer le conteneur (en passant la clé API)
docker run -p 8000:8000 -e GOOGLE_API_KEY=votre_cle_ici assistant-rag
```

L'API est alors disponible sur <http://127.0.0.1:8000/docs>.

---

## Données & index

Le projet fonctionne sur un **snapshot figé de 450 événements** (`apercu_450_propre.csv`) et son **index Faiss commité** (`data/index_faiss/`) → **réutilisables tels quels**.

Pour **reconstruire** à partir de l'API Open Agenda :

```bash
# 1. Récupérer + nettoyer les données (crée le snapshot CSV)
uv run python scripts/build_snapshot.py

# 2. Reconstruire l'index Faiss (nécessite la clé Gemini, ~4-5 min)
uv run python scripts/build_index.py
```

Ou, API lancée, appeler l'endpoint **`POST /rebuild`** (reconstruit puis recharge l'index sans redémarrer).

---

## Tests

**Tests unitaires** (ne nécessitent **ni clé API, ni API lancée**) :
```bash
uv run pytest
```

**Tests fonctionnels** (l'API doit tourner dans un autre terminal) :
```bash
# terminal 1 : lancer l'API
uv run uvicorn api.main:app --reload
# terminal 2 : lancer les tests d'intégration
uv run pytest -m integration
```

> Les tests fonctionnels sont marqués `integration` et **exclus par défaut**, pour que `pytest` reste lançable sans clé ni serveur.

---

## Endpoints

| Endpoint | Méthode | Rôle |
|---|---|---|
| `/statut` | GET | Vérifier que l'API tourne |
| `/ask` | POST | Poser une question → réponse du RAG |
| `/rebuild` | POST | Reconstruire l'index vectoriel |

Format `/ask` : requête `{"question": "..."}` → réponse `{"reponse": "..."}`.

---

## Évaluation & CI

La qualité des réponses est mesurée avec **Ragas** (fidélité au contexte, pertinence) sur un **jeu de test annoté** (`data/jeu_test_annote.csv`). Un pipeline **GitHub Actions** (`.github/workflows/ci.yml`) relance cette évaluation à chaque push, avec un seuil et l'archivage des résultats.

Détails et résultats : [`docs/rapport_technique_final.md`](docs/rapport_technique_final.md).
