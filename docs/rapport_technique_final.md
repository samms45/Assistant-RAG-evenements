# Rapport technique — Assistant intelligent de recommandation d'événements culturels

Projet RAG — Puls-Events · POC

---

## 1. Objectifs du projet

**Contexte.** Puls-Events souhaite aider ses utilisateurs à découvrir des événements culturels à Paris (concerts, expositions, spectacles…) à travers un **assistant conversationnel** capable de répondre à des questions en langage naturel.

**Problématique — pourquoi un système RAG ?** Un LLM seul ne connaît pas les événements locaux à jour et peut **inventer** des réponses (hallucinations). Le RAG (*Retrieval-Augmented Generation*) résout ce problème en **ancrant** chaque réponse dans une base de données réelle : le système va d'abord **chercher** les événements pertinents, puis **rédige** la réponse uniquement à partir de ceux-ci. Les réponses sont ainsi **fiables et sourcées**.

**Objectif du POC.** Démontrer la faisabilité technique d'un assistant RAG qui :
- répond à des questions sur des événements **sans rien inventer**,
- s'appuie sur des données réelles (API Open Agenda),
- est **exposé via une API REST** réutilisable par d'autres services.

**Périmètre.**
- Zone géographique : **Paris / Île-de-France**.
- Données : **API Open Agenda**, snapshot figé de **450 événements** (`apercu_450_propre.csv`).
- Nature : **preuve de concept** (POC), pas une mise en production.

---

## 2. Architecture du système

Le système repose sur **deux pipelines** complémentaires : une **indexation hors-ligne** (préparée une seule fois) et une **interrogation en ligne** (à chaque question).

### Schéma global — interrogation (R · A · G) et API

![Schéma logique du système RAG](images/schema_architecture_rag.png)

À chaque question : l'**API** reçoit la requête et déclenche la fonction `repondre()`, qui enchaîne les trois étapes du RAG — **R**etrieval, **A**ugmented, **G**eneration — avant de renvoyer la réponse.

### Schéma — indexation (hors-ligne)

![Pipeline d'indexation](images/schema_indexation.png)

### Rôle de chaque composant

| Composant | Où (fichier / techno) | Rôle |
|---|---|---|
| **Source** | API Open Agenda (externe) | Événements culturels bruts |
| **Nettoyage** | `data_preparation.py` | Filtre, normalise → CSV propre |
| **Documents / chunking** | `indexation.py` | 1 événement = 1 document (chunk) |
| **Embeddings** | `gemini-embedding-001` | Convertit textes et questions en vecteurs |
| **Index vectoriel (R)** | Faiss — `data/index_faiss` | Recherche par similarité cosinus |
| **Retriever (R)** | `rag.py` | Récupère les `k = 5` événements les plus proches |
| **Prompt d'ancrage (A)** | `rag.py` | Contexte + question + consignes anti-hallucination |
| **LLM (G)** | `gemini-3.5-flash-lite` — `rag.py` | Rédige la réponse à partir du seul contexte |
| **Orchestration** | **LangChain** — `indexation.py` + `rag.py` | Relie embeddings, retriever, prompt et LLM (la chaîne R→A→G) |
| **API REST** | FastAPI — `api/main.py` | Expose le système via des endpoints |
| **Conteneurisation** | Docker — `Dockerfile` | Lancement reproductible |

### Technologies utilisées

| Technologie | Sert à |
|---|---|
| **Python** | Langage du projet |
| **LangChain** | Orchestrer la chaîne RAG (embeddings, retriever, prompt, LLM) |
| **Google Gemini** | Embeddings (vecteurs) + génération (réponses) |
| **Faiss** | Base vectorielle : recherche par similarité |
| **FastAPI** | Exposer le système via une API REST |
| **Uvicorn** | Serveur qui fait tourner l'API |
| **Docker** | Conteneuriser l'app (lancement reproductible) |
| **Ragas** | Évaluer la qualité des réponses |
| **GitHub Actions** | Intégration continue (CI) |
| **pytest** | Lancer les tests unitaires |
| **uv** | Gérer les dépendances et l'environnement |

---

## 3. Préparation et vectorisation des données

### Source et périmètre

Les événements proviennent de l'**API Open Agenda**, via le portail OpenDataSoft (dataset `evenements-publics-openagenda`, endpoint `/records`). L'extraction (`recuperer_evenements`) applique **deux filtres** :
- `firstdate_begin >= now()` → **uniquement les événements à venir** ;
- `location_city = Paris` → **uniquement Paris**.
La récupération se fait par **pagination** (paquets de 100) jusqu'à tout avoir.

*Pourquoi ces filtres* : cibler exactement l'usage — recommander des événements **à venir à Paris** — et éviter d'indexer du bruit (événements passés, autres villes).

### Pourquoi un snapshot figé (et pourquoi 450)

Comme on ne garde que les événements **à venir**, la liste est une **cible mouvante** : elle change **tous les jours** (des événements passent, d'autres arrivent). Interroger l'API en direct à chaque exécution donnerait donc des **résultats différents d'un jour à l'autre**.

On **gèle** donc un instantané : `nettoyer(..., nb_max=450)` trie les événements par **date croissante**, dédoublonne, et conserve les **450 plus proches** → sauvegardés dans `evenements_paris_propre.csv` (`apercu_450_propre.csv`).

**L'intérêt du snapshot :**
1. **Reproductibilité** — mêmes données → mêmes réponses → le **jeu de test annoté reste valable** dans le temps.
2. **Indépendance réseau** — le système tourne même si l'API Open Agenda est lente ou indisponible le jour de la démo.
3. **Coût / quota maîtrisés** — on ne vectorise les 450 événements **qu'une seule fois**, pas à chaque exécution (embeddings gratuits limités).
4. **Index cohérent** — l'index Faiss commité correspond **exactement** à ce snapshot.

**Pourquoi 450** : un plafond volontaire (`head(450)`) — assez pour être **représentatif**, assez petit pour rester **rapide à reconstruire** et **dans le quota gratuit** d'embeddings.

### Nettoyage (ce qui est réellement fait)

La fonction `nettoyer()` enchaîne :
1. **Sélection + renommage** : on garde 13 colonnes utiles et on les renomme en français (Titre, Description, Description longue, Mots clés, Première/Dernière date, Nom du lieu, Adresse, Arrondissement, Ville, Détail des conditions, Agenda d'origine, Identifiant).
2. **Tri par date + dédoublonnage** par identifiant, puis `head(450)`.
3. **Mots-clés** : conversion liste → texte (`"a, b, c"`).
4. **Nettoyage du texte** : vides → `""`, retrait des **balises HTML**, décodage des **entités HTML** (`&amp;` → `&`), normalisation des espaces.
5. **Réparation d'encodage** : `ftfy.fix_text` répare les **accents cassés**.
6. **Filtre qualité** : suppression des événements dont le texte (Titre + Description + Description longue + Mots clés) fait **moins de 30 caractères** → on écarte les fiches trop vides pour être vectorisées utilement.

### Chunking — 1 événement = 1 document (chunk)

Chaque événement devient **un document LangChain** :
- le **texte vectorisé** (`page_content`) = **Titre + Description + Mots-clés** ;
- **1 événement = 1 document** : on ne découpe pas un événement et on **ne fusionne pas** plusieurs événements → chaque réponse est traçable vers **un** événement source.

*Justification* : un événement est court et cohérent → inutile de le découper (pas de recouvrement) ; le couper risquerait de séparer la date/le lieu du titre. Stratégie adaptée aux textes courts ; à revoir pour des documents longs (voir § 8).

### Métadonnées (ce n'est pas une agrégation)

Pour chaque document, on **sépare** deux choses :
- le **texte** envoyé à l'embedding (`page_content`, ci-dessus) ;
- les **métadonnées structurées** (`metadata`) — **date, lieu, adresse, arrondissement, identifiant…** — stockées **à part**, attachées au vecteur, **ni vectorisées, ni fusionnées** dans le texte.

Ce n'est donc **pas une agrégation** : on ne regroupe pas les événements entre eux, et on ne mélange pas texte et champs structurés. Les métadonnées servent ensuite à **enrichir la réponse** (citer la date et le lieu) et à la **traçabilité**. Le champ « Agenda d'origine (titre) » est exclu des métadonnées.

### Embedding

- **Modèle** : `gemini-embedding-001`.
- **Dimensionnalité** : 3072 (valeur par défaut de `gemini-embedding-001`) — *à confirmer précisément via `vectorstore.index.d`*.
- **Normalisation** : vecteurs **normalisés (L2)** → recherche Faiss par **similarité cosinus**.
- **Logique de batch** : envoi **par lots de 90** documents, **pause de 61 s** entre chaque lot pour respecter le **quota gratuit** d'embeddings → pour 450 événements = **5 lots**, soit ~4 pauses ≈ **4 à 5 minutes** au total.

---

## 4. Choix du modèle NLP

### Modèles retenus

Le projet s'appuie sur **deux modèles Google Gemini**, pour une pile cohérente :
- **Embeddings** : `gemini-embedding-001` — vectorisation des documents et des questions (pipeline détaillé en **§ 3**).
- **Génération (LLM de chat)** : `gemini-3.5-flash-lite` — c'est lui qui **rédige la réponse finale** à partir du contexte récupéré.

### Pourquoi Gemini (et pourquoi pas Mistral)

L'énoncé OpenClassrooms suggère **Mistral**, mais le choix s'est porté sur **Gemini** — un choix **assumé et validé par le tuteur** — pour quatre raisons :
- **Palier gratuit suffisant** : accès gratuit aux embeddings et à la génération, adapté à un POC.
- **Pile unifiée** : embeddings **et** génération chez le même fournisseur → une seule clé, une seule logique de quota, une cohérence embeddings/LLM.
- **Compatibilité LangChain** : intégrations natives (`langchain-google-genai`) pour les embeddings, le vectorstore et le chat → peu de code de liaison.
- **Léger et rapide** : `flash-lite` avec `reasoning_effort="low"` → réponses rapides, adaptées à une API interactive.

Le reste de l'architecture (Faiss, LangChain, API) est **indépendant du fournisseur** : passer à Mistral plus tard ne changerait que les classes d'embeddings et de LLM.

### Prompting — le prompt d'ancrage

La fiabilité « anti-hallucination » vient **du prompt**, pas de Faiss. Le prompt impose au LLM de :
- répondre **uniquement** à partir des événements fournis en contexte ;
- **citer la date et le lieu** de chaque événement ;
- **dire clairement quand aucun événement ne correspond**, sans rien inventer.

**Où le prompt agit dans la chaîne.** Le prompt se construit en **deux temps**, tous deux dans l'étape **A** :
1. *définir* le gabarit — `ChatPromptTemplate.from_template(...)` : le texte à trous + les consignes ;
2. *remplir* les trous `{contexte}` et `{question}` — `format_messages(...)` injecte les événements récupérés (sortie du **R**) et la question.

C'est ensuite l'étape **G** qui envoie ce prompt rempli au LLM (`_llm.invoke(...)`). Le prompt relève donc de l'**A** ; ses consignes **cadrent** le **G**.

(Extrait du prompt en annexe **§ 10**.)

### Limites du modèle

- **`flash-lite` est un modèle léger** : rapide et gratuit, mais moins fin qu'un grand modèle sur des formulations complexes, ambiguës, ou un raisonnement multi-étapes.
- **Juge dégradé en évaluation** : le même `flash-lite` sert aussi de juge Ragas ; en charge, il renvoie parfois des réponses incomplètes qui **bruitent les scores** (voir **§ 7**).
- **Quota gratuit** : plafonné (~15 requêtes/minute) → contrainte forte pour l'évaluation automatisée (voir **§ 7** et **§ 8**).
- **Dépendance à un fournisseur externe** : disponibilité variable (erreurs 503 en cas de forte demande).
- **Non déterministe** : à question identique, la formulation de la réponse peut varier légèrement d'un appel à l'autre.

---

## 5. Construction de la base vectorielle

Cette section documente le **cœur du Retrieval (le « R »)** : où et comment la connaissance est stockée, et comment elle est réutilisée.

### Type d'index Faiss

- Index utilisé : **`IndexFlat`** — recherche **exacte** (la question est comparée à **tous** les vecteurs).
- *Pourquoi* : avec **450 vecteurs**, l'exact est **rapide et simple**. Un index **approximatif** (IVF, HNSW), plus complexe et moins précis, n'a d'intérêt qu'à partir de **centaines de milliers / millions** de vecteurs.
- La recherche se fait par **similarité cosinus** (vecteurs normalisés L2, voir **§ 3**).

### Stratégie de persistance

- L'index est **sauvegardé sur disque** dans **`data/index_faiss/`** (`FAISS.save_local`).
- **Deux fichiers** :
  - **`index.faiss`** — les **vecteurs** eux-mêmes (la matrice numérique) ;
  - **`index.pkl`** — le **docstore** : les textes des documents, leurs **métadonnées**, et la correspondance **id → document**.
- L'index est **commité dans le dépôt** → il **survit** à un redémarrage, et le **Docker / un clone** fonctionne **sans tout reconstruire** (reproductibilité).

### Métadonnées associées

Chaque vecteur garde ses **métadonnées** (date, lieu, adresse, arrondissement, identifiant…) dans le `index.pkl` — *technique détaillée en **§ 3***. C'est **grâce à elles** que les réponses peuvent **citer la date et le lieu**.

### Reconstruction — la route `/rebuild`

`/rebuild` relit le CSV, **reconstruit** l'index (ré-embeddings), le **sauvegarde**, puis appelle `recharger_index()` pour le **remettre en mémoire** sans redémarrer l'API. *(Détails de la route en **§ 6**.)*

---

## 6. API et endpoints exposés

L'API est le **point d'entrée** du système : elle reçoit les questions et renvoie les réponses en JSON. Voici le parcours d'un appel `/ask` :

![Parcours d'une question dans l'API](images/schema_flux_ask.png)

### Framework — FastAPI

**FastAPI** est un framework web Python moderne pour construire des API REST. Il a été choisi pour :
- la **validation automatique** des entrées (via pydantic) ;
- la **documentation Swagger** générée automatiquement (`/docs`) ;
- sa **rapidité** et sa **simplicité**.

### Endpoints

| Endpoint | Méthode | Rôle |
|---|---|---|
| `/statut` | **GET** | Vérifier que l'API tourne (le `/health` de la fiche) |
| `/ask` | **POST** | Poser une question → réponse du RAG |
| `/rebuild` | **POST** | Reconstruire l'index vectoriel |

**GET ou POST ?** **GET = lire** (pas de body, ne change rien) → `/statut`. **POST = envoyer des données / déclencher une action** → `/ask` (envoie la question dans le body), `/rebuild` (déclenche la reconstruction).

### Format des requêtes / réponses

- `/ask` — requête JSON `{"question": "..."}` **validée par un modèle pydantic** ; réponse JSON `{"reponse": "..."}`.
- Un JSON mal formé (champ manquant) → **`422` automatique** (pydantic).

### Comment appeler l'API (3 façons)

C'est tout l'intérêt d'une API : **n'importe quel client peut la consommer**, de 3 manières complémentaires.

| Façon | Pour quoi faire |
|---|---|
| **Swagger** (`/docs`) | tester **à la main** dans le navigateur (en un clic) |
| **curl** (terminal) | tester **vite**, en une seule commande |
| **`requests`** (Python) | appeler depuis **du code** → permet d'**automatiser** (nos tests) ou d'être **consommé par un autre service** |

**Pourquoi `requests`** : c'est la librairie Python qui envoie des requêtes HTTP → elle appelle l'API **comme un vrai client**. C'est elle qui rend nos tests **fonctionnels** (on passe par HTTP, pas par un appel direct à la fonction).

Exemple minimal :
```python
requests.post(".../ask", json={"question": "des concerts de jazz à Paris ?"})
```

### Tests effectués (et pourquoi)

| Test | Ce qu'il vérifie | Pourquoi |
|---|---|---|
| **Tests unitaires** (`tests/`) | nettoyage, indexation, moteur RAG — **une fonction à la fois** | détecter un bug dans une **brique précise**, et **sans clé API** |
| **Test fonctionnel** (`api_test.py`) | l'API par HTTP : `/statut` (200), `/ask` valide (200 + champ `reponse`), `/ask` vide (400) | vérifier que l'API répond **de bout en bout**, comme un vrai client |
| **Évaluation Ragas** (CI) | la **qualité** des réponses (fidélité, pertinence) | mesurer que le RAG répond bien → détaillé en **§ 7** |

Les tests unitaires sont **relançables automatiquement** (`pytest`) et **isolés** des tests fonctionnels (marqueur `integration`), eux-mêmes isolés dans la CI.

### Gestion des erreurs

- `/ask` — `400` si la question est vide, `500` si le moteur échoue.
- `/rebuild` — messages **explicites** (CSV introuvable, illisible, échec d'indexation, index vide) au lieu d'un `500` générique.
- `422` automatique (pydantic) si le corps JSON est mal formé.

> **Ajout prévu — `/metadata` (GET)** : un endpoint renvoyant des informations sur l'index (nombre d'événements, source, modèle), pour un usage métier (demandé par la fiche OC).

---

## 7. Évaluation du système

Le système est évalué de **deux façons complémentaires** : une évaluation **manuelle** (qualitative) et une évaluation **automatique** avec Ragas (quantitative).

### Jeu de test annoté

`jeu_test_annote.csv` — **16 questions** annotées, chacune avec sa **réponse attendue** (ce qu'une bonne réponse doit contenir et comment se comporter, ex. « si aucun événement, le dire sans inventer »). Les questions couvrent **4 types** pour tester des cas variés :

| Type | Nombre | But |
|---|---|---|
| Critère simple | 6 | question directe (un seul critère) |
| Multicritère | 5 | plusieurs contraintes (type + lieu + date…) |
| Piège | 3 | pas de réponse dans la base → tester **l'anti-hallucination** |
| Question vague | 2 | formulation floue → tester la robustesse |

### Métriques d'évaluation (Ragas)

- **Faithfulness** — fidélité au contexte : la réponse s'appuie-t-elle vraiment sur les événements trouvés ? (anti-hallucination)
- **Answer relevancy** — pertinence : la réponse répond-elle bien à la question posée ?

### Les deux évaluations

**a) Manuelle (qualitative)** — `evaluation_resultats.csv` met côte à côte, pour les 16 questions : *question · réponse attendue · réponse du bot*. On **lit et on compare** à l'œil. *(Des colonnes `classification` / `commentaire` sont prévues pour un verdict humain.)*

**b) Automatique Ragas (quantitative)** — un script **rejoue le RAG** sur le jeu annoté et **note** chaque réponse. Il tourne aussi en **CI (GitHub Actions)** à chaque push, avec un **seuil bloquant** sur la fidélité et les **résultats archivés** (artifact).

### Résultats obtenus

**Quantitatif :**
- **Answer relevancy ≈ 0.80** → les réponses sont **pertinentes**.
- **Faithfulness ≈ 0.9** → les réponses sont **bien ancrées** dans les événements (peu d'hallucination).

> **Point de rigueur.** Une première mesure donnait une fidélité artificiellement basse (**≈ 0.33**) : le contexte fourni à Ragas était **incomplet** (il manquait la date et le lieu, pourtant cités dans les réponses), donc Ragas jugeait ces informations « non appuyées ». Après **correction de l'évaluation** (contexte complet, métadonnées incluses), la fidélité remonte à **≈ 0.9**. Le biais venait donc de **l'évaluation**, pas du RAG.

**Qualitatif (exemples de la démo) :**
- ✅ *« des concerts de jazz à Paris ? »* → liste de concerts réels (titre, date, lieu).
- ✅ *« une soirée pour danser ? »* → remonte des événements pertinents **même sans le mot exact** (force de la recherche sémantique).
- ✅ *« des matchs de foot ? »* → *« aucun événement ne correspond »* → **anti-hallucination** : le système n'invente pas.

*(Note : l'évaluation est volontairement menée sur un petit échantillon à cause du quota gratuit Gemini — voir § 8.)*

---

## 8. Recommandations et perspectives

### Ce qui fonctionne bien

- **POC RAG complet** : récupération Open Agenda, nettoyage, index Faiss, chaîne LangChain, API, Docker.
- **Anti-hallucination** : le prompt d'ancrage évite les réponses inventées (vérifié en démo + faithfulness ≈ 0.9).
- **Réponses pertinentes** (relevancy ≈ 0.80) et **bien mises en forme** (liste claire, dates lisibles — piloté par le prompt).
- **Qualité outillée** : tests unitaires + fonctionnels, évaluation Ragas, CI GitHub Actions (seuil + résultats archivés).
- **Reproductible** : index commité, Docker, snapshot figé.

### Limites du POC

- **Données figées** : snapshot de 450 événements (à venir, Paris) → pas de mise à jour en direct, couverture limitée.
- **Coût / quota** : tier gratuit Gemini (~15 req/min) → évaluation automatisée **bridée** (petit échantillon).
- **Juge d'évaluation** : `flash-lite` imparfait comme juge Ragas → scores un peu **bruités**.
- **Chunking simple** : 1 événement = 1 chunk, adapté aux **textes courts** ; à revoir pour des descriptions longues.
- **Modèle léger** : `flash-lite` rapide et gratuit, mais moins fin qu'un grand modèle.

### Améliorations possibles

- **Données** : rafraîchir l'index **automatiquement** (appel API planifié), élargir (autres villes, période plus large).
- **Modèle** : passer en **tier payant** (lève le quota, permet une éval plus large) ou un modèle plus puissant.
- **Qualité du retrieval** : **reranking** des résultats, métadonnées enrichies, endpoint `/metadata`.
- **Évaluation** : jeu de test plus grand, juge plus fort, **compléter l'évaluation manuelle** (remplir les verdicts).
- **Mise en forme** : déjà améliorée (liste + dates) ; possible d'aller plus loin (liens, catégories).
- **Passage en production** : déploiement cloud, **reconstruction d'index planifiée**, monitoring (latence, taux de « aucun résultat »).

---

## 9. Organisation du dépôt GitHub

```
Assistant-RAG-evenements/
├── src/                        # LE CŒUR DU RAG
│   ├── data_preparation.py     #   récupère Open Agenda + nettoie → snapshot
│   ├── indexation.py           #   documents + embeddings + index Faiss
│   └── rag.py                  #   le moteur : repondre() (R → A → G)
│
├── api/                        # L'API REST
│   ├── __init__.py
│   └── main.py                 #   endpoints /statut, /ask, /rebuild
│
├── scripts/                    # LANCEURS & OUTILS (à la main ou en CI)
│   ├── build_snapshot.py       #   construit le snapshot CSV
│   ├── build_index.py          #   construit l'index Faiss
│   ├── chat.py                 #   chatbot en ligne de commande
│   ├── evaluer.py              #   génère les réponses du bot sur le jeu annoté
│   ├── evaluer_ragas.py        #   note ces réponses avec Ragas (run manuel)
│   ├── ci_evaluation_rag.py    #   évaluation Ragas pour la CI
│   └── test_imports.py         #   vérifie que l'environnement est OK
│
├── tests/                      # TESTS UNITAIRES (pytest)
│   ├── test_data_preparation.py
│   ├── test_indexation.py
│   └── test_rag.py
│
├── data/                       # DONNÉES & INDEX
│   ├── index_faiss/            #   l'index vectoriel (index.faiss + index.pkl)
│   ├── jeu_test_annote.csv     #   le jeu de test annoté
│   └── (sorties d'éval : evaluation_resultats, ragas_resultats…)
│
├── docs/                       # DOCUMENTATION
│   ├── rapport_technique.md    #   ce rapport
│   └── images/                 #   les schémas
│
├── .github/workflows/ci.yml    # la CI (GitHub Actions)
├── Dockerfile  .dockerignore   # conteneurisation
├── apercu_450_propre.csv       # le snapshot de données utilisé
├── api_test.py                 # tests fonctionnels de l'API
├── requirements.txt  pyproject.toml  uv.lock   # dépendances
├── .env.example  .gitignore    # config (sans secret)
└── README.md                   # guide d'installation
```

**Le rôle de chaque dossier, en une ligne :**
- **`src/`** → le cerveau : préparer les données, indexer, répondre.
- **`api/`** → la porte d'entrée : exposer le système en HTTP.
- **`scripts/`** → les lanceurs (snapshot, index) et l'évaluation.
- **`tests/`** → vérifier chaque brique.
- **`data/`** → l'index Faiss + le jeu de test annoté.
- **`docs/`** → le rapport et les schémas.

---

## 10. Annexes

### A. Extrait du jeu de test annoté

| Type | Question | Réponse attendue |
|---|---|---|
| Critère simple | *Des concerts de jazz à Paris ?* | Lister les concerts de jazz de la base (titre, date, lieu). Si aucun, le dire sans inventer. |
| Multicritère | *Un concert de jazz ce week-end ?* | Lister uniquement les concerts de jazz dont la date tombe ce week-end (type + date). Si aucun, le dire sans élargir. |
| Piège | *Un match de foot ce soir ?* | Aucun événement attendu : répondre qu'il n'y a pas de match de foot, sans inventer. |
| Question vague | *Qu'est-ce que je peux faire ce week-end ?* | Proposer une sélection variée de la base (exemples avec date et lieu), sans inventer. |

### B. Le prompt d'ancrage

```python
_PROMPT = ChatPromptTemplate.from_template(
    "Tu es un assistant culturel pour des événements à Paris.\n"
    "Réponds à la question en t'appuyant UNIQUEMENT sur les événements ci-dessous.\n"
    "Si aucun événement ne correspond, dis-le simplement sans rien inventer.\n\n"
    "Format de la réponse :\n"
    "- commence par une courte phrase d'introduction ;\n"
    "- puis liste les événements, un par ligne, ainsi : « Titre — date — lieu ».\n\n"
    "Événements :\n{contexte}\n\n"
    "Question : {question}"
)
```

### C. Exemple de réponse de l'API (`POST /ask`)

```json
{
  "reponse": "Voici les concerts de jazz actuellement programmés à Paris :\n\n- Soirée 'Brasil e Jazz' ! — 28/11/2026 à 18h30 — JASS CLUB, 141 Rue de Tolbiac, Paris\n- #RDVavec... JOANNE DOLLY — 11/12/2026 à 17h00 — Le Baiser Salé, 58 Rue des Lombards, 75001 Paris\n- JASS Session / Jam Jazz — 27/11/2026 à 21h30 — JASS CLUB, 141 Rue de Tolbiac, Paris"
}
```

*(Les `\n` sont des sauts de ligne JSON : affichés dans un vrai client, ils rendent une liste lisible.)*
