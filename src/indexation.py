"""
Indexation (Étape 3) — construire les documents, puis vectoriser et indexer.

Chunking : on NE découpe PAS les événements. Chaque événement est déjà un petit
texte complet, donc 1 événement = 1 chunk (le morceau de texte qu'on indexe
et qu'on retrouve). Dans LangChain, ce morceau est porté par un objet Document.
"""

import logging
import time
import pandas as pd
from langchain_core.documents import Document

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

load_dotenv()  # lit le .env → GOOGLE_API_KEY devient disponible dans l'environnement
MODELE_EMBEDDING = "models/gemini-embedding-001"

# Colonne qu'on NE met PAS dans les métadonnées (peu utile pour répondre)
COLONNE_EXCLUE = "Agenda d'origine (titre)"



def construire_documents(df):
    """
    Transforme le DataFrame propre en une liste de Document LangChain.
    - page_content = Titre + Description + Mots clés  (le texte à VECTORISER)
    - metadata     = toutes les autres colonnes SAUF l'agenda d'origine (pour AFFICHER)
    """
    documents = []

    # --- Bloc unique : parcourir chaque événement et créer son Document ---
    for _, ligne in df.iterrows():
        # a. Texte à vectoriser = Titre + Description + Mots clés.
        #    Assemblage lisible plutôt qu'une concaténation brute : la différence
        #    est marginale (les modèles d'embedding modernes sont robustes au format),
        #    mais un texte propre et naturel ne coûte rien.
        page_content = f"{ligne['Titre']}. {ligne['Description']}. Mots clés : {ligne['Mots clés']}"

        # b. Métadonnées = toutes les colonnes sauf l'agenda d'origine
        metadata = ligne.drop(COLONNE_EXCLUE).to_dict()

        # c. Créer le Document (= 1 événement = 1 chunk) et l'ajouter à la liste
        documents.append(Document(page_content=page_content, metadata=metadata))

    logger.info("Documents construits : %d", len(documents))
    return documents



def vectoriser_et_indexer(documents, taille_lot=90, pause=61):
    """
    Vectorise les documents avec Gemini et construit un index Faiss (recherche cosinus).
    Étale les appels en lots pour respecter la limite du palier gratuit (100 req/min).
    """
    # --- Bloc 1 : le modèle d'embedding
    embeddings = GoogleGenerativeAIEmbeddings(model=MODELE_EMBEDDING)
    nb_lots = (len(documents) + taille_lot - 1) // taille_lot

    # --- Premier lot : on CRÉE l'index ---
    logger.info("Lot 1/%d (%d docs)...", nb_lots, min(taille_lot, len(documents)))
     # --- Bloc 2 : vectoriser + indexer en UNE fois ---
     #   normalize_L2=True : on normalise les vecteurs → la recherche par distance
    #   revient à une recherche par COSINUS (ce qu'on veut).
    vectorstore = FAISS.from_documents(documents[:taille_lot], embeddings, normalize_L2=True)

    # --- Lots suivants : on AJOUTE, avec une pause pour ne pas dépasser le quota ---
    for i in range(taille_lot, len(documents), taille_lot):
        numero = i // taille_lot + 1
        logger.info("Pause %ds, puis lot %d/%d...", pause, numero, nb_lots)
        time.sleep(pause)
        vectorstore.add_documents(documents[i:i + taille_lot])

    logger.info("Index Faiss construit : %d vecteurs", vectorstore.index.ntotal)
    return vectorstore


def sauvegarder_index(vectorstore, chemin="data/index_faiss"):
    """Sauvegarde l'index Faiss sur disque (crée un dossier : index.faiss + index.pkl)."""
    vectorstore.save_local(chemin)
    logger.info("Index sauvegardé : %s", chemin)


def charger_index(chemin="data/index_faiss"):
    """Recharge l'index Faiss depuis le disque, SANS re-vectoriser."""
    embeddings = GoogleGenerativeAIEmbeddings(model=MODELE_EMBEDDING)
    return FAISS.load_local(chemin, embeddings, allow_dangerous_deserialization=True)