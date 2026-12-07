"""
Évaluation automatique du RAG avec Ragas (Étape 4 - bonus).

Lit le jeu annoté (réponses du bot déjà calculées), récupère les contexts via le
retriever, puis note chaque réponse avec 2 métriques Ragas (faithfulness,
answer_relevancy), jugées par un modèle Gemini. Sauvegarde les scores.

NB : consomme du quota (Ragas fait plusieurs appels par question). En cas de 503
(serveur saturé) ou 429 (quota épuisé), relancer plus tard.
"""
import logging
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai
from datasets import Dataset

from ragas import evaluate
from ragas.run_config import RunConfig
from ragas.llms import llm_factory
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import Faithfulness, AnswerRelevancy
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# --- rendre src importable depuis la racine ---
RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
from src.rag import _retriever

logging.basicConfig(level=logging.WARNING)
load_dotenv()  # charge GOOGLE_API_KEY

# >>> LES 2 BOUTONS À AJUSTER <<<
MODELE_JUGE  = "gemini-3.5-flash-lite"   # changer si 503 (ex. "gemini-3.1-flash-lite")
NB_QUESTIONS = 16                          # 4 pour tester ; None pour les 16

ENTREE = "data/evaluation_resultats.csv"
SORTIE = "data/ragas_resultats.csv"


def construire_dataset(df):
    """CSV -> dataset Ragas (question, answer, contexts, ground_truth)."""
    lignes = [{
        "question":     r["question"],
        "answer":       r["reponse_bot"],
        "contexts":     [d.page_content for d in _retriever.invoke(r["question"])],  # ce que Faiss a ramené
        "ground_truth": r["reponse_attendue"],
    } for _, r in df.iterrows()]
    return Dataset.from_list(lignes)


def main():
    # 1) le juge Gemini (LLM + embeddings)
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    juge = llm_factory(MODELE_JUGE, provider="google", client=client)
    emb  = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001"))
    print(f"Juge : {MODELE_JUGE}")

    # 2) le dataset (on peut se limiter à NB_QUESTIONS pour tester)
    df = pd.read_csv(ENTREE, sep=";").fillna("")
    if NB_QUESTIONS:
        df = df.head(NB_QUESTIONS)
    ds = construire_dataset(df)
    print(f"{len(ds)} questions à évaluer")

    # 3) évaluation : un appel à la fois (max_workers=1) -> moins de 503
    res = evaluate(ds, metrics=[
        Faithfulness(llm=juge),
        AnswerRelevancy(llm=juge, embeddings=emb),
    ], run_config=RunConfig(max_workers=1))
    print("\nScores moyens :", res)

    # 4) sauvegarder le détail par question
    res.to_pandas().to_csv(SORTIE, sep=";", index=False)
    print(f"Détail sauvegardé : {SORTIE}")


if __name__ == "__main__":
    main()