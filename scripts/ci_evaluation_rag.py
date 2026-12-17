"""
Contrôle qualité automatique du RAG (bonus CI — GitHub Actions).

Rejoue le RAG EN DIRECT sur un petit jeu de questions annotées, puis fait noter
les réponses par Gemini via Ragas (fidélité + pertinence). Affiche les scores.
NE touche à rien : c'est un script séparé de evaluer_ragas.py.
"""
import logging, os, sys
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

# --- rendre "src" importable depuis la racine du projet ---
RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
from src.rag import repondre, _retriever   # le moteur + le récupérateur Faiss

logging.basicConfig(level=logging.WARNING)
load_dotenv()                               # charge GOOGLE_API_KEY (.env en local, secret en CI)

MODELE_JUGE  = "gemini-3.5-flash-lite"      # le correcteur
NB_QUESTIONS = 5                            # petit échantillon (quota CI)
JEU_TEST     = "data/jeu_test_annote.csv"   # questions + réponses attendues (commité)


def construire_dataset(df):
    """Pour chaque question : réponse du RAG en direct + events ramenés par Faiss."""
    lignes = []
    total = len(df)
    for i, (_, r) in enumerate(df.iterrows(), start=1):
        question = r["question"]
        print(f"  Question {i}/{total} : {question[:50]}...")      # indicateur de progression
        lignes.append({
            "question":     question,
            "answer":       repondre(question),                                    # RAG EN DIRECT
            "contexts":     [d.page_content for d in _retriever.invoke(question)], # ce que Faiss ramène
            "ground_truth": r["reponse_attendue"],                                 # la "vérité" annotée
        })
    return Dataset.from_list(lignes)


def main():
    # 1) le correcteur Gemini (LLM juge + embeddings)
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    juge = llm_factory(MODELE_JUGE, provider="google", client=client)
    emb  = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001"))

    # 2) le jeu de test (limité à NB_QUESTIONS)
    df = pd.read_csv(JEU_TEST, sep=";").fillna("").head(NB_QUESTIONS)
    print(f"Contrôle qualité sur {len(df)} questions (juge : {MODELE_JUGE})...")

    # 3) on rejoue le RAG puis on note (un appel à la fois = moins d'erreurs quota)
    ds = construire_dataset(df)

    res = evaluate(ds, metrics=[
        Faithfulness(llm=juge),
        AnswerRelevancy(llm=juge, embeddings=emb),
    ], run_config=RunConfig(
        max_workers=1,
        max_retries=10,   # réessaie jusqu'à 10 fois si Gemini répond 503
        max_wait=60,      # attend de + en + longtemps entre 2 essais (backoff)
        timeout=180,
    ))

  
    # 4) afficher les scores (visibles dans les logs GitHub Actions)
    print("\n=== Scores Ragas (moyennes) ===")
    print(res)


if __name__ == "__main__":
    main()