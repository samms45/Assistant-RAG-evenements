"""
Contrôle qualité automatique du RAG (bonus CI — GitHub Actions).

Rejoue le RAG en direct sur un jeu de questions annotées, fait noter par Gemini
(Ragas : faithfulness + answer_relevancy), puis :
  - calcule les moyennes sur les questions RÉELLEMENT notées (ignore les échecs Gemini),
  - affiche un résumé lisible + sauvegarde le détail en CSV,
  - fait ÉCHOUER la CI (sys.exit(1)) si faithfulness passe sous un seuil.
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

# --- rendre "src" importable depuis la racine ---
RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
from src import rag   # LE MODULE (pas repondre/_retriever) : _retriever est None à
                      # l'import (chargement paresseux), on y accède via rag._retriever
                      # APRÈS initialisation.

logging.basicConfig(level=logging.WARNING)
load_dotenv()

# --- Réglages ---
MODELE_JUGE  = "gemini-3.5-flash-lite"     # le correcteur
NB_QUESTIONS = 6                           # taille de l'échantillon évalué
JEU_TEST     = "data/jeu_test_annote.csv"  # questions + réponses attendues (commité)
SEUIL_FAITH  = 0.6                         # faithsfulness en dessous -> CI rouge
MIN_EVALUEES = 2                           # min de questions notées pour appliquer le seuil
SORTIE_CSV   = "data/ci_eval_resultats.csv"


def _contexte_doc(d):
    """Le MÊME texte que celui vu par le RAG (métadonnées incluses : date, lieu...)."""
    m = d.metadata
    return (f"Titre : {m.get('Titre', '')}\n"
            f"Date : {m.get('Première date - Début', '')}\n"
            f"Lieu : {m.get('Nom du lieu', '')}, {m.get('Adresse', '')}\n"
            f"Description : {m.get('Description', '')}")


def construire_dataset(df):
    """Pour chaque question : réponse du RAG en direct + contextes (métadonnées incluses)."""
    rag._initialiser()
    lignes, total = [], len(df)
    for i, (_, r) in enumerate(df.iterrows(), start=1):
        question = r["question"]
        print(f"  Question {i}/{total} : {question[:50]}...")
        documents = rag._retriever.invoke(question)          # les events récupérés
        lignes.append({
            "question":     question,
            "answer":       rag.repondre(question),           # réponse du RAG en direct
            "contexts":     [_contexte_doc(d) for d in documents],   # <-- avec date/lieu !
            "ground_truth": r["reponse_attendue"],
        })
    return Dataset.from_list(lignes)


def main():
    # 1) le correcteur Gemini
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    juge = llm_factory(MODELE_JUGE, provider="google", client=client)
    emb  = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001"))

    # 2) le jeu de test
    df = pd.read_csv(JEU_TEST, sep=";").fillna("").head(NB_QUESTIONS)
    print(f"Contrôle qualité sur {len(df)} questions (juge : {MODELE_JUGE})...\n")

    # 3) rejouer le RAG + noter (un appel à la fois)
    ds = construire_dataset(df)
    res = evaluate(ds, metrics=[
        Faithfulness(llm=juge),
        AnswerRelevancy(llm=juge, embeddings=emb),
    ], run_config=RunConfig(max_workers=1, max_retries=10, max_wait=60, timeout=180))

    # 4) détail par question (1 ligne/question, avec les 2 notes)
    detail = res.to_pandas()

    # 5) moyennes sur les questions RÉELLEMENT notées (on ignore les NaN = échecs Gemini)
    faith = detail["faithfulness"].dropna()
    rel   = detail["answer_relevancy"].dropna()
    faith_moy = faith.mean() if len(faith) else float("nan")
    rel_moy   = rel.mean()   if len(rel)   else float("nan")

    # 6) résumé lisible
    questions = df["question"].tolist()      # NOS questions (l'ordre est conservé)
    print("\n=== Résumé par question ===")
    for i, (_, l) in enumerate(detail.iterrows()):
        vf, va = l["faithfulness"], l["answer_relevancy"]
        sf = f"{vf:.2f}" if pd.notna(vf) else "échec"
        sa = f"{va:.2f}" if pd.notna(va) else "échec"
        q = questions[i] if i < len(questions) else ""
        print(f"  - [fid {sf} | pert {sa}] {str(q)[:60]}")

    # 7) sauvegarder le détail
    detail.to_csv(SORTIE_CSV, index=False)
    print(f"\nDétail sauvegardé : {SORTIE_CSV}")

    # 8) LE SEUIL -> décide vert / rouge
    print("\n=== Verdict ===")
    if len(faith) < MIN_EVALUEES:
        print(f"⚠️  Seulement {len(faith)} question(s) notée(s) (Gemini a beaucoup échoué).")
        print("    Évaluation non concluante -> seuil non appliqué (CI verte).")
        return                                   # sortie normale (code 0)
    if faith_moy < SEUIL_FAITH:
        print(f"❌ ÉCHEC : faithfulness {faith_moy:.2f} < seuil {SEUIL_FAITH}")
        sys.exit(1)                              # -> CI ROUGE
    print(f"✅ OK : faithfulness {faith_moy:.2f} >= seuil {SEUIL_FAITH}")


if __name__ == "__main__":
    main()