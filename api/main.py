# api/main.py  —  Étape 5 : exposer le RAG via une API REST

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
from src.rag import repondre
from src import rag
from src.indexation import (
    construire_documents,
    vectoriser_et_indexer,
    sauvegarder_index,
)

app = FastAPI(
    title="Assistant événements culturels — API RAG",
    description="API REST qui expose un système RAG sur des événements culturels à Paris.",
)

CSV_PROPRE = "apercu_450_propre.csv"


class Question(BaseModel):
    question: str = Field(..., description="La question à poser à l'assistant (ex. 'des concerts de jazz à Paris ?').")


@app.get("/statut", summary="Vérifier que l'API est en ligne")
def statut():
    """Renvoie un message confirmant que le serveur tourne. Aucun paramètre."""
    return {"message": "Salut ! Serveur en marche, prêt à recevoir ta demande."}


@app.post("/ask", summary="Poser une question au RAG")
def ask(requete: Question):
    """
    Reçoit une question, interroge le système RAG et renvoie une réponse générée.

    - **Entrée** : un body JSON `{"question": "..."}`
    - **Erreurs** : `400` si la question est vide, `500` si le moteur échoue.
    """
    if not requete.question.strip():
        raise HTTPException(status_code=400, detail="La question est vide.")
    try:
        reponse = repondre(requete.question)
    except Exception:
        raise HTTPException(status_code=500, detail="Erreur lors de la génération de la réponse.")
    return {"reponse": reponse}


@app.post("/rebuild", summary="Reconstruire l'index vectoriel")
def rebuild():
    """
    Reconstruit l'index Faiss à partir du CSV des événements, puis le recharge en mémoire.

    Opération **lourde** (~quelques minutes, re-vectorisation). `500` si la reconstruction échoue.
    """
    try:
        df = pd.read_csv(CSV_PROPRE, sep=";")
        documents = construire_documents(df)
        vectorstore = vectoriser_et_indexer(documents)
        sauvegarder_index(vectorstore)
        rag.recharger_index()
    except Exception:
        raise HTTPException(status_code=500, detail="Erreur lors de la reconstruction de l'index.")
    return {"message": f"Index reconstruit : {vectorstore.index.ntotal} événements."}