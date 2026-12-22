import logging
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from src.indexation import charger_index

from datetime import datetime

logger = logging.getLogger(__name__)
load_dotenv()  # charge GOOGLE_API_KEY (la même que l'embedding)

MODELE_CHAT = "gemini-3.5-flash-lite"
K = 5  # nombre d'événements récupérés

# --- Les briques : NON construites à l'import (chargement paresseux) ---
# À None au départ -> importer ce module ne fait AUCUN appel et ne demande AUCUNE clé.
# (indispensable pour que les tests unitaires tournent sans clé API)
_vectorstore = None   # l'index Faiss
_retriever = None     # le retriever (R)
_llm = None           # le LLM Gemini (G)


def _initialiser():
    """Construit l'index, le retriever et le LLM la 1re fois qu'on en a besoin.
    Appelée par repondre() -> rien ne se charge tant qu'on ne pose pas de question."""
    global _vectorstore, _retriever, _llm
    if _vectorstore is None:                                          # pas encore chargé ?
        _vectorstore = charger_index()                               # lecture de l'index
        _retriever = _vectorstore.as_retriever(search_kwargs={"k": K})
    if _llm is None:                                                  # LLM pas encore créé ?
        _llm = ChatGoogleGenerativeAI(
            model=MODELE_CHAT,
            reasoning_effort="low",   # raisonnement minimal -> réponse bien plus rapide
        )


def recharger_index():
    """Recharge l'index depuis le disque dans la mémoire du moteur (après un /rebuild)."""
    global _vectorstore, _retriever
    _vectorstore = charger_index()                                  # relit l'index sur le disque
    _retriever = _vectorstore.as_retriever(search_kwargs={"k": K})  # recrée le retriever


# Le prompt baseline : persona (role) + consignes + ancrage (A)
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


def _extraire_texte(reponse):
    """Gemini 3.x renvoie parfois .content comme une liste de blocs -> on recolle le texte."""
    contenu = reponse.content
    if isinstance(contenu, str):          # ancien format : déjà une chaîne
        return contenu
    # nouveau format : liste de blocs, on garde ceux de type texte
    return "".join(b.get("text", "") for b in contenu if isinstance(b, dict))


def _formater_date(valeur):
    """'2026-11-28 18:30:00+00:00' -> '28/11/2026 à 18h30' (sinon renvoie la valeur brute)."""
    if not valeur:
        return ""
    try:
        d = datetime.fromisoformat(str(valeur))
        return d.strftime("%d/%m/%Y à %Hh%M")
    except ValueError:
        return str(valeur)


def _formater_contexte(documents):
    """Transforme les Documents récupérés en un bloc de texte lisible pour le LLM."""
    blocs = []
    for d in documents:
        m = d.metadata
        blocs.append(
            f"- Titre : {m.get('Titre', '')}\n"
            f"  Date : {_formater_date(m.get('Première date - Début', ''))}\n"
            f"  Lieu : {m.get('Nom du lieu', '')}, {m.get('Adresse', '')}\n"
            f"  Description : {m.get('Description', '')}"
        )
    return "\n\n".join(blocs)


def repondre(question):
    """
    Chatbot RAG : prend une question, renvoie une réponse rédigée.
    Enchaîne R (chercher) -> A (prompt) -> G (rédiger).
    """
    _initialiser()  # construit index + LLM si pas encore fait (rien ne se charge à l'import)

    # --- R : chercher les événements pertinents ---
    documents = _retriever.invoke(question)

    # --- A : construire le prompt (question + événements + consignes) ---
    contexte = _formater_contexte(documents)
    messages = _PROMPT.format_messages(contexte=contexte, question=question)

    # --- G : le LLM rédige la réponse ---
    reponse = _llm.invoke(messages)

    logger.info("Réponse générée pour : %s", question)
    return _extraire_texte(reponse)