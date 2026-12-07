import logging
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from src.indexation import charger_index

logger = logging.getLogger(__name__)
load_dotenv()  # charge GOOGLE_API_KEY (la même que l'embedding)

MODELE_CHAT = "gemini-3.5-flash-lite" 
K = 5  # nombre d'événements récupérés

# --- Les briques, construites UNE fois (à l'import) ---
_vectorstore = charger_index()                                  # l'index (lecture disque, zéro API)
_retriever = _vectorstore.as_retriever(search_kwargs={"k": K})  # le retriever (R)
_llm = ChatGoogleGenerativeAI(                                  #  LLM (G)
    model=MODELE_CHAT,
    reasoning_effort="low",      # raisonnement au minimum -> réponse bien plus rapide (plancher sur Gemini 3)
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
    "Réponds en français, clairement, en citant la date et le lieu.\n"
    "Si aucun événement ne correspond, dis-le simplement sans rien inventer.\n\n"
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


def _formater_contexte(documents):
    """Transforme les Documents récupérés en un bloc de texte lisible pour le LLM."""
    blocs = []
    for d in documents:
        m = d.metadata
        blocs.append(
            f"- Titre : {m.get('Titre', '')}\n"
            f"  Date : {m.get('Première date - Début', '')}\n"
            f"  Lieu : {m.get('Nom du lieu', '')}, {m.get('Adresse', '')}\n"
            f"  Description : {m.get('Description', '')}"
        )
    return "\n\n".join(blocs)


def repondre(question):
    """
    Chatbot RAG : prend une question, renvoie une réponse rédigée.
    Enchaîne R (chercher) -> A (prompt) -> G (rédiger).
    """
    # --- R : chercher les événements pertinents ---
    documents = _retriever.invoke(question)

    # --- A : construire le prompt (question + événements + consignes) ---
    contexte = _formater_contexte(documents)
    messages = _PROMPT.format_messages(contexte=contexte, question=question)

    # --- G : le LLM rédige la réponse ---
    reponse = _llm.invoke(messages)

    logger.info("Réponse générée pour : %s", question)
    return _extraire_texte(reponse)