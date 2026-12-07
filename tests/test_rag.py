"""
Tests du moteur RAG (src/rag.py) — Étape 4.

Stratégie (pyramide des tests) : beaucoup d'unitaires rapides, UN seul test
d'intégration (marqué 'integration') qui appelle la vraie API.

On teste en PRIORITÉ ce qui est fragile ET qu'on maîtrise ; on ne teste PAS
FAISS ni Gemini (ce n'est pas notre code).

NB : importer src.rag charge l'index Faiss (effet de bord au niveau module),
donc ces tests nécessitent l'index présent. Les unitaires ne font AUCUN appel
de génération ; seul le test 'integration' appelle l'API.
"""
import pytest
from src.rag import _extraire_texte, _formater_contexte


class _FauxReponse:
    """Imite l'objet renvoyé par le LLM : on ne regarde que .content."""
    def __init__(self, content):
        self.content = content


# --- Unitaire 1 -------------------------------------------------------------
def test_extraire_texte_liste():
    """
    POURQUOI : les modèles Gemini 3.x (mode thinking) renvoyaient .content
    en LISTE de blocs, pas en chaîne -> c'est le bug qu'on a eu au début.
    On vérifie que _extraire_texte recolle bien le texte des blocs.
    """
    blocs = [{"type": "text", "text": "Bonjour"},
             {"type": "text", "text": " Paris"}]
    assert _extraire_texte(_FauxReponse(blocs)) == "Bonjour Paris"


# --- Unitaire 2 -------------------------------------------------------------
def test_extraire_texte_str():
    """
    POURQUOI : avec un modèle simple (lite), .content revient directement en
    chaîne. _extraire_texte doit la renvoyer telle quelle (ne rien casser).
    """
    assert _extraire_texte(_FauxReponse("Déjà du texte")) == "Déjà du texte"


# --- Unitaire 3 -------------------------------------------------------------
def test_formater_contexte():
    """
    POURQUOI : _formater_contexte lit les métadonnées avec .get(...). On vérifie
    (a) que le texte contient bien titre/lieu, (b) qu'un événement aux champs
    MANQUANTS ne fait PAS planter la fonction.
    """
    from langchain_core.documents import Document
    docs = [
        Document(page_content="x", metadata={
            "Titre": "Concert Jazz",
            "Première date - Début": "2026-11-28",
            "Nom du lieu": "JASS CLUB",
            "Adresse": "141 rue de Tolbiac",
            "Description": "Super soirée"}),
        Document(page_content="y", metadata={"Titre": "Expo"}),  # champs manquants
    ]
    texte = _formater_contexte(docs)
    assert "Concert Jazz" in texte
    assert "JASS CLUB" in texte
    assert "Expo" in texte            # le 2e doc (champs manquants) ne plante pas


# --- Intégration (vrai appel API) ------------------------------------------
@pytest.mark.integration
def test_repondre_bout_en_bout():
    """
    POURQUOI : smoke test de toute la chaîne R -> A -> G, en vrai.
    On n'assert PAS le texte exact (un LLM est non-déterministe) : on vérifie
    une PROPRIÉTÉ robuste -> une réponse non vide, de type str.
    Marqué 'integration' : lent + quota -> pas lancé à chaque commit.
    """
    from src.rag import repondre
    reponse = repondre("des concerts de jazz à Paris ?")
    assert isinstance(reponse, str)
    assert len(reponse) > 0