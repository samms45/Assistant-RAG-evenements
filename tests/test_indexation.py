import pandas as pd
import pytest
from langchain_core.documents import Document
from src.indexation import construire_documents


@pytest.fixture
def df_brut():
    """Un faux DataFrame propre (2 événements), avec la colonne Agenda à exclure."""
    return pd.DataFrame([
        {"Identifiant": 1, "Titre": "Concert de jazz",
         "Description": "Une soirée jazz au club.", "Mots clés": "jazz, musique",
         "Agenda d'origine (titre)": "Agenda Paris", "Ville": "Paris"},
        {"Identifiant": 2, "Titre": "Exposition de peinture",
         "Description": "Toiles d'artistes contemporains.", "Mots clés": "art, peinture",
         "Agenda d'origine (titre)": "Agenda Culture", "Ville": "Paris"},
    ])


def test_bon_nombre(df_brut):
    # 1 Document par ligne
    docs = construire_documents(df_brut)
    assert len(docs) == len(df_brut)


def test_type_document(df_brut):
    # chaque élément est bien un Document
    docs = construire_documents(df_brut)
    assert all(isinstance(d, Document) for d in docs)


def test_page_content(df_brut):
    # le texte à vectoriser contient titre + description + mots clés
    contenu = construire_documents(df_brut)[0].page_content
    assert "Concert de jazz" in contenu
    assert "soirée jazz" in contenu
    assert "jazz, musique" in contenu


def test_metadata_sans_agenda(df_brut):
    # l'agenda est retiré, les autres colonnes sont là
    meta = construire_documents(df_brut)[0].metadata
    assert "Agenda d'origine (titre)" not in meta
    assert meta["Identifiant"] == 1
    assert meta["Ville"] == "Paris"