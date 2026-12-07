import pandas as pd
import pytest
from src.data_preparation import nettoyer


# --- LA FIXTURE : un faux DataFrame BRUT propre, construit UNE fois ---
@pytest.fixture
def df_brut():
    """2 événements valides, aux noms TECHNIQUES de l'API. Réutilisé par les tests."""
    evenement_1 = {
        "uid": 1, "title_fr": "Concert A",
        "description_fr": "Une description assez longue pour passer le filtre.",
        "longdescription_fr": "", "keywords_fr": ["musique"],
        "originagenda_title": "Agenda", "conditions_fr": "",
        "firstdate_begin": "2026-12-01T20:00:00+00:00",
        "lastdate_end": "2026-12-01T22:00:00+00:00",
        "location_name": "Salle 1", "location_address": "1 rue X",
        "location_district": "", "location_city": "Paris",
    }
    evenement_2 = {
        "uid": 2, "title_fr": "Concert B",
        "description_fr": "Une autre description bien assez longue ici.",
        "longdescription_fr": "", "keywords_fr": ["théâtre"],
        "originagenda_title": "Agenda", "conditions_fr": "",
        "firstdate_begin": "2026-12-02T20:00:00+00:00",
        "lastdate_end": "2026-12-02T22:00:00+00:00",
        "location_name": "Salle 2", "location_address": "2 rue Y",
        "location_district": "", "location_city": "Paris",
    }
    return pd.DataFrame([evenement_1, evenement_2])



# --- Test 1 : promesse « 0 doublon » ---
def test_pas_de_doublon(df_brut):                
    # ARRANGE : on empile le df sur lui-même -> tout en double
    brut = pd.concat([df_brut, df_brut], ignore_index=True)
    # ACT
    propre = nettoyer(brut)
    # ASSERT : après nettoyage, plus aucun doublon
    assert propre["Identifiant"].duplicated().sum() == 0


def test_pas_de_html(df_brut):
    # on salit une description avec une balise HTML
    df_brut.loc[0, "description_fr"] = "<p>Texte avec une balise a virer et bien assez long.</p>"
    # ACT
    propre = nettoyer(df_brut)
    # ASSERT : plus aucun "<" dans la colonne Description
    assert not propre["Description"].str.contains("<", regex=False).any()



def test_bonnes_colonnes(df_brut):
    # ACT : on nettoie une entrée propre
    propre = nettoyer(df_brut)
    # ASSERT : on retrouve EXACTEMENT les 13 colonnes françaises, dans le bon ordre
    colonnes_attendues = [
        "Identifiant", "Titre", "Description", "Description longue", "Mots clés",
        "Agenda d'origine (titre)", "Détail des conditions",
        "Première date - Début", "Dernière date - Fin",
        "Nom du lieu", "Adresse", "Arrondissement", "Ville",
    ]
    assert list(propre.columns) == colonnes_attendues


def test_pas_de_ligne_vide(df_brut):
    # ARRANGE : on vide TOUT le contenu d'un événement
    df_brut.loc[0, ["title_fr", "description_fr", "longdescription_fr", "keywords_fr"]] = ["", "", "", ""]
    # ...mais on lui laisse un agenda LONG (comme le vrai fantôme ESSEC)
    df_brut.loc[0, "originagenda_title"] = "Un nom d'agenda tres long qui ne doit PAS sauver la ligne"
    # ACT
    propre = nettoyer(df_brut)
    # ASSERT : le fantôme est viré -> il ne reste que l'événement 2
    assert len(propre) == 1


def test_mots_cles_en_texte(df_brut):
    # ACT : on nettoie (au départ keywords_fr sont des LISTES)
    propre = nettoyer(df_brut)
    # ASSERT : chaque "Mots clés" est du TEXTE, jamais une liste
    assert propre["Mots clés"].apply(lambda v: isinstance(v, str)).all()