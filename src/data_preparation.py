# recuperer_evenements() → la récup API + pagination
# nettoyer(df) → tout le nettoyage qu'on vient de faire
# sauvegarder(df) → le snapshot

import logging
import requests
import pandas as pd
import html
import ftfy
import os

logger = logging.getLogger(__name__)


##############################################################
### L'adresse de l'API (endpoint "records" du dataset) #######
##############################################################

URL = (
    "https://public.opendatasoft.com"                    # le serveur (opendatasoft)
    "/api/explore/v2.1"                                  # l'API + sa version
    "/catalog/datasets/evenements-publics-openagenda"    # TON dataset
    "/records"                                           # la ressource : les enregistrements
)                                        # ← la ressource : les enregistrements




##############################################
############# Partie 1 : récupération API ####
##############################################

def recuperer_evenements(ville="Paris", limite_paquet=100):
    """
    Récupère TOUS les événements à venir d'une ville via l'API Open Agenda.
    Fait plusieurs appels (pagination) et assemble tout dans un DataFrame.
    """

    # --- Préparation : un panier vide + un curseur au début ---
    tous = []
    offset = 0

    # --- Boucle : on récupère paquet par paquet jusqu'à tout avoir ---
    while True:

        # 1) On construit la requête (filtres + pagination)
        params = {
            "where": "firstdate_begin >= now()",   # seulement les à venir
            "refine": f"location_city:{ville}",    # seulement la ville demandée
            "limit": limite_paquet,                # 100 par paquet
            "offset": offset,                      # à partir d'où on prend
        }

        # 2) On appelle l'API (et on gère une éventuelle erreur)
        try:
            response = requests.get(URL, params=params, timeout=30)
            response.raise_for_status()            # erreur 4xx/5xx -> exception
        except requests.RequestException as e:
            logger.error("Erreur API : %s", e)     # on écrit l'erreur
            break                                  # et on s'arrête sans planter

        # 3) On récupère le paquet ; s'il est vide -> on a tout, on sort
        resultats = response.json().get("results", [])
        if not resultats:
            break

 # 4) On ajoute ce paquet au panier et on avance au paquet suivant
        tous.extend(resultats)
        offset += limite_paquet

    # --- Fin : on indique combien, et on renvoie le tableau ---
    logger.info("Récupéré : %d événements", len(tous))
    return pd.DataFrame(tous)




####################################
########### Partie 2 : nettoyage ####
####################################


# --- Constantes : noms techniques (API) -> noms français ---
CORRESPONDANCE = {
    "uid": "Identifiant", "title_fr": "Titre", "description_fr": "Description",
    "longdescription_fr": "Description longue", "keywords_fr": "Mots clés",
    "originagenda_title": "Agenda d'origine (titre)", "conditions_fr": "Détail des conditions",
    "firstdate_begin": "Première date - Début", "lastdate_end": "Dernière date - Fin",
    "location_name": "Nom du lieu", "location_address": "Adresse",
    "location_district": "Arrondissement", "location_city": "Ville",
}
COLONNES_TEXTE = ["Titre", "Description", "Description longue", "Mots clés", "Détail des conditions"]


def liste_vers_texte(valeur):
    """Liste de mots-clés -> texte ('a, b') ; sinon renvoie ''."""
    if isinstance(valeur, list):
        return ", ".join(str(x) for x in valeur)
    return ""


def nettoyer(df, nb_max=450, longueur_min=30):
    """
    Transforme le DataFrame BRUT de l'API en jeu PROPRE et prêt à indexer :
    sélection des colonnes, tri par date, nettoyage du texte, retrait des vides.
    """

    # --- Bloc 1 : garder les colonnes utiles + renommer en français ---
    df = df[list(CORRESPONDANCE.keys())].rename(columns=CORRESPONDANCE).copy()

    # --- Bloc 2 : trier par date, garder les nb_max plus proches ---
    df["Première date - Début"] = pd.to_datetime(df["Première date - Début"], utc=True, errors="coerce")
    df = df.sort_values("Première date - Début").drop_duplicates(subset="Identifiant").head(nb_max).reset_index(drop=True)

    # --- Bloc 3 : Mots clés (liste) -> texte ---
    df["Mots clés"] = df["Mots clés"].apply(liste_vers_texte)

    # --- Bloc 4 : nettoyer le texte (vides, balises, entités, espaces) ---
    for col in COLONNES_TEXTE:
        df[col] = df[col].fillna("")                                        # vides -> ""
        df[col] = df[col].str.replace(r"<[^>]+>", " ", regex=True)          # balises HTML
        df[col] = df[col].apply(html.unescape)                              # entités (&amp; -> &)
        df[col] = df[col].str.replace(r"\s+", " ", regex=True).str.strip()  # espaces propres

    # --- Bloc 5 : réparer les accents cassés (encodage) ---
    df = df.apply(lambda c: c.apply(lambda v: ftfy.fix_text(v) if isinstance(v, str) else v))

    # --- Bloc 6 : supprimer les événements au texte trop court ---
    cols_vecto = ["Titre", "Description", "Description longue", "Mots clés"]
    longueur = df[cols_vecto].fillna("").astype(str).agg(" ".join, axis=1).str.strip().str.len()
    df = df[longueur >= longueur_min].reset_index(drop=True)

    return df



#############################################
############ Partie 3 : sauvegarde du snapshot ####
#############################################

def sauvegarder(df, chemin="data/processed/evenements_paris_propre.csv"):
    """Sauvegarde le jeu de données propre dans un fichier CSV."""

    # --- Bloc 1 : créer le dossier s'il n'existe pas ---
    dossier = os.path.dirname(chemin)          # extrait "data/processed"
    os.makedirs(dossier, exist_ok=True)        # crée le dossier (sans erreur s'il existe)

    # --- Bloc 2 : écrire le CSV ---
    df.to_csv(chemin, sep=";", index=False, encoding="utf-8")
    logger.info("Snapshot sauvegardé : %s (%d lignes)", chemin, len(df))