"""
Test fonctionnel de l'API RAG (Étape 5).

Prérequis : le serveur doit tourner dans un AUTRE terminal :
    uv run uvicorn api.main:app --reload
Puis lancer ce test :
    uv run python api_test.py
"""

import requests   # l'outil du client : envoyer des requêtes HTTP

BASE_URL = "http://127.0.0.1:8000"   # l'adresse de l'API locale


def test_statut():
    """GET /statut doit répondre 200."""
    r = requests.get(f"{BASE_URL}/statut")
    assert r.status_code == 200, f"attendu 200, reçu {r.status_code}"


def test_ask_valide():
    """POST /ask avec une vraie question -> 200 + un champ 'reponse'."""
    r = requests.post(f"{BASE_URL}/ask", json={"question": "des concerts de jazz à Paris ?"})
    assert r.status_code == 200, f"attendu 200, reçu {r.status_code}"
    assert "reponse" in r.json(), "le champ 'reponse' est absent de la réponse"


def test_ask_vide():
    """POST /ask avec une question vide -> 400 (notre gestion d'erreur)."""
    r = requests.post(f"{BASE_URL}/ask", json={"question": ""})
    assert r.status_code == 400, f"attendu 400, reçu {r.status_code}"


# --- Le lanceur : exécute les 3 tests et affiche le résultat de chacun ---
if __name__ == "__main__":
    print("Tests fonctionnels de l'API...\n")
    for test in [test_statut, test_ask_valide, test_ask_vide]:
        try:
            test()                                   # on lance le test
            print(f"✅ {test.__name__}")             # pas d'erreur -> OK
        except AssertionError as e:
            print(f"❌ {test.__name__} : {e}")       # une vérification a échoué
        except Exception as e:
            print(f"❌ {test.__name__} : erreur inattendue -> {e}")  # ex. serveur éteint