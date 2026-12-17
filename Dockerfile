# 1. Image de base : Python 3.11 "slim"
FROM python:3.11-slim

# 2. Dossier de travail
WORKDIR /app

# 3. requirements.txt d'abord (pour le cache)
COPY requirements.txt .

# 4. Installer les dépendances
# 4. Installer les dépendances
#    --trusted-host : contourne le proxy SSL (certificat auto-signé) du réseau
RUN pip install --no-cache-dir \
    --trusted-host pypi.org \
    --trusted-host files.pythonhosted.org \
    -r requirements.txt

# 5. Copier tout le reste (filtré par .dockerignore)
COPY . .

# 6. Exposer le port
EXPOSE 8000

# 7. Lancer le serveur
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]