# ---- 1. Image de base ----
FROM python:3.11-slim

# ---- 2. Répertoire de travail ----
WORKDIR /app

# ---- 3. Copier le projet ----
COPY . /app

# ---- 4. Installer les dépendances ----
RUN pip install --upgrade pip
RUN pip install fastapi uvicorn pandas numpy scikit-learn lightgbm joblib

# ---- 5. Créer des dossiers pour modèles et logs ----
RUN mkdir -p models logs

# ---- 6. Variables d'environnement (modifiable au runtime) ----
ENV MODEL_PATH="models/model.joblib"
ENV TRANSFORMER_PATH="models/transformer.joblib"
ENV PORT=8001

# ---- 7. Exposer le port 8001 ----
EXPOSE 8001

# ---- 8. Commande par défaut ----
CMD ["uvicorn", "deployer.app:app", "--host", "0.0.0.0", "--port", "8001"]
