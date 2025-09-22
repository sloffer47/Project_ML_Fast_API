"""
app.py - API FastAPI pour Credit Card Fraud
- Charge le modèle et le transformeur au démarrage
- Expose /health et /predict
- Retourne les prédictions et interprétation lisible
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
import joblib
import os
import pandas as pd
import logging

# ======================
# Configuration logging
# ======================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# ======================
# Chemins par défaut
# ======================
MODEL_PATH = os.environ.get('MODEL_PATH', 'models/creditcard_model/model.joblib')
TRANSFORMER_PATH = os.environ.get('TRANSFORMER_PATH', 'models/creditcard_model/transformer_creditcard.joblib')

# ======================
# App FastAPI
# ======================
app = FastAPI(title='Finance ML Model Server')

# ======================
# Classes Pydantic
# ======================
class Row(BaseModel):
    record: Dict[str, Any]

class PredictRequest(BaseModel):
    rows: List[Row]

# ======================
# Fonction d'interprétation
# ======================
def interpret_prediction(score: float) -> str:
    if score <= 0.10:
        return "Client sain"
    elif score <= 0.50:
        return "Client douteux"
    else:
        return "Fraudeur"

# ======================
# Chargement du modèle et transformeur
# ======================
@app.on_event('startup')
def load_artifacts():
    try:
        app.state.model = joblib.load(MODEL_PATH)
        logging.info(f"Modèle chargé depuis {MODEL_PATH}")
    except Exception as e:
        logging.error(f"Impossible de charger le modèle : {e}")
        raise RuntimeError(f"Impossible de charger le modèle : {e}")

    try:
        app.state.transformer = joblib.load(TRANSFORMER_PATH)
        logging.info(f"Transformeur chargé depuis {TRANSFORMER_PATH}")
    except Exception:
        app.state.transformer = None
        logging.info("Aucun transformeur trouvé, utilisation des valeurs brutes")

# ======================
# Endpoint Health
# ======================
@app.get("/health")
def health():
    return {
        'status': 'ok',
        'model_loaded': hasattr(app.state, 'model')
    }

# ======================
# Endpoint Predict
# ======================
@app.post("/predict")
def predict(req: PredictRequest):
    if not hasattr(app.state, 'model'):
        raise HTTPException(status_code=500, detail="Modèle non chargé")

    rows = [r.record for r in req.rows]
    df = pd.DataFrame(rows)

    if app.state.transformer:
        X = app.state.transformer.transform(df)
    else:
        X = df.values

    probs = app.state.model.predict_proba(X)[:, 1]
    classes = app.state.model.predict(X)
    interpretation = [interpret_prediction(p) for p in probs]

    # Préparer le résultat lisible
    results = []
    for i in range(len(df)):
        results.append({
            'record': rows[i],
            'pred_class': int(classes[i]),
            'pred_proba': float(probs[i]),
            'interpretation': interpretation[i]
        })

    return {'predictions': results}
