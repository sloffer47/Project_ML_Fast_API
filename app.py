from fastapi import FastAPI
import joblib
import pandas as pd

# Charger le modèle et le transformer
transformer = joblib.load("models/transformer_creditcard.joblib")
model = joblib.load("models/creditcard_model/model.joblib")

app = FastAPI()

@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])
    X_transformed = transformer.transform(df)
    pred_class = model.predict(X_transformed)
    pred_proba = model.predict_proba(X_transformed)[:,1]
    return {"pred_class": int(pred_class[0]), "pred_proba": float(pred_proba[0])}
