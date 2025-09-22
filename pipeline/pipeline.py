"""
pipeline.py - Pipeline complet : build_features → train → predict
"""

import os
import subprocess
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Chemins principaux
RAW_DATA = "data/raw/creditcard/creditcard.csv"
TRANSFORMER_PATH = "models/transformer_creditcard.joblib"
MODEL_DIR = "models/creditcard_model"
PREDICTIONS_DIR = "predictions"
TARGET_COL = "Class"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PREDICTIONS_DIR, exist_ok=True)

def run_pipeline():
    logging.info("=== Étape 1 : Build Features ===")
    subprocess.run([
        "python", "src/features/build_features.py",
        "--input", RAW_DATA,
        "--target", TARGET_COL,
        "--out", TRANSFORMER_PATH
    ], check=True)
    
    logging.info("=== Étape 2 : Train Model ===")
    subprocess.run([
        "python", "src/models/train.py",
        "--input", RAW_DATA,
        "--transformer", TRANSFORMER_PATH,
        "--out", MODEL_DIR,
        "--target", TARGET_COL
    ], check=True)

    logging.info("=== Étape 3 : Predict ===")
    PREDICTIONS_FILE = os.path.join(PREDICTIONS_DIR, "predictions.csv")
    subprocess.run([
        "python", "src/models/predict.py",
        "--input", RAW_DATA,
        "--model", os.path.join(MODEL_DIR, "model.joblib"),
        "--transformer", TRANSFORMER_PATH,
        "--out", PREDICTIONS_FILE
    ], check=True)

    logging.info("=== Pipeline terminé ! Prédictions disponibles dans %s ===", PREDICTIONS_FILE)

if __name__ == "__main__":
    run_pipeline()
