# analyse_predictions.py
# Script pour analyser les prédictions d'un modèle LightGBM sur le dataset creditcard

import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Chemin vers le fichier de prédictions
PREDICTIONS_FILE = "predictions/predictions.csv"

# Lecture du fichier
df_pred = pd.read_csv(PREDICTIONS_FILE)

# Aperçu du fichier
print("=== Aperçu des 5 premières lignes ===")
print(df_pred.head())

# Vérifier les colonnes disponibles
print("\n=== Colonnes du fichier ===")
print(df_pred.columns.tolist())

# Distribution des classes prédites
print("\n=== Distribution des classes prédites ===")
print(df_pred['pred_class'].value_counts())

# Description des probabilités prédites
print("\n=== Statistiques des probabilités prédites ===")
print(df_pred['pred_proba'].describe())

# Rapport de classification complet
print("\n=== Classification Report ===")
print(classification_report(df_pred['Class'], df_pred['pred_class']))

# ROC-AUC score
roc_auc = roc_auc_score(df_pred['Class'], df_pred['pred_proba'])
print(f"\nROC AUC: {roc_auc:.4f}")

# Matrice de confusion
cm = confusion_matrix(df_pred['Class'], df_pred['pred_class'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Classe prédite")
plt.ylabel("Classe réelle")
plt.title("Matrice de confusion")
plt.show()
