import os
import pandas as pd
import json
import tempfile

def setup_kaggle_credentials():
    """Configure les identifiants Kaggle de manière sécurisée"""
    
    # Méthode 1: Variables d'environnement (RECOMMANDÉ pour production)
    username = os.getenv('KAGGLE_USERNAME')
    key = os.getenv('KAGGLE_KEY')
    
    if username and key:
        print("✅ Identifiants trouvés dans les variables d'environnement")
        return True
    
    # Méthode 2: Fichier kaggle.json existant
    kaggle_path = os.path.expanduser("~/.kaggle/kaggle.json")
    if os.path.exists(kaggle_path):
        print("✅ Fichier kaggle.json trouvé")
        return True
    
    # Méthode 3: Demander à l'utilisateur (pour développement local uniquement)
    print("🔑 Configuration Kaggle nécessaire")
    print("Choisissez une méthode:")
    print("1. Variables d'environnement (recommandé)")
    print("2. Fichier kaggle.json")
    print("3. Configuration temporaire (dev seulement)")
    
    choice = input("Votre choix (1-3): ").strip()
    
    if choice == "1":
        print("\nDéfinissez ces variables d'environnement:")
        print("export KAGGLE_USERNAME='votre_username'")
        print("export KAGGLE_KEY='votre_key'")
        return False
        
    elif choice == "2":
        print(f"\nPlacez votre kaggle.json dans: {kaggle_path}")
        return False
        
    elif choice == "3":
        # UNIQUEMENT pour développement local
        username = input("Username Kaggle: ").strip()
        key = input("API Key Kaggle: ").strip()
        
        if username and key:
            # Créer temporairement le fichier (NE VA PAS SUR GIT)
            os.makedirs(os.path.dirname(kaggle_path), exist_ok=True)
            with open(kaggle_path, 'w') as f:
                json.dump({"username": username, "key": key}, f)
            print("⚠️  Configuration temporaire créée")
            return True
    
    return False

def download_dataset():
    """Télécharge le dataset de manière sécurisée"""
    
    # Vérifier la configuration
    if not setup_kaggle_credentials():
        print("❌ Configuration requise avant de continuer")
        return None
    
    try:
        import kaggle
        
        # Créer le répertoire
        download_path = "data/raw/"
        os.makedirs(download_path, exist_ok=True)
        
        print("📥 Téléchargement du dataset...")
        
        # Télécharger
        kaggle.api.dataset_download_files(
            'mlg-ulb/creditcardfraud',
            path=download_path,
            unzip=True
        )
        
        print("✅ Téléchargement terminé!")
        
        # Trouver le CSV
        csv_files = []
        for root, dirs, files in os.walk(download_path):
            for file in files:
                if file.endswith('.csv'):
                    csv_files.append(os.path.join(root, file))
        
        if csv_files:
            df = pd.read_csv(csv_files[0])
            print(f"📊 Dataset chargé: {df.shape}")
            print(f"🎯 Classes: {df['Class'].value_counts()}")
            print(df.head())
            return df
        else:
            print("❌ Aucun CSV trouvé")
            return None
            
    except ImportError:
        print("❌ Installez: pip install kaggle")
        return None
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return None

# Alternative: Dataset synthétique (aucune authentification requise)
def create_synthetic_dataset():
    """Crée un dataset synthétique pour les tests"""
    print("🎯 Création d'un dataset synthétique...")
    
    try:
        from sklearn.datasets import make_classification
        import numpy as np
        
        # Générer des données similaires
        X, y = make_classification(
            n_samples=10000,
            n_features=30,
            n_informative=20,
            n_classes=2,
            weights=[0.998, 0.002],
            random_state=42
        )
        
        # Créer le DataFrame
        feature_names = [f'V{i}' for i in range(1, 29)] + ['Amount']
        df = pd.DataFrame(X[:, :29], columns=feature_names)
        df['Amount'] = np.abs(X[:, -1]) * 500
        df['Class'] = y
        df['Time'] = np.arange(len(df))
        
        # Réorganiser les colonnes
        cols = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount', 'Class']
        df = df[cols]
        
        print("✅ Dataset synthétique créé!")
        print(f"📊 Shape: {df.shape}")
        print(f"🎯 Classes: {df['Class'].value_counts()}")
        print(df.head())
        
        # Sauvegarder
        os.makedirs("data/raw", exist_ok=True)
        df.to_csv("data/raw/creditcard_synthetic.csv", index=False)
        print("💾 Sauvegardé dans: data/raw/creditcard_synthetic.csv")
        
        return df
        
    except ImportError:
        print("❌ Installez: pip install scikit-learn")
        return None

# Point d'entrée principal
if __name__ == "__main__":
    print("🔍 Test du dataset Credit Card Fraud")
    print("=" * 40)
    
    # Option 1: Dataset réel
    df = download_dataset()
    
    # Option 2: Dataset synthétique si échec
    if df is None:
        print("\n🔄 Utilisation du dataset synthétique...")
        df = create_synthetic_dataset()
    
    if df is not None:
        print("\n✅ Dataset prêt pour l'analyse!")
    else:
        print("\n❌ Impossible de charger un dataset")

# IMPORTANT: Créez un fichier .gitignore
gitignore_content = """
# Fichiers de configuration sensibles
.kaggle/
kaggle.json
*.key
.env

# Données
data/
*.csv
*.zip

# Modèles
models/
*.joblib
*.pkl

# Logs
logs/
*.log

# Cache Python
__pycache__/
*.pyc
*.pyo
"""

print("\n📝 N'oubliez pas de créer un .gitignore avec:")
print(gitignore_content)