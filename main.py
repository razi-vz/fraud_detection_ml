# main.py
# Point d'entrée principal
# Usage : python main.py

import sys
sys.path.insert(0, "src")

from data_preparation import generate_fraud_dataset, prepare_data
from train import train_and_evaluate
import os


def main():
    print("\n" + "="*55)
    print("  Fraud Detection — ML Project")
    print("="*55)

    # 1. Générer le dataset
    print("\n1. Génération du dataset...")
    df = generate_fraud_dataset(n_samples=50000)
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/fraud_data.csv", index=False)
    print("   Dataset sauvegardé : data/fraud_data.csv")

    # 2. Préparer les données
    print("\n2. Préparation des données...")
    X_train, X_test, y_train, y_test, feature_cols = prepare_data(df)

    # 3. Entraîner les modèles
    print("\n3. Entraînement des modèles...")
    df_results, best_model, best_name = train_and_evaluate(
        X_train, X_test, y_train, y_test
    )

    print("\n" + "="*55)
    print(f"  Projet terminé !")
    print(f"  Lance l'app : streamlit run app.py")
    print("="*55)


if __name__ == "__main__":
    main()