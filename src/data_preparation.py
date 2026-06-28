# src/data_preparation.py
# Téléchargement et préparation du dataset de fraude bancaire

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os


def generate_fraud_dataset(n_samples: int = 50000) -> pd.DataFrame:
    """
    Génère un dataset synthétique réaliste de transactions bancaires.
    5% de fraudes — comme dans la réalité.
    """
    np.random.seed(42)
    n_fraud  = int(n_samples * 0.05)
    n_legit  = n_samples - n_fraud

    # ── Transactions légitimes ────────────────────────────────────────────────
    legit = pd.DataFrame({
        "amount"            : np.random.exponential(scale=50, size=n_legit),
        "hour"              : np.random.randint(6, 23, size=n_legit),
        "day_of_week"       : np.random.randint(0, 7, size=n_legit),
        "distance_from_home": np.random.exponential(scale=5, size=n_legit),
        "distance_last_txn" : np.random.exponential(scale=2, size=n_legit),
        "ratio_to_median"   : np.random.normal(1.0, 0.3, size=n_legit).clip(0.1, 5),
        "repeat_retailer"   : np.random.choice([0, 1], size=n_legit, p=[0.2, 0.8]),
        "used_chip"         : np.random.choice([0, 1], size=n_legit, p=[0.1, 0.9]),
        "used_pin"          : np.random.choice([0, 1], size=n_legit, p=[0.3, 0.7]),
        "online_order"      : np.random.choice([0, 1], size=n_legit, p=[0.7, 0.3]),
        "is_fraud"          : 0,
    })

    # ── Transactions frauduleuses ─────────────────────────────────────────────
    fraud = pd.DataFrame({
        "amount"            : np.random.exponential(scale=200, size=n_fraud),
        "hour"              : np.random.choice([0,1,2,3,4,22,23], size=n_fraud),
        "day_of_week"       : np.random.randint(0, 7, size=n_fraud),
        "distance_from_home": np.random.exponential(scale=50, size=n_fraud),
        "distance_last_txn" : np.random.exponential(scale=30, size=n_fraud),
        "ratio_to_median"   : np.random.normal(3.0, 1.0, size=n_fraud).clip(1, 10),
        "repeat_retailer"   : np.random.choice([0, 1], size=n_fraud, p=[0.7, 0.3]),
        "used_chip"         : np.random.choice([0, 1], size=n_fraud, p=[0.7, 0.3]),
        "used_pin"          : np.random.choice([0, 1], size=n_fraud, p=[0.8, 0.2]),
        "online_order"      : np.random.choice([0, 1], size=n_fraud, p=[0.3, 0.7]),
        "is_fraud"          : 1,
    })

    df = pd.concat([legit, fraud]).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"Dataset : {len(df)} transactions | Fraudes : {df['is_fraud'].mean():.1%}")
    return df


def prepare_data(df: pd.DataFrame, test_size: float = 0.2):
    """
    Prépare les données pour l'entraînement.
    Retourne X_train, X_test, y_train, y_test.
    """
    feature_cols = [
        "amount", "hour", "day_of_week",
        "distance_from_home", "distance_last_txn",
        "ratio_to_median", "repeat_retailer",
        "used_chip", "used_pin", "online_order",
    ]

    X = df[feature_cols]
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=42
    )

    print(f"Train : {len(X_train)} | Test : {len(X_test)}")
    print(f"Fraudes train : {y_train.mean():.1%} | Fraudes test : {y_test.mean():.1%}")

    return X_train, X_test, y_train, y_test, feature_cols


if __name__ == "__main__":
    df = generate_fraud_dataset()
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/fraud_data.csv", index=False)
    print("Dataset sauvegardé : data/fraud_data.csv")
    X_train, X_test, y_train, y_test, cols = prepare_data(df)