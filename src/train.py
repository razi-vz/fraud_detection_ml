# src/train.py
# Entraînement et comparaison des modèles de détection de fraude

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing   import StandardScaler
from sklearn.pipeline        import Pipeline
from sklearn.metrics         import (
    classification_report, confusion_matrix,
    roc_auc_score, average_precision_score,
    f1_score, precision_score, recall_score,
    roc_curve, precision_recall_curve,
)
from imblearn.over_sampling  import SMOTE
from xgboost                 import XGBClassifier


def apply_smote(X_train, y_train):
    """
    SMOTE = Synthetic Minority Oversampling Technique.
    Crée des exemples synthétiques de fraudes pour équilibrer le dataset.
    Sans ça, le modèle ignorerait les fraudes car elles sont rares (5%).
    """
    print("Application de SMOTE pour équilibrer les classes...")
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f"  Avant SMOTE : {y_train.sum()} fraudes / {len(y_train)} transactions")
    print(f"  Après SMOTE : {y_res.sum()} fraudes / {len(y_res)} transactions")
    return X_res, y_res


def build_models() -> dict:
    """Définit les 4 modèles à comparer."""
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  LogisticRegression(
                C=0.1, class_weight="balanced",
                max_iter=1000, random_state=42
            )),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  RandomForestClassifier(
                n_estimators=200, max_depth=10,
                class_weight="balanced", random_state=42, n_jobs=-1
            )),
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  GradientBoostingClassifier(
                n_estimators=200, learning_rate=0.05,
                max_depth=4, random_state=42
            )),
        ]),
        "XGBoost": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  XGBClassifier(
                n_estimators=200, learning_rate=0.05,
                max_depth=4, random_state=42,
                eval_metric="logloss", verbosity=0,
            )),
        ]),
    }


def evaluate(y_true, y_pred, y_prob, name: str) -> dict:
    """Calcule les métriques adaptées à la détection de fraude."""
    roc_auc  = roc_auc_score(y_true, y_prob)
    avg_prec = average_precision_score(y_true, y_prob)
    f1       = f1_score(y_true, y_pred)
    prec     = precision_score(y_true, y_pred)
    rec      = recall_score(y_true, y_pred)

    print(f"\n  {name}")
    print(f"    ROC-AUC      : {roc_auc:.4f}")
    print(f"    Avg Precision: {avg_prec:.4f}")
    print(f"    F1-Score     : {f1:.4f}")
    print(f"    Precision    : {prec:.4f}")
    print(f"    Recall       : {rec:.4f}")

    return {
        "Modèle": name, "ROC-AUC": roc_auc,
        "Avg Precision": avg_prec, "F1": f1,
        "Precision": prec, "Recall": rec,
    }


def plot_confusion_matrix(y_true, y_pred, name: str, ticker: str = ""):
    """Matrice de confusion pour visualiser les erreurs."""
    os.makedirs("reports/figures", exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Légitime", "Fraude"],
                yticklabels=["Légitime", "Fraude"])

def plot_roc_curves(y_true, all_probs: dict):
    """Courbes ROC pour tous les modèles."""
    os.makedirs("reports/figures", exist_ok=True)
    plt.figure(figsize=(8, 6))
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63"]
    for (name, probs), color in zip(all_probs.items(), colors):
        fpr, tpr, _ = roc_curve(y_true, probs)
        auc = roc_auc_score(y_true, probs)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=color, linewidth=2)
    plt.plot([0,1],[0,1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Courbes ROC — Comparaison des modèles")
    plt.legend()
    plt.tight_layout()
    plt.savefig("reports/figures/roc_curves.png", dpi=150)
    plt.close()
    print("Courbes ROC sauvegardées")




def train_and_evaluate(X_train, X_test, y_train, y_test):
    """Pipeline complet d'entraînement."""

    # Appliquer SMOTE
    X_train_res, y_train_res = apply_smote(X_train, y_train)

    models  = build_models()
    results = []
    all_probs = {}
    best_model, best_f1, best_name = None, 0, ""

    print("\n" + "="*55)
    print("  RÉSULTATS DES MODÈLES")
    print("="*55)

    for name, pipeline in models.items():
        pipeline.fit(X_train_res, y_train_res)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        metrics = evaluate(y_test, y_pred, y_prob, name)
        results.append(metrics)
        all_probs[name] = y_prob
        plot_confusion_matrix(y_test, y_pred, name)

        if metrics["F1"] > best_f1:
            best_f1, best_model, best_name = metrics["F1"], pipeline, name

    # Courbes ROC
    plot_roc_curves(y_test, all_probs)

    # Sauvegarder le meilleur modèle
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/best_model.pkl")
    print(f"\nMeilleur modèle : {best_name} (F1={best_f1:.4f})")
    print(f"Modèle sauvegardé : models/best_model.pkl")

    df_results = pd.DataFrame(results).set_index("Modèle")
    os.makedirs("reports", exist_ok=True)
    df_results.to_csv("reports/results.csv")
    print(df_results.round(4).to_string())

    return df_results, best_model, best_name