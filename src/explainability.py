# src/explainability.py
# Explainability avec SHAP — pourquoi le modèle a détecté une fraude ?
# Conforme à l'AI Act européen 2024

import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os


def explain_model(model, X_train, X_test, feature_cols: list, n_samples: int = 100):
    """
    Génère les explications SHAP pour le modèle.

    SHAP = SHapley Additive exPlanations
    Explique POURQUOI le modèle prédit une fraude pour chaque transaction.
    C'est obligatoire en Europe depuis l'AI Act 2024.

    Paramètres :
        model        : le modèle entraîné (pipeline sklearn)
        X_train      : données d'entraînement
        X_test       : données de test
        feature_cols : noms des features
        n_samples    : nombre d'exemples pour calculer SHAP
    """
    print("\n  Calcul des valeurs SHAP...")

    # Extraire le modèle du pipeline
    classifier = model.named_steps["model"]
    scaler     = model.named_steps["scaler"]

    # Transformer les données avec le scaler
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # Prendre un échantillon pour accélérer le calcul
    X_sample = X_test_scaled[:n_samples]

    # Créer l'explainer SHAP
    explainer   = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(X_sample)

    # Pour la classification binaire, prendre les valeurs pour la classe fraude (1)
    if isinstance(shap_values, list):
        shap_fraud = shap_values[1]
    else:
        shap_fraud = shap_values

    os.makedirs("reports/figures", exist_ok=True)

    # ── Graphique 1 : Feature Importance globale ──────────────────────────────
    print("  Génération du graphique feature importance SHAP...")
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_fraud, X_sample,
        feature_names=feature_cols,
        plot_type="bar",
        show=False,
    )
    plt.title("SHAP — Importance des features pour la détection de fraude", fontsize=13)
    plt.tight_layout()
    plt.savefig("reports/figures/shap_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Sauvegardé : reports/figures/shap_importance.png")

    # ── Graphique 2 : Beeswarm plot ───────────────────────────────────────────
    print("  Génération du beeswarm plot SHAP...")
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_fraud, X_sample,
        feature_names=feature_cols,
        show=False,
    )
    plt.title("SHAP — Impact des features sur la prédiction de fraude", fontsize=13)
    plt.tight_layout()
    plt.savefig("reports/figures/shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Sauvegardé : reports/figures/shap_beeswarm.png")

    return explainer, shap_values, shap_fraud


def explain_single_transaction(explainer, transaction: pd.DataFrame,
                                scaler, feature_cols: list) -> dict:
    """
    Explique POURQUOI une transaction spécifique est classée comme fraude.
    Retourne les features les plus importantes pour cette décision.
    """
    # Transformer la transaction
    transaction_scaled = scaler.transform(transaction)

    # Calculer les valeurs SHAP pour cette transaction
    shap_vals = explainer.shap_values(transaction_scaled)

    if isinstance(shap_vals, list):
        shap_transaction = shap_vals[1][0]
    else:
        shap_transaction = shap_vals[0]

    # Créer un DataFrame avec les explications
    explanation = pd.DataFrame({
        "Feature"   : feature_cols,
        "Valeur"    : transaction.values[0],
        "Impact SHAP": shap_transaction,
    })
    explanation = explanation.reindex(
        explanation["Impact SHAP"].abs().sort_values(ascending=False).index
    )

    return explanation