# app.py
# Interface Streamlit pour la détection de fraude

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import joblib
import os
import sys

sys.path.insert(0, "src")
from data_preparation import generate_fraud_dataset, prepare_data
from train import build_models, apply_smote, evaluate, plot_roc_curves

# ── Configuration ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detection",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Détection de Fraude Bancaire")
st.markdown("Système ML de détection de transactions frauduleuses — **50 000 transactions simulées**")
st.markdown("---")

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("⚙️ Paramètres")
n_samples = st.sidebar.slider("Nombre de transactions", 10000, 100000, 50000, 5000)
test_size = st.sidebar.slider("Taille du test (%)", 10, 30, 20) / 100
use_smote = st.sidebar.checkbox("Utiliser SMOTE", value=True)
st.sidebar.markdown("---")
st.sidebar.markdown("Projet Portfolio — AI/Data Science")

# ── Génération des données ────────────────────────────────────────────────────
@st.cache_data
def load_data(n):
    return generate_fraud_dataset(n_samples=n)

with st.spinner("Génération du dataset..."):
    df = load_data(n_samples)

# ── Métriques dataset ─────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total transactions",     f"{len(df):,}")
col2.metric("Transactions légitimes", f"{(df['is_fraud']==0).sum():,}")
col3.metric("Fraudes détectées",      f"{df['is_fraud'].sum():,}")
col4.metric("Taux de fraude",         f"{df['is_fraud'].mean():.1%}")

st.markdown("---")

# ── Visualisations EDA ────────────────────────────────────────────────────────
st.subheader("📊 Analyse Exploratoire")

col_left, col_right = st.columns(2)

with col_left:
    st.markdown("**Distribution des montants**")
    fig1 = go.Figure()
    fig1.add_trace(go.Histogram(
        x=df[df["is_fraud"]==0]["amount"].clip(upper=500),
        name="Légitime", opacity=0.7, marker_color="#2196F3", nbinsx=50
    ))
    fig1.add_trace(go.Histogram(
        x=df[df["is_fraud"]==1]["amount"].clip(upper=500),
        name="Fraude", opacity=0.7, marker_color="#E91E63", nbinsx=50
    ))
    fig1.update_layout(barmode="overlay", height=300, xaxis_title="Montant ($)")
    st.plotly_chart(fig1, use_container_width=True)

with col_right:
    st.markdown("**Fraudes par heure de la journée**")
    fraud_by_hour = df[df["is_fraud"]==1]["hour"].value_counts().sort_index()
    fig2 = px.bar(x=fraud_by_hour.index, y=fraud_by_hour.values,
                  color=fraud_by_hour.values, color_continuous_scale="Reds")
    fig2.update_layout(height=300, xaxis_title="Heure",
                       yaxis_title="Nombre de fraudes", showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)

st.markdown("---")

# ── Entraînement ──────────────────────────────────────────────────────────────
st.subheader("🤖 Entraînement des modèles")

if st.button("🚀 Lancer la détection de fraude", type="primary"):
    from sklearn.metrics import (roc_auc_score, f1_score, precision_score,
                                 recall_score, average_precision_score)

    X_train, X_test, y_train, y_test, feature_cols = prepare_data(df, test_size)

    if use_smote:
        X_train, y_train = apply_smote(X_train, y_train)

    models    = build_models()
    results   = []
    all_probs = {}

    progress = st.progress(0)
    for i, (name, pipeline) in enumerate(models.items()):
        with st.spinner(f"Entraînement {name}..."):
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            y_prob = pipeline.predict_proba(X_test)[:, 1]
            all_probs[name] = y_prob
            results.append({
                "Modèle"        : name,
                "ROC-AUC"       : round(roc_auc_score(y_test, y_prob), 4),
                "F1-Score"      : round(f1_score(y_test, y_pred), 4),
                "Precision"     : round(precision_score(y_test, y_pred), 4),
                "Recall"        : round(recall_score(y_test, y_pred), 4),
                "Avg Precision" : round(average_precision_score(y_test, y_prob), 4),
            })
        progress.progress((i + 1) / len(models))

    st.success("Entraînement terminé ✓")
    df_results = pd.DataFrame(results)
    st.dataframe(df_results, use_container_width=True, hide_index=True)

    best = df_results.loc[df_results["F1-Score"].idxmax()]
    st.info(f"Meilleur modèle : **{best['Modèle']}** — F1={best['F1-Score']} | ROC-AUC={best['ROC-AUC']}")

    # Courbes ROC
    st.subheader("📈 Courbes ROC")
    fig_roc = go.Figure()
    colors  = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63"]
    from sklearn.metrics import roc_curve
    for (name, probs), color in zip(all_probs.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc = roc_auc_score(y_test, probs)
        fig_roc.add_trace(go.Scatter(
            x=fpr, y=tpr,
            name=f"{name} (AUC={auc:.3f})",
            line=dict(color=color, width=2)
        ))
    fig_roc.add_trace(go.Scatter(
        x=[0,1], y=[0,1],
        line=dict(dash="dash", color="gray"),
        name="Aléatoire"
    ))
    fig_roc.update_layout(height=450,
                          xaxis_title="False Positive Rate",
                          yaxis_title="True Positive Rate")
    st.plotly_chart(fig_roc, use_container_width=True)

    # Sauvegarder le meilleur modèle
    os.makedirs("models", exist_ok=True)
    best_pipeline = models[best["Modèle"]]
    joblib.dump(best_pipeline, "models/best_model.pkl")

    # Sauvegarder dans session_state pour réutilisation
    st.session_state["best_pipeline"]  = best_pipeline
    st.session_state["feature_cols"]   = feature_cols
    st.session_state["X_test"]         = X_test
    st.session_state["y_test"]         = y_test
    st.session_state["model_trained"]  = True

# ── Tester une transaction ─────────────────────────────────────────────────────
st.markdown("---")
st.subheader("🔍 Tester une transaction")

c1, c2, c3  = st.columns(3)
amount       = c1.number_input("Montant ($)", 0.0, 10000.0, 150.0)
hour         = c2.slider("Heure", 0, 23, 14)
day          = c3.slider("Jour semaine", 0, 6, 2)
dist_home    = c1.number_input("Distance domicile (km)", 0.0, 500.0, 5.0)
dist_last    = c2.number_input("Distance dernière txn (km)", 0.0, 500.0, 2.0)
ratio        = c3.number_input("Ratio au médian", 0.1, 10.0, 1.2)
repeat       = c1.selectbox("Commerçant habituel", [1, 0])
chip         = c2.selectbox("Carte à puce", [1, 0])
pin          = c3.selectbox("Code PIN utilisé", [1, 0])
online       = c1.selectbox("Commande en ligne", [0, 1])

if st.button("🔎 Analyser cette transaction"):
    if "best_pipeline" not in st.session_state:
        st.warning("Lance d'abord l'entraînement en cliquant sur 🚀 Lancer la détection de fraude")
    else:
        best_pipeline = st.session_state["best_pipeline"]
        transaction   = pd.DataFrame([{
            "amount": amount, "hour": hour, "day_of_week": day,
            "distance_from_home": dist_home, "distance_last_txn": dist_last,
            "ratio_to_median": ratio, "repeat_retailer": repeat,
            "used_chip": chip, "used_pin": pin, "online_order": online,
        }])
        prob  = best_pipeline.predict_proba(transaction)[0, 1]
        pred  = best_pipeline.predict(transaction)[0]
        risk  = "🔴 FRAUDE DÉTECTÉE" if pred == 1 else "🟢 TRANSACTION LÉGITIME"
        color = "error" if pred == 1 else "success"
        getattr(st, color)(f"{risk} — Probabilité de fraude : {prob:.1%}")

# ── Explainability SHAP ───────────────────────────────────────────────────────
st.markdown("---")
st.subheader("🧠 Explainability SHAP")
st.markdown("""
**SHAP** explique POURQUOI le modèle détecte une fraude.
Conforme à l'**AI Act européen 2024**.
""")

if st.button("🧠 Générer les explications SHAP", type="primary"):
    if "best_pipeline" not in st.session_state:
        st.warning("Lance d'abord l'entraînement en cliquant sur 🚀 Lancer la détection de fraude")
    else:
        from explainability import explain_model, explain_single_transaction

        best_pipeline = st.session_state["best_pipeline"]
        X_test        = st.session_state["X_test"]
        y_test        = st.session_state["y_test"]
        feature_cols  = st.session_state["feature_cols"]

        with st.spinner("Calcul des valeurs SHAP..."):
            explainer, shap_values, shap_fraud = explain_model(
                best_pipeline, X_test, X_test,
                feature_cols, n_samples=200
            )

        st.success("Explications SHAP générées ✓")

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.markdown("**Importance globale des features**")
            st.image("reports/figures/shap_importance.png")
        with col_s2:
            st.markdown("**Impact sur les prédictions**")
            st.image("reports/figures/shap_beeswarm.png")

        # Explication d'une transaction frauduleuse
        st.markdown("---")
        st.markdown("**Explication d'une transaction suspecte**")
        fraud_indices = y_test[y_test == 1].index[:5]
        if len(fraud_indices) > 0:
            sample_fraud = X_test.loc[fraud_indices[0:1]]
            scaler_shap  = best_pipeline.named_steps["scaler"]
            explanation  = explain_single_transaction(
                explainer, sample_fraud, scaler_shap, feature_cols
            )
            st.dataframe(explanation.round(4), use_container_width=True, hide_index=True)
            st.info("👆 Les features avec un **Impact SHAP positif élevé** sont les principales raisons de la détection de fraude.")

st.caption("⚠️ Ce modèle est éducatif uniquement — pas un conseil financier.")