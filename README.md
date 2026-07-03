# 🛡️ Fraud Detection ML — Détection de Fraude Bancaire

![Python](https://img.shields.io/badge/Python-3.14-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-F1%3D0.999-green)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

Système de détection de fraude bancaire avec Machine Learning.
Comparaison de 4 modèles sur 50 000 transactions simulées avec gestion du déséquilibre des classes via SMOTE.

---

## 🎯 Objectif

Détecter automatiquement les transactions frauduleuses en utilisant :
- Un dataset de 50 000 transactions (5% de fraudes)
- SMOTE pour équilibrer les classes
- 4 modèles ML comparés avec des métriques adaptées à la fraude

---

## 🏆 Résultats obtenus

| Modèle | F1-Score | ROC-AUC | Precision | Recall |
|---|---|---|---|---|
| Logistic Regression | 0.981 | 0.9996 | 0.980 | 0.982 |
| Random Forest | 0.994 | 1.000 | 0.996 | 0.992 |
| Gradient Boosting | 0.996 | 1.000 | 0.996 | 0.996 |
| **XGBoost** | **0.999** | **1.000** | **0.998** | **1.000** |

> **XGBoost détecte 100% des fraudes** avec une précision de 99.8%.
> SMOTE a permis d'équilibrer le dataset de 2000 à 38000 exemples de fraudes.

---

## 🛠️ Technologies

| Catégorie | Outils |
|---|---|
| Langage | Python 3.14 |
| ML | scikit-learn, XGBoost |
| Rééchantillonnage | imbalanced-learn (SMOTE) |
| Visualisation | matplotlib, seaborn, plotly |
| Interface web | Streamlit |
| Versioning | Git / GitHub |

---

## 📁 Structure du projet
---

## ⚡ Installation

```bash
# 1. Cloner le projet
git clone https://github.com/razi-vz/fraud_detection_ml.git
cd fraud_detection_ml

# 2. Environnement virtuel
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS / Linux

# 3. Installer les dépendances
pip install pandas numpy scikit-learn imbalanced-learn xgboost matplotlib seaborn streamlit plotly joblib
```

---

## 🚀 Utilisation

### Interface web
```bash
streamlit run app.py
```

### Ligne de commande
```bash
python main.py
```

---

## 📊 Features utilisées

| Feature | Description |
|---|---|
| amount | Montant de la transaction ($) |
| hour | Heure de la transaction (0-23) |
| day_of_week | Jour de la semaine (0-6) |
| distance_from_home | Distance du domicile (km) |
| distance_last_txn | Distance depuis la dernière transaction (km) |
| ratio_to_median | Ratio au montant médian habituel |
| repeat_retailer | Commerçant habituel (0/1) |
| used_chip | Carte à puce utilisée (0/1) |
| used_pin | Code PIN utilisé (0/1) |
| online_order | Commande en ligne (0/1) |

---

## 🧠 Pourquoi SMOTE ?

Le dataset est déséquilibré : seulement **5% de fraudes**.
Sans correction, le modèle ignorerait les fraudes car il est plus facile de tout prédire comme légitime.

SMOTE crée des exemples synthétiques de fraudes pour équilibrer le dataset :
- **Avant SMOTE** : 2 000 fraudes / 40 000 transactions
- **Après SMOTE** : 38 000 fraudes / 76 000 transactions

---

## ⚠️ Avertissement

> Ce projet utilise des données **synthétiques générées**.

---

## 👤 Auteur

**razi-vz** — Projet portfolio Data Science / AI

---

## 📄 Licence

MIT License — libre d'utilisation et de modification.
