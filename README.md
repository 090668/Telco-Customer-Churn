# 📊 Telco Customer Churn Prediction

> Projet Data Science end-to-end : analyse du churn client, prédiction des risques de départ et proposition d'actions marketing ciblées pour un opérateur télécom.

![Python](https://img.shields.io/badge/Python-3.12.3-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.9.0-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-3.3.0-green)
![Pandas](https://img.shields.io/badge/Pandas-3.0.3-purple)
![Status](https://img.shields.io/badge/Status-Complet-brightgreen)

---
## 🎯 Objectif

Un opérateur télécom constate que **26,54 % quittent le service chaque année**.

L'objectif de ce projet est de :

1. **Identifier** les clients présentant un risque de churn.
2. **Comprendre** les principaux facteurs associés au départ des clients.
3. **Prédire** le churn à l'aide de modèles de Machine Learning.
4. **Proposer** des actions marketing ciblées par segment de risque.

---

## 📁 Structure du projet

```text
Telco-Customer-Churn/
│
├── 📁 data/
│   ├── Dataset.csv                    # Données originales IBM Telco
│   └── telco_cleaned.csv              # Données nettoyées
│
├── 📁 notebooks/
│   └── telco_churn_analysis.ipynb     # Notebook principal
│
├── 📁 outputs/
│   └── plan_marketing_segments.csv    # Clients segmentés par niveau de risque
│
├── 📄 README.md                       # Documentation du projet
└── 📄 requirements.txt                # Dépendances Python
```

---
## 📦 Dataset

| Info | Détail |
|---|---|
| Source | [IBM Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| Lignes | 7 043 clients |
| Colonnes | 21 variables |
| Variable cible | `Churn` (Yes / No) |
| Déséquilibre | 73.5% No — 26.5% Yes |

---

## 🔄 Pipeline complet

### Étape 1 — Chargement & exploration

- Lecture du fichier CSV avec Pandas
- Vérification des dimensions, types et valeurs manquantes
- Détection de **11 valeurs cachées** dans `TotalCharges` (espaces vides)

### Étape 2 — Nettoyage des données

- Correction du type de `TotalCharges` : `str` → `float64`
- Remplacement des valeurs `"No internet service"` et `"No phone service"` par `"No"`
- `SeniorCitizen` déjà encodé en 0/1 — conservé tel quel
- Suppression de `TotalCharges` (corrélation 0.83 avec `tenure` — redondante)
- Suppression de `customerID` (identifiant inutile pour la modélisation)

### Étape 3 — Analyse exploratoire (EDA)

Principaux insights identifiés :

| Facteur | Taux de Churn | Niveau de risque |
|---|---|---|
| Paiement Electronic check | **45%** | 🔴 Critique |
| Contrat Month-to-month | **43%** | 🔴 Critique |
| Internet Fiber optic | **42%** | 🔴 Critique |
| Senior Citizen | **42%** | 🟠 Élevé |
| Sans TechSupport | **31%** | 🟠 Élevé |
| Sans OnlineSecurity | **31%** | 🟠 Élevé |

> **Insight clé** : Le churn est particulièrement élevé chez les clients ayant une faible ancienneté.
> Ancienneté faible + facture mensuelle élevée = profil à risque.

### Étape 4 — Encodage & normalisation

- **Label Encoding** : colonnes binaires Yes/No → 0/1
- **One-Hot Encoding** : `InternetService`, `Contract`, `PaymentMethod` (`drop_first=True`)
- **StandardScaler** : `tenure` et `MonthlyCharges` normalisés (moyenne=0, std=1)
- Dataset final : **7 043 lignes × 22 colonnes**, 0 NaN

### Étape 5 — Modélisation

3 modèles entraînés et comparés (split 80/20, `stratify=y`) :

| Modèle | AUC-ROC | AUC-ROC (CV 5-fold) | Recall Churn | Precision Churn |
|---|---|---|---|---|
| **Régression Logistique (seuil 0.45)** | **0.839** | **0.843 ±0.014** | **82%** | 48% |
| XGBoost | 0.842 | — | 80% | 51% |
| Random Forest | 0.823 | 0.819 ±0.013 | 63% | 55% |

> ✅ **Modèle retenu : Régression Logistique avec seuil optimisé à 0.45**
>
> Meilleur recall parmi les configurations comparées (82%) — 305 churners détectés sur 374.
>
> La Régression Logistique présente une performance proche de XGBoost, avec l'avantage d'être plus simple et interprétable.

### Étape 6 — Optimisation du seuil

Le seuil par défaut (0.50) a été abaissé à **0.45** pour améliorer la détection des churners :

| Seuil | Recall | Precision | Churners détectés |
|---|---|---|---|
| 0.50 | 78% | 51% | 290 / 374 |
| **0.45 ✅** | **82%** | **48%** | **305 / 374** |
| 0.30 | 93% | 43% | 348 / 374 |

> Abaisser le seuil = détecter plus de churners au prix de quelques faux positifs — acceptable métier.

### Étape 7 — Segmentation marketing

4 segments définis selon le score de churn prédit :

| Segment | Score de churn | Clients | Tenure moyen | Facture moyenne | Action recommandée |
|---|---|---|---|---|---|
| 🔴 Critique | > 70% | **1 757 (24.9%)** | 12.62 mois | 81.26 USD/mois | Appel immédiat + offre personnalisée |
| 🟠 Élevé | 50-70% | 1 097 (15.6%) | 23.64 mois | 68.96 USD/mois | Email urgent + SMS |
| 🔵 Modéré | 30-50% | 1 192 (16.9%) | 27.12 mois | 58.73 USD/mois | Campagne email automatique |
| 🟢 Faible | ≤ 30% | 2 997 (42.6%) | 49.24 mois | 55.95 USD/mois | Fidélisation + upsell |

**Profil type du client critique :**

- Contrat **Month-to-month**
- Internet **Fiber optic**
- Ancienneté moyenne de **12.62 mois**
- Facture mensuelle moyenne de **81.26$**
- Paiement par **Electronic check**
- Score moyen de churn de **82%**

---