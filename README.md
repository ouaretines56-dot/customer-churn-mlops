# customer-churn-mlops
# Customer Churn MLOps (Telco Dataset)

Projet collaboratif MLOps (GitHub + Optuna + MLflow) pour prédire le désabonnement clients (**Churn**).

## Répartition du travail
- **Étudiant A** : Création du dépôt, prétraitement commun, optimisation **Random Forest** (`feat/optuna-random-forest`), évaluation finale et enregistrement dans le MLflow Model Registry.
- **Étudiant B** : Optimisation **Logistic Regression** (`feat/optuna-logistic-regression`) et revue de code.

## Lancement du serveur MLflow
```bash
conda activate mlflow-env
mlflow ui
