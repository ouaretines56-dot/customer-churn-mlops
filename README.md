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

## Optimisation Logistic Regression (Étudiant B)
Branche : `feat/optunalogistic-regression`

Lancer le serveur MLflow, puis dans un autre terminal :
```bash
conda activate mlflow-env
python src/train_lr.py
```
- Expérience MLflow : `Telco_Customer_Churn_Optuna`
- Run parent : `study_LogisticRegression` (30 trials, un child run par trial)
- Hyperparamètres optimisés : C (0,001 à 100, échelle log), solver (liblinear, lbfgs), class_weight (None, balanced) ; penalty = l2, max_iter = 1000
- Métrique optimisée : F1-score sur l'ensemble de validation