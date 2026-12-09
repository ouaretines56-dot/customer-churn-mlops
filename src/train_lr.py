import os
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from preprocess import load_and_preprocess_data

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = "Telco_Customer_Churn_Optuna"
N_TRIALS = 30

# Même prétraitement et même découpage (60/20/20, random_state=42) que le Random Forest
X_train, X_val, _, y_train, y_val, _ = load_and_preprocess_data()


def log_evaluation_artifacts(model, X_data, y_data, trial_number):
    """Sauvegarde la matrice de confusion et la courbe ROC comme artefacts MLflow."""
    os.makedirs("plots", exist_ok=True)

    fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_estimator(model, X_data, y_data, ax=ax_cm)
    ax_cm.set_title(f"Confusion Matrix - LR Trial {trial_number}")
    cm_path = f"plots/cm_lr_trial_{trial_number}.png"
    fig_cm.tight_layout()
    fig_cm.savefig(cm_path)
    plt.close(fig_cm)
    mlflow.log_artifact(cm_path, artifact_path="plots")

    fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_estimator(model, X_data, y_data, ax=ax_roc)
    ax_roc.set_title(f"ROC Curve - LR Trial {trial_number}")
    roc_path = f"plots/roc_lr_trial_{trial_number}.png"
    fig_roc.tight_layout()
    fig_roc.savefig(roc_path)
    plt.close(fig_roc)
    mlflow.log_artifact(roc_path, artifact_path="plots")


def objective(trial):
    # a. Hyperparamètres proposés par Optuna (intervalles imposés par le sujet)
    params = {
        "C": trial.suggest_float("C", 1e-3, 100, log=True),
        "solver": trial.suggest_categorical("solver", ["liblinear", "lbfgs"]),
        "penalty": "l2",
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "max_iter": 1000,
        "random_state": 42,
    }

    # Child run : un run MLflow par trial
    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
        # b. et c. Construction et entraînement sur l'ensemble Train
        model = LogisticRegression(**params)
        model.fit(X_train, y_train)

        # d. Prédictions sur l'ensemble de validation
        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]

        # e. Métriques d'évaluation
        metrics = {
            "accuracy": accuracy_score(y_val, y_pred),
            "precision": precision_score(y_val, y_pred, zero_division=0),
            "recall": recall_score(y_val, y_pred, zero_division=0),
            "f1_score": f1_score(y_val, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_val, y_proba),
        }

        # Log MLflow : paramètres, métriques, modèle, artefacts
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, name="model")
        log_evaluation_artifacts(model, X_val, y_val, trial.number)

        return metrics["f1_score"]


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Parent run : une exécution par étude Optuna
    with mlflow.start_run(run_name="study_LogisticRegression"):
        study = optuna.create_study(
            direction="maximize",
            study_name="study_LogisticRegression",
        )
        study.optimize(objective, n_trials=N_TRIALS)

        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_f1_score", study.best_value)
        mlflow.set_tag("best_trial", study.best_trial.number)

        print(f"Meilleur trial : {study.best_trial.number}")
        print(f"Meilleur F1-score (Validation) : {study.best_value:.4f}")
        print("Meilleurs hyperparamètres :", study.best_params)


if __name__ == "__main__":
    main()
