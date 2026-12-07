import os
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import optuna
from sklearn.ensemble import RandomForestClassifier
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

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "Telco_Customer_Churn_Optuna"

X_train, X_val, _, y_train, y_val, _ = load_and_preprocess_data()


def log_evaluation_artifacts(model, X_data, y_data, trial_number):
    os.makedirs("plots", exist_ok=True)

    fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_estimator(model, X_data, y_data, ax=ax_cm)
    ax_cm.set_title(f"Confusion Matrix - RF Trial {trial_number}")
    cm_path = f"plots/cm_rf_trial_{trial_number}.png"
    fig_cm.tight_layout()
    fig_cm.savefig(cm_path)
    plt.close(fig_cm)
    mlflow.log_artifact(cm_path, artifact_path="plots")

    fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_estimator(model, X_data, y_data, ax=ax_roc)
    ax_roc.set_title(f"ROC Curve - RF Trial {trial_number}")
    roc_path = f"plots/roc_rf_trial_{trial_number}.png"
    fig_roc.tight_layout()
    fig_roc.savefig(roc_path)
    plt.close(fig_roc)
    mlflow.log_artifact(roc_path, artifact_path="plots")


def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "random_state": 42,
        "n_jobs": -1,
    }

    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_val, y_pred),
            "precision": precision_score(y_val, y_pred, zero_division=0),
            "recall": recall_score(y_val, y_pred, zero_division=0),
            "f1_score": f1_score(y_val, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_val, y_proba),
        }

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        log_evaluation_artifacts(model, X_val, y_val, trial.number)

        return metrics["f1_score"]


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="study_RandomForest"):
        study = optuna.create_study(
            direction="maximize",
            study_name="study_RandomForest",
        )
        study.optimize(objective, n_trials=30)

        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_f1_score", study.best_value)

        print(f"Meilleur F1-score (Validation) : {study.best_value:.4f}")
        print("Meilleurs hyperparamètres :", study.best_params)


if __name__ == "__main__":
    main()
