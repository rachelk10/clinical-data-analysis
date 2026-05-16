"""
Classification models for hospital readmission prediction.

Models:
- Logistic Regression  (interpretable baseline)
- Random Forest        (non-linear, feature-importance aware)

Evaluation:
- Stratified 5-fold cross-validation (ROC-AUC)
- Hold-out test set: accuracy, ROC-AUC, classification report
"""

from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score


def train_logistic(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
) -> LogisticRegression:
    """Train a Logistic Regression classifier.

    Args:
        X_train: Training feature matrix.
        y_train: Training labels.
        seed: Random seed.

    Returns:
        Fitted LogisticRegression model.
    """
    model = LogisticRegression(max_iter=1000, random_state=seed, solver="lbfgs")
    model.fit(X_train, y_train)
    return model


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
) -> RandomForestClassifier:
    """Train a Random Forest classifier.

    Args:
        X_train: Training feature matrix.
        y_train: Training labels.
        seed: Random seed.

    Returns:
        Fitted RandomForestClassifier model.
    """
    model = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    model.fit(X_train, y_train)
    return model


def cross_validate_model(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, float]:
    """Run stratified k-fold cross-validation and return mean/std ROC-AUC.

    Args:
        model: Unfitted sklearn-compatible estimator.
        X: Full feature matrix.
        y: Labels.
        n_splits: Number of CV folds.
        seed: Random seed for StratifiedKFold.

    Returns:
        Dictionary with cv_roc_auc_mean and cv_roc_auc_std.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    return {
        "cv_roc_auc_mean": round(float(scores.mean()), 4),
        "cv_roc_auc_std": round(float(scores.std()), 4),
    }


def evaluate(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate a fitted model on a held-out test set.

    Args:
        model: Fitted sklearn-compatible model.
        X_test: Test feature matrix.
        y_test: True labels.

    Returns:
        Dictionary with accuracy, roc_auc, and classification_report (string).
    """
    y_pred = model.predict(X_test)
    y_prob = (
        model.predict_proba(X_test)[:, 1]
        if hasattr(model, "predict_proba")
        else None
    )
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4) if y_prob is not None else None,
        "report": classification_report(y_test, y_pred, target_names=["Not Readmitted", "Readmitted"]),
    }


def compare_models(results: Dict[str, Dict[str, Any]]) -> None:
    """Print a comparison table of model evaluation results.

    Args:
        results: Mapping of model_name -> evaluate() output dict.
    """
    print("=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    rows = []
    for name, metrics in results.items():
        rows.append(
            {
                "Model": name,
                "Accuracy": metrics["accuracy"],
                "ROC-AUC": metrics["roc_auc"],
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    for name, metrics in results.items():
        print(f"\n--- {name} Classification Report ---")
        print(metrics["report"])
