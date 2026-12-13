"""Modèles, seuil de décision et métriques.

Un "modèle" = un estimateur scikit-learn + un seuil de décision sur P(malin).
- v1 (baseline) : régression logistique, seuil 0.5.
- v2 : famille + hyperparamètres + seuil choisis par Optuna (le seuil est le plus bas qui garde
  une précision >= garde-fou en validation croisée, ce qui maximise le rappel).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FAMILIES = ("logreg", "rf")


def build_estimator(family: str, hp: dict, seed: int = 42):
    if family == "logreg":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=float(hp.get("C", 1.0)), class_weight=hp.get("class_weight"),
                                       max_iter=5000)),
        ])
    if family == "rf":
        return RandomForestClassifier(
            n_estimators=int(hp.get("n_estimators", 100)),
            max_depth=None if hp.get("max_depth") in (None, 0) else int(hp["max_depth"]),
            min_samples_leaf=int(hp.get("min_samples_leaf", 1)),
            max_features=hp.get("max_features", "sqrt"),
            class_weight=hp.get("class_weight"),
            random_state=seed,
            n_jobs=-1,
        )
    raise ValueError(f"famille inconnue : {family} (attendu : {FAMILIES})")


def oof_proba(estimator, X: pd.DataFrame, y: pd.Series, folds: int, seed: int) -> np.ndarray:
    """Probabilités "out-of-fold" : chaque patiente du train est prédite par un modèle qui ne l'a pas vue."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return cross_val_predict(clone(estimator), X, y, cv=cv, method="predict_proba")[:, 1]


def threshold_for_precision(y, proba, min_precision: float) -> float:
    """Seuil maximisant le rappel sous la contrainte précision >= min_precision (repli : 0.5)."""
    precision, recall, thresholds = precision_recall_curve(y, proba)
    ok = precision[:-1] >= min_precision  # precision[i] correspond à thresholds[i]
    if not ok.any():
        return 0.5
    best = np.flatnonzero(ok)[np.argmax(recall[:-1][ok])]  # en cas d'égalité : le seuil le plus bas
    return float(thresholds[best])


def compute_metrics(y, proba, threshold: float) -> dict:
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "recall": recall_score(y, pred, zero_division=0),      # métrique principale
        "precision": precision_score(y, pred, zero_division=0),  # garde-fou
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, proba),
        "accuracy": accuracy_score(y, pred),
        "fn": int(fn), "fp": int(fp), "tp": int(tp), "tn": int(tn),
    }


def passes_guardrail(metrics: dict, min_precision: float) -> bool:
    return metrics["precision"] >= min_precision
