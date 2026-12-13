"""Modèle MLflow "pyfunc" servi par le backend : estimateur + seuil + métadonnées.

La sortie est la même quelle que soit la famille (logreg, rf...) : c'est ce contrat que le
backend `mlflow models serve` expose, et que la gateway traduit pour les clients.
"""
from __future__ import annotations

import mlflow.pyfunc
import pandas as pd


class BreastCancerModel(mlflow.pyfunc.PythonModel):
    def __init__(self, estimator, threshold: float, features: list[str], meta: dict):
        self.estimator = estimator
        self.threshold = float(threshold)
        self.features = list(features)
        self.meta = dict(meta)  # family, run_id, data_md5, git_commit...

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        X = model_input[self.features]  # ordre des colonnes imposé, colonnes manquantes -> KeyError
        proba = self.estimator.predict_proba(X)[:, 1]
        pred = (proba >= self.threshold).astype(int)
        return pd.DataFrame({
            "probability_malignant": proba.round(4),
            "prediction": pred,
            "label": ["malignant" if p else "benign" for p in pred],
            "threshold": self.threshold,
            "model_family": self.meta.get("family"),
            "model_run_id": self.meta.get("run_id"),
        })
