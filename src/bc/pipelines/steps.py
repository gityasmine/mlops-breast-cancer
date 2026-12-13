"""Steps ZenML : data -> train -> eval -> export.

- data   : `dvc pull` (données versionnées), contrôle des empreintes, DataFrames train/test
- train  : validation croisée + seuil + modèle pyfunc, loggués dans un run MLflow (experiment tracker)
- eval   : métriques sur le test tenu à l'écart, ajoutées au même run MLflow, verdict du garde-fou
- export : enregistrement dans le Model Registry MLflow (si garde-fou OK) + fiche modèle locale
"""
from __future__ import annotations

import json
import subprocess
from typing import Annotated

import mlflow
import pandas as pd
import yaml
from mlflow import MlflowClient
from sklearn.base import BaseEstimator
from zenml import get_step_context, log_metadata, step
from zenml.client import Client
from zenml.integrations.mlflow.flavors.mlflow_experiment_tracker_flavor import MLFlowExperimentTrackerSettings

from bc.config import ROOT, TARGET, TEST_CSV, TRAIN_CSV, params, tracking_uri
from bc.data import file_md5
from bc.model import passes_guardrail
from bc.train import fit_with_cv, git_commit, log_evaluation, log_training

_tracker = Client().active_stack.experiment_tracker
# URI du serveur MLflow de la stack. Pas os.environ : après un step "tracker", ZenML y laisse
# MLFLOW_TRACKING_URI pointant vers un magasin local, et le run d'entraînement y est introuvable.
_MLFLOW_URI = _tracker.config.tracking_uri if _tracker else tracking_uri()
_TRACKER = {
    "experiment_tracker": _tracker.name if _tracker else None,
    "settings": {"experiment_tracker": MLFlowExperimentTrackerSettings(
        experiment_name=params()["mlflow"]["experiment"], tags={"source": "zenml"})},
}


@step(enable_cache=False)  # toujours re-synchroniser les données avec DVC
def load_data() -> tuple[Annotated[pd.DataFrame, "train_df"], Annotated[pd.DataFrame, "test_df"],
                         Annotated[dict, "data_version"]]:
    subprocess.run(["dvc", "pull", "-q"], cwd=ROOT, check=True)
    lock = yaml.safe_load((ROOT / "dvc.lock").read_text())
    outs = {o["path"]: o["md5"] for st in lock["stages"].values() for o in st.get("outs", [])}
    version = {"train_md5": file_md5(TRAIN_CSV), "test_md5": file_md5(TEST_CSV),
               "dvc_lock_train_md5": outs["data/processed/train.csv"], "git_commit": git_commit()}
    if version["train_md5"] != version["dvc_lock_train_md5"]:
        raise RuntimeError("data/processed/train.csv ne correspond pas à dvc.lock : lancer `dvc repro`")
    train, test = pd.read_csv(TRAIN_CSV), pd.read_csv(TEST_CSV)
    version.update(n_train=len(train), n_test=len(test), malignant_rate=round(train[TARGET].mean(), 4))
    log_metadata(metadata={"data_version": version})
    return train, test, version


@step(**_TRACKER)
def train_model(
    train_df: pd.DataFrame, data_version: dict, family: str, hp: dict, threshold_mode: str, threshold: float,
) -> tuple[Annotated[BaseEstimator, "estimator"], Annotated[float, "threshold"],
           Annotated[dict, "cv_metrics"], Annotated[str, "mlflow_run_id"]]:
    X, y = train_df.drop(columns=TARGET), train_df[TARGET]
    fitted = fit_with_cv(family, hp, X, y, threshold_mode, threshold)
    mlflow.set_tags({"zenml_run": get_step_context().pipeline_run.name,
                     "dvc_lock_train_md5": data_version["dvc_lock_train_md5"]})
    run_id = log_training(family, hp, fitted, X)
    log_metadata(metadata={"cv_metrics": fitted["cv_metrics"], "threshold": fitted["threshold"],
                           "mlflow_run_id": run_id})
    return fitted["estimator"], fitted["threshold"], fitted["cv_metrics"], run_id


@step
def evaluate_model(estimator: BaseEstimator, threshold: float, cv_metrics: dict, test_df: pd.DataFrame,
                   mlflow_run_id: str) -> Annotated[dict, "evaluation_report"]:
    min_p = params()["guardrail"]["min_precision"]
    X, y = test_df.drop(columns=TARGET), test_df[TARGET]
    mlflow.set_tracking_uri(_MLFLOW_URI)  # step sans experiment tracker : serveur MLflow explicite
    with mlflow.start_run(run_id=mlflow_run_id):  # complète le run de l'entraînement
        test_metrics = log_evaluation(estimator, threshold, X, y, get_step_context().pipeline_run.name)
    report = {"cv": cv_metrics, "test": test_metrics, "threshold": threshold, "min_precision": min_p,
              "guardrail_ok": passes_guardrail(cv_metrics, min_p) and passes_guardrail(test_metrics, min_p)}
    log_metadata(metadata={"evaluation_report": report})
    return report


@step
def export_model(evaluation_report: dict, mlflow_run_id: str, data_version: dict,
                 register: bool) -> Annotated[dict, "model_card"]:
    """Enregistre le modèle dans le Model Registry MLflow (le déploiement = déplacer l'alias @production)."""
    name = params()["mlflow"]["registered_model"]
    mlflow.set_tracking_uri(_MLFLOW_URI)
    card = {"mlflow_run_id": mlflow_run_id, "registered_model": None, "version": None,
            "zenml_run": get_step_context().pipeline_run.name, "data": data_version, **evaluation_report}
    if register and evaluation_report["guardrail_ok"]:
        mv = mlflow.register_model(f"runs:/{mlflow_run_id}/model", name)
        client = MlflowClient()
        for k, v in {"zenml_run": card["zenml_run"], "git_commit": data_version["git_commit"],
                     "dvc_lock_train_md5": data_version["dvc_lock_train_md5"],
                     "test_recall": f"{evaluation_report['test']['recall']:.4f}",
                     "test_precision": f"{evaluation_report['test']['precision']:.4f}",
                     "threshold": f"{evaluation_report['threshold']:.4f}"}.items():
            client.set_model_version_tag(name, mv.version, k, v)
        card.update(registered_model=name, version=int(mv.version))
    elif register:
        print("Garde-fou non respecté : modèle NON enregistré")
    out = ROOT / "models" / "exports" / f"{card['zenml_run']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(card, indent=2))
    log_metadata(metadata={"model_card": card})
    return card
