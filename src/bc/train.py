"""Entraînement, évaluation et log MLflow : fonctions partagées par la CLI, le pipeline ZenML et Optuna.

CLI (un run MLflow complet) :
    python -m bc.train --family logreg --C 1.0 --run-name baseline_logreg
    python -m bc.train --family rf --n-estimators 200 --threshold-mode precision --run-name rf_tuned
    python -m bc.train --smoke   # CT : sous-échantillon, pas de serveur requis (MLFLOW_TRACKING_URI=file:...)
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay  # noqa: E402

from bc.config import ROOT, TRAIN_CSV, params, tracking_uri  # noqa: E402
from bc.data import file_md5, load_split  # noqa: E402
from bc.model import (  # noqa: E402
    build_estimator,
    compute_metrics,
    oof_proba,
    passes_guardrail,
    threshold_for_precision,
)
from bc.serving_model import BreastCancerModel  # noqa: E402


def git_commit() -> str:
    """Commit court du code, suffixé "-dirty" si des fichiers suivis ont été modifiés sans être commités."""
    try:
        cmd = ["git", "describe", "--always", "--dirty", "--abbrev=7", "--exclude=*"]  # sans nom de tag
        return subprocess.check_output(cmd, cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def fit_with_cv(family: str, hp: dict, X, y, threshold_mode: str = "fixed", threshold: float = 0.5) -> dict:
    """Validation croisée (OOF) -> seuil -> métriques CV, puis ré-entraînement sur tout le train."""
    p = params()
    est = build_estimator(family, hp, seed=p["cv"]["seed"])
    proba = oof_proba(est, X, y, p["cv"]["folds"], p["cv"]["seed"])
    if threshold_mode == "precision":
        threshold = threshold_for_precision(y, proba, p["guardrail"]["min_precision"])
    cv_metrics = compute_metrics(y, proba, threshold)
    est.fit(X, y)
    return {"estimator": est, "threshold": float(threshold), "cv_metrics": cv_metrics}


def evaluation_figures(est, threshold: float, X_test, y_test, title: str) -> plt.Figure:
    proba = est.predict_proba(X_test)[:, 1]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_test, (proba >= threshold).astype(int), ax=axes[0],
                                            display_labels=["bénin", "malin"], colorbar=False)
    axes[0].set_title(f"Matrice de confusion (seuil {threshold:.3f})")
    RocCurveDisplay.from_predictions(y_test, proba, ax=axes[1], name=title)
    axes[1].set_title("Courbe ROC (test)")
    PrecisionRecallDisplay.from_predictions(y_test, proba, ax=axes[2], name=title)
    axes[2].axhline(params()["guardrail"]["min_precision"], ls="--", c="grey", label="garde-fou précision")
    axes[2].legend(loc="lower left")
    axes[2].set_title("Précision / rappel (test)")
    fig.tight_layout()
    return fig


def log_training(family: str, hp: dict, fitted: dict, example) -> str:
    """Dans le run MLflow actif : params, métriques CV, tags de traçabilité et modèle pyfunc."""
    p = params()
    est, thr = fitted["estimator"], fitted["threshold"]
    run = mlflow.active_run()
    mlflow.log_params({"family": family, **{f"hp_{k}": v for k, v in hp.items()}, "threshold": round(thr, 4)})
    mlflow.log_metrics({f"cv_{k}": v for k, v in fitted["cv_metrics"].items()})
    guard = passes_guardrail(fitted["cv_metrics"], p["guardrail"]["min_precision"])
    mlflow.set_tags({"family": family, "git_commit": git_commit(), "data_train_md5": file_md5(TRAIN_CSV),
                     "guardrail_cv_ok": str(guard)})
    meta = {"family": family, "run_id": run.info.run_id, "git_commit": git_commit()}
    model = BreastCancerModel(est, thr, list(example.columns), meta)
    example = example.head(3)
    mlflow.pyfunc.log_model(
        artifact_path="model",
        python_model=model,
        code_paths=[str(ROOT / "src" / "bc")],  # le backend de serving importe bc.serving_model
        signature=infer_signature(example, model.predict(None, example)),
        input_example=example,
        pip_requirements=[f"scikit-learn=={__import__('sklearn').__version__}", "pandas", "numpy"],
    )
    return run.info.run_id


def log_evaluation(est, threshold: float, X_test, y_test, title: str) -> dict:
    """Dans le run MLflow actif : métriques sur le test (tenu à l'écart) et figures d'évaluation."""
    test_metrics = compute_metrics(y_test, est.predict_proba(X_test)[:, 1], threshold)
    mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
    ok = passes_guardrail(test_metrics, params()["guardrail"]["min_precision"])
    mlflow.set_tag("guardrail_test_ok", str(ok))
    fig = evaluation_figures(est, threshold, X_test, y_test, title)
    mlflow.log_figure(fig, "figures/evaluation.png")
    plt.close(fig)
    return test_metrics


def train_and_log(family: str, hp: dict, run_name: str, threshold_mode: str = "fixed",
                  threshold: float = 0.5, experiment: str | None = None, source: str = "cli",
                  smoke: bool = False) -> dict:
    X_train, y_train, X_test, y_test = load_split()
    if smoke:  # run "smoke" de CT : sous-échantillon stratifié, juste pour valider la chaîne
        idx = X_train.groupby(y_train).sample(frac=0.3, random_state=0).index
        X_train, y_train = X_train.loc[idx], y_train.loc[idx]
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(experiment or params()["mlflow"]["experiment"])
    with mlflow.start_run(run_name=run_name, tags={"source": source, "smoke": str(smoke)}):
        fitted = fit_with_cv(family, hp, X_train, y_train, threshold_mode, threshold)
        run_id = log_training(family, hp, fitted, X_test)
        test_metrics = log_evaluation(fitted["estimator"], fitted["threshold"], X_test, y_test, run_name)
        guard = passes_guardrail(fitted["cv_metrics"], params()["guardrail"]["min_precision"])
        return {"run_id": run_id, "threshold": fitted["threshold"], "cv_metrics": fitted["cv_metrics"],
                "test_metrics": test_metrics, "guardrail_ok": guard}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default=params()["baseline"]["family"])
    ap.add_argument("--C", type=float)
    ap.add_argument("--class-weight", choices=["balanced"])
    ap.add_argument("--n-estimators", type=int)
    ap.add_argument("--max-depth", type=int)
    ap.add_argument("--min-samples-leaf", type=int)
    ap.add_argument("--threshold-mode", choices=["fixed", "precision"], default="fixed")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--run-name", default="cli_run")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", help="écrit le résumé JSON ici (utilisé par la CI)")
    a = ap.parse_args()
    hp = {k: v for k, v in {"C": a.C, "class_weight": a.class_weight, "n_estimators": a.n_estimators,
                            "max_depth": a.max_depth, "min_samples_leaf": a.min_samples_leaf}.items()
          if v is not None}
    res = train_and_log(a.family, hp, a.run_name, a.threshold_mode, a.threshold,
                        source="ct-smoke" if a.smoke else "cli", smoke=a.smoke)
    summary = {k: res[k] for k in ("run_id", "threshold", "cv_metrics", "test_metrics", "guardrail_ok")}
    print(json.dumps(summary, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

