"""Étude Optuna (v2) : famille de modèle + hyperparamètres, seuil ajusté au garde-fou de précision.

    python -m bc.optimize --n-trials 20

Objectif (maximisé) = rappel "malin" en validation croisée (OOF, train uniquement), au seuil le plus
bas qui garde une précision >= garde-fou. Départage des égalités de rappel : + 0.001 x ROC AUC.
Le test n'est PAS utilisé pendant l'étude. Chaque trial = un run MLflow imbriqué dans le run de l'étude.
Sortie : reports/optuna/best_params.json (lu par le pipeline ZenML pour entraîner et enregistrer la v2).
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import mlflow  # noqa: E402
import optuna  # noqa: E402

from bc.config import ROOT, params, tracking_uri  # noqa: E402
from bc.data import load_split  # noqa: E402
from bc.model import build_estimator, compute_metrics, oof_proba, threshold_for_precision  # noqa: E402

OUT = ROOT / "reports" / "optuna"


def suggest(trial: optuna.Trial) -> tuple[str, dict]:
    family = trial.suggest_categorical("family", ["logreg", "rf"])
    cw = trial.suggest_categorical("class_weight", [None, "balanced"])
    if family == "logreg":
        return family, {"C": trial.suggest_float("C", 1e-3, 1e2, log=True), "class_weight": cw}
    return family, {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
        "max_depth": trial.suggest_categorical("max_depth", [0, 4, 6, 8, 12]),  # 0 = sans limite
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
        "class_weight": cw,
    }


def run_study(n_trials: int, study_name: str) -> dict:
    p = params()
    X, y, _, _ = load_split()
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(p["mlflow"]["optuna_experiment"])
    OUT.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{OUT / 'optuna_study.db'}"

    def objective(trial: optuna.Trial) -> float:
        family, hp = suggest(trial)
        est = build_estimator(family, hp, p["cv"]["seed"])
        proba = oof_proba(est, X, y, p["cv"]["folds"], p["cv"]["seed"])
        thr = threshold_for_precision(y, proba, p["guardrail"]["min_precision"])
        m = compute_metrics(y, proba, thr)
        with mlflow.start_run(run_name=f"trial{trial.number:02d}_{family}", nested=True):
            mlflow.log_params({"family": family, **{f"hp_{k}": v for k, v in hp.items()}, "threshold": thr})
            mlflow.log_metrics({f"cv_{k}": v for k, v in m.items()})
            mlflow.set_tag("optuna_trial", trial.number)
        trial.set_user_attr("threshold", thr)
        trial.set_user_attr("cv_metrics", m)
        return m["recall"] + 1e-3 * m["roc_auc"]

    with mlflow.start_run(run_name=study_name, tags={"source": "optuna"}):
        mlflow.log_params({"n_trials": n_trials, "sampler": "TPE", "seed": p["optuna"]["seed"],
                           "objective": f"cv_recall@precision>={p['guardrail']['min_precision']:.2f}"})
        study = optuna.create_study(study_name=study_name, direction="maximize", storage=storage,
                                    load_if_exists=True,
                                    sampler=optuna.samplers.TPESampler(seed=p["optuna"]["seed"]))
        study.optimize(objective, n_trials=n_trials)
        best = study.best_trial
        family = best.params["family"]
        hp = {k: v for k, v in best.params.items() if k != "family"}
        result = {"trial": best.number, "family": family, "hp": hp, "threshold": best.user_attrs["threshold"],
                  "cv_metrics": best.user_attrs["cv_metrics"], "objective": best.value}
        mlflow.log_metrics({f"best_cv_{k}": v for k, v in result["cv_metrics"].items()})
        mlflow.log_dict(result, "best_params.json")
        (OUT / "best_params.json").write_text(json.dumps(result, indent=2))
        df = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs", "state"))
        df.to_csv(OUT / "trials.csv", index=False)
        mlflow.log_artifact(str(OUT / "trials.csv"))
        from optuna.visualization import matplotlib as ov
        for name, fn in {"optimization_history": ov.plot_optimization_history,
                         "param_importances": ov.plot_param_importances}.items():
            try:
                ax = fn(study)
                fig = ax.figure if hasattr(ax, "figure") else ax[0].figure
                fig.set_size_inches(9, 5)
                fig.tight_layout()
                fig.savefig(OUT / f"{name}.png", dpi=110)
                mlflow.log_artifact(str(OUT / f"{name}.png"))
            except Exception as e:  # importances : impossible si un seul paramètre varie
                print(f"figure {name} ignorée : {e}")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-trials", type=int, default=params()["optuna"]["n_trials"])
    ap.add_argument("--study-name", default="study_bc_v2")
    a = ap.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    print(json.dumps(run_study(a.n_trials, a.study_name), indent=2))


if __name__ == "__main__":
    main()
