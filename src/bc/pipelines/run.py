"""Lance le pipeline ZenML.

    python -m bc.pipelines.run baseline           # v1 : logreg C=1, seuil 0.5 -> enregistrée
    python -m bc.pipelines.run grid               # variations (non enregistrées)
    python -m bc.pipelines.run optuna_best        # v2 : meilleur trial Optuna -> enregistrée
"""
import argparse
import json
from datetime import datetime

from bc.config import ROOT, params
from bc.pipelines.training_pipeline import breast_cancer_training

GRID = {  # variations simples autour de la baseline (une seule chose change à chaque fois)
    "logreg_C0.1": ("logreg", {"C": 0.1}, "fixed"),
    "logreg_C10": ("logreg", {"C": 10.0}, "fixed"),
    "logreg_balanced": ("logreg", {"C": 1.0, "class_weight": "balanced"}, "fixed"),
    "logreg_seuil_precision": ("logreg", {"C": 1.0}, "precision"),
    "rf_default": ("rf", {"n_estimators": 200}, "fixed"),
}


def launch(name: str, family: str, hp: dict, mode: str, threshold: float = 0.5, register: bool = False):
    run_name = f"{name}_{datetime.now():%Y%m%d_%H%M%S}"
    breast_cancer_training.with_options(run_name=run_name)(
        family=family, hp=hp, threshold_mode=mode, threshold=threshold, register=register)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["baseline", "grid", "optuna_best"])
    what = ap.parse_args().what
    if what == "baseline":
        b = params()["baseline"]
        launch("baseline", b["family"], {"C": b["C"]}, "fixed", b["threshold"], register=True)
    elif what == "grid":
        for name, (family, hp, mode) in GRID.items():
            launch(name, family, hp, mode)
    else:
        best = json.loads((ROOT / "reports" / "optuna" / "best_params.json").read_text())
        # seuil recalculé par le pipeline (mode "precision") : même règle que pendant l'étude
        launch(f"optuna_best_trial{best['trial']}", best["family"], best["hp"], "precision", register=True)


if __name__ == "__main__":
    main()
