import numpy as np
import pytest

from bc.config import TARGET
from bc.data import get_data, split
from bc.model import build_estimator, compute_metrics, oof_proba, threshold_for_precision
from bc.serving_model import BreastCancerModel


@pytest.fixture(scope="module")
def data():
    tr, te = split(get_data(), 0.2, 42)
    return tr.drop(columns=TARGET), tr[TARGET], te.drop(columns=TARGET), te[TARGET]


def test_compute_metrics_counts():
    y = np.array([1, 1, 0, 0])
    m = compute_metrics(y, np.array([0.9, 0.4, 0.6, 0.1]), 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 1)
    assert m["recall"] == 0.5


def test_threshold_respects_precision_guardrail():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    proba = np.clip(y * 0.4 + rng.random(500) * 0.6, 0, 1)
    thr = threshold_for_precision(y, proba, 0.95)
    assert compute_metrics(y, proba, thr)["precision"] >= 0.95


@pytest.mark.parametrize("family,hp", [("logreg", {"C": 1.0}), ("rf", {"n_estimators": 50, "max_depth": 4})])
def test_families_learn(data, family, hp):
    X, y, X_test, y_test = data
    est = build_estimator(family, hp).fit(X, y)
    assert compute_metrics(y_test, est.predict_proba(X_test)[:, 1], 0.5)["roc_auc"] > 0.95


def test_oof_proba_shape(data):
    X, y, _, _ = data
    p = oof_proba(build_estimator("logreg", {}), X, y, 3, 0)
    assert p.shape == (len(X),) and ((p >= 0) & (p <= 1)).all()


def test_pyfunc_output_contract(data):
    X, y, X_test, _ = data
    model = BreastCancerModel(build_estimator("logreg", {}).fit(X, y), 0.4, list(X.columns),
                              {"family": "logreg", "run_id": "abc"})
    out = model.predict(None, X_test.head(5)[list(reversed(X.columns))])  # ordre des colonnes libre
    assert list(out.columns) == ["probability_malignant", "prediction", "label", "threshold",
                                 "model_family", "model_run_id"]
    assert ((out["probability_malignant"] >= 0.4) == (out["prediction"] == 1)).all()
