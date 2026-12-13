import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "breast_cancer.csv"
TRAIN_CSV = ROOT / "data" / "processed" / "train.csv"
TEST_CSV = ROOT / "data" / "processed" / "test.csv"
TARGET = "malignant"  # 1 = tumeur maligne (classe positive), 0 = bénigne


@lru_cache
def params() -> dict:
    return yaml.safe_load((ROOT / "params.yaml").read_text())


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001")
