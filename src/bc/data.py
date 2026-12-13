"""Étapes de données (appelées par dvc.yaml) : récupération du dataset public puis split train/test."""
import argparse
import hashlib

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from bc.config import RAW_CSV, TARGET, TEST_CSV, TRAIN_CSV, params


def feature_name(name: str) -> str:
    return name.replace(" ", "_")  # "mean radius" -> "mean_radius" (noms utilisables dans une API JSON)


def get_data() -> pd.DataFrame:
    """UCI Breast Cancer Wisconsin (Diagnostic) : 569 patientes, 30 mesures de noyaux cellulaires.

    Copie embarquée dans scikit-learn (aucun accès réseau). Dans sklearn, target 0 = malin :
    on recode pour que la classe positive (1) soit la tumeur maligne.
    """
    ds = load_breast_cancer(as_frame=True)
    df = ds.data.rename(columns=feature_name)
    df[TARGET] = (ds.target == 0).astype(int)
    return df


def split(df: pd.DataFrame, test_size: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    return train_test_split(df, test_size=test_size, stratify=df[TARGET], random_state=seed)


def load_split() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    train, test = pd.read_csv(TRAIN_CSV), pd.read_csv(TEST_CSV)
    return train.drop(columns=TARGET), train[TARGET], test.drop(columns=TARGET), test[TARGET]


def file_md5(path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["get", "split"])
    stage = ap.parse_args().stage
    if stage == "get":
        RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
        get_data().to_csv(RAW_CSV, index=False)
        print(f"{RAW_CSV} écrit")
    else:
        p = params()["data"]
        train, test = split(pd.read_csv(RAW_CSV), p["test_size"], p["seed"])
        TRAIN_CSV.parent.mkdir(parents=True, exist_ok=True)
        train.to_csv(TRAIN_CSV, index=False)
        test.to_csv(TEST_CSV, index=False)
        print(f"train={len(train)} ({train[TARGET].sum()} malins), "
              f"test={len(test)} ({test[TARGET].sum()} malins)")


if __name__ == "__main__":
    main()
