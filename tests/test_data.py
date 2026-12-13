from bc.config import TARGET
from bc.data import get_data, split


def test_dataset_public_shape_and_target():
    df = get_data()
    assert df.shape == (569, 31)
    assert df[TARGET].sum() == 212  # 212 tumeurs malignes (classe positive)
    assert " " not in "".join(df.columns)  # noms de colonnes utilisables en JSON


def test_split_is_stratified_and_deterministic():
    df = get_data()
    tr1, te1 = split(df, 0.2, 42)
    tr2, te2 = split(df, 0.2, 42)
    assert len(te1) == 114 and len(tr1) == 455
    assert te1.index.equals(te2.index)
    assert abs(te1[TARGET].mean() - df[TARGET].mean()) < 0.01
