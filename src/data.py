import pandas as pd
from src.config import (
    DATA_PATH, TARGET, SEX_FEMALE, AGE_MIN_CODE,
)

def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)

def split_xy(df: pd.DataFrame, drop_cols: list[str] | None = None):
    X = df.drop(columns=[TARGET] + (drop_cols or []))
    y = df[TARGET]
    return X, y

def group_mask(df: pd.DataFrame) -> pd.Series:
    """Mulheres com 50+ (usado só no cenário B)."""
    return (df["Sex"] == SEX_FEMALE) & (df["Age"] >= AGE_MIN_CODE)
