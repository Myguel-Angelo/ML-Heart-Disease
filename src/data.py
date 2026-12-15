"""Leitura do dataset e separação entre features (X) e classe (y)."""
import pandas as pd

from src.config import ALVO, CAMINHO_DADOS, IDADE_MIN, SEXO_FEMININO


def carregar_dados() -> pd.DataFrame:
    return pd.read_csv(CAMINHO_DADOS)


def separar_x_y(df: pd.DataFrame):
    """X = as 21 features; y = a classe (1 = doente)."""
    return df.drop(columns=[ALVO]), df[ALVO]


def mascara_grupo(df: pd.DataFrame) -> pd.Series:
    """True para mulheres com 50 anos ou mais (grupo do Cenário B)."""
    return (df["Sex"] == SEXO_FEMININO) & (df["Age"] >= IDADE_MIN)
