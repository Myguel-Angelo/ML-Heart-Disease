"""Estudo de caso dos falsos negativos (parte comum), usando predições
fora do fold da CV de 5 folds (mesmas partições para os dois modelos).
Execução: python -m src.run_false_negatives
"""
import pandas as pd

from src.config import TABLES_DIR
from src.data import load_data, split_xy
from src.evaluate import oof_predict
from src.models import build_knn, build_xgboost

df = load_data()
X, y = split_xy(df)

modelos = {"KNN": build_knn(), "XGBoost": build_xgboost()}
fn, vp = {}, {}
for nome, m in modelos.items():
    _, pred = oof_predict(m, X, y)
    pred = pd.Series(pred, index=X.index)
    fn[nome] = (y == 1) & (pred == 0)   # doentes classificados como saudáveis
    vp[nome] = (y == 1) & (pred == 1)   # doentes detectados
    print(f"{nome}: {fn[nome].sum()} falsos negativos "
          f"({fn[nome].sum() / (y == 1).sum():.1%} dos doentes)")

# Os dois erram nas mesmas pessoas?
ambos = fn["KNN"] & fn["XGBoost"]
so_knn = fn["KNN"] & ~fn["XGBoost"]
so_xgb = fn["XGBoost"] & ~fn["KNN"]
uniao = fn["KNN"] | fn["XGBoost"]
print(f"\nErram nos dois: {ambos.sum()} | só KNN: {so_knn.sum()} | "
      f"só XGBoost: {so_xgb.sum()} | Jaccard: {ambos.sum() / uniao.sum():.1%}")

# Perfil: média das features nos FN vs. nos doentes detectados vs. saudáveis
TABLES_DIR.mkdir(parents=True, exist_ok=True)
for nome in modelos:
    perfil = pd.DataFrame({
        "FN (nao detectados)": X[fn[nome]].mean(),
        "VP (detectados)": X[vp[nome]].mean(),
        "Saudaveis (classe 0)": X[y == 0].mean(),
    }).round(3)
    perfil.to_csv(TABLES_DIR / f"fn_profile_{nome.lower()}.csv")
    print(f"\nPerfil médio - {nome}:\n{perfil}")

pd.DataFrame({
    "so_KNN": [so_knn.sum()], "so_XGBoost": [so_xgb.sum()],
    "ambos": [ambos.sum()], "jaccard": [ambos.sum() / uniao.sum()],
}).to_csv(TABLES_DIR / "fn_overlap.csv", index=False)
