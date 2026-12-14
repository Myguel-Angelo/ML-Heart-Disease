"""Exploração inicial do dataset (parte comum, item 1).
Execução (na raiz do projeto): python -m src.run_explore
"""
import matplotlib.pyplot as plt
import pandas as pd

from src.config import FIGURES_DIR, TABLES_DIR, TARGET
from src.data import group_mask, load_data

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

df = load_data()

# 1) Dimensões e tipos
print(f"Dimensões: {df.shape[0]} linhas x {df.shape[1]} colunas\n")
print(df.dtypes.to_string(), "\n")

# 2) Qualidade: ausentes e duplicados
print(f"Valores ausentes (total): {int(df.isna().sum().sum())}")
n_dup = int(df.duplicated().sum())
print(f"Linhas duplicadas: {n_dup} ({n_dup / len(df):.2%})\n")

# 3) Distribuição das classes
dist = df[TARGET].value_counts().sort_index()
print("Classes (0 = sem doença, 1 = com doença):")
print(pd.DataFrame({"n": dist, "%": (dist / len(df) * 100).round(2)}), "\n")

# 4) Resumo estatístico (para ver escalas e valores extremos)
resumo = df.describe().T.round(2)
resumo.to_csv(TABLES_DIR / "describe.csv")
print(resumo[["min", "mean", "max"]].to_string(), "\n")

# 5) Valores possíveis das colunas discretas (confere com o dicionário)
for col in df.columns:
    if df[col].nunique() <= 13:
        print(f"{col}: {sorted(df[col].unique().tolist())}")

# 6) BMI: valores improváveis (peso/altura são autodeclarados)
print(f"\nBMI < 15: {(df['BMI'] < 15).sum()} | BMI > 50: {(df['BMI'] > 50).sum()} "
      f"| BMI máx: {df['BMI'].max()}")

# 7) Grupo do Cenário B (mulheres 50+)
m = group_mask(df)
print(f"\nMulheres 50+: {m.sum()} ({m.mean():.1%} do total) | "
      f"% doentes no grupo: {df.loc[m, TARGET].mean():.1%} | "
      f"% doentes no resto: {df.loc[~m, TARGET].mean():.1%}")

# Figuras
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
dist.plot.bar(ax=ax[0], color=["#4C72B0", "#C44E52"]); ax[0].set_title("Distribuição das classes")
df["BMI"].plot.hist(bins=40, ax=ax[1]); ax[1].set_title("Distribuição do BMI")
df.groupby("Age")[TARGET].mean().plot.bar(ax=ax[2]); ax[2].set_title("% com doença por faixa etária (Age)")
plt.tight_layout(); plt.savefig(FIGURES_DIR / "exploracao.png", dpi=150); plt.close()
