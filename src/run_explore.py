"""Exploração inicial do dataset (parte comum, item 1).

Execução (na raiz do projeto): python -m src.run_explore
"""
import matplotlib.pyplot as plt
import pandas as pd

from src.config import ALVO, PASTA_FIGURAS, PASTA_TABELAS
from src.data import carregar_dados, mascara_grupo

PASTA_FIGURAS.mkdir(parents=True, exist_ok=True)
PASTA_TABELAS.mkdir(parents=True, exist_ok=True)

df = carregar_dados()

# 1) Dimensões e tipos
print(f"Dimensões: {df.shape[0]} linhas x {df.shape[1]} colunas\n")
print(df.dtypes.to_string(), "\n")

# 2) Qualidade: ausentes e duplicados
print(f"Valores ausentes (total): {int(df.isna().sum().sum())}")
n_duplicadas = int(df.duplicated().sum())
print(f"Linhas duplicadas: {n_duplicadas} ({n_duplicadas / len(df):.2%})\n")

# 3) Distribuição das classes
classes = df[ALVO].value_counts().sort_index()
print("Classes (0 = sem doença, 1 = com doença):")
print(pd.DataFrame({"n": classes, "%": (classes / len(df) * 100).round(2)}), "\n")

# 4) Resumo estatístico (para ver escalas e valores extremos)
resumo = df.describe().T.round(2)
resumo.to_csv(PASTA_TABELAS / "resumo_estatistico.csv")
print(resumo[["min", "mean", "max"]].to_string(), "\n")

# 5) Valores possíveis das colunas discretas (confere com o dicionário)
for coluna in df.columns:
    if df[coluna].nunique() <= 13:
        print(f"{coluna}: {sorted(df[coluna].unique().tolist())}")

# 6) BMI: valores improváveis (peso e altura são autodeclarados)
print(f"\nBMI < 15: {(df['BMI'] < 15).sum()} | BMI > 50: {(df['BMI'] > 50).sum()} "
      f"| BMI máx: {df['BMI'].max()}")

# 7) Grupo do Cenário B (mulheres 50+)
no_grupo = mascara_grupo(df)
print(f"\nMulheres 50+: {no_grupo.sum()} ({no_grupo.mean():.1%} do total) | "
      f"% doentes no grupo: {df.loc[no_grupo, ALVO].mean():.1%} | "
      f"% doentes no resto: {df.loc[~no_grupo, ALVO].mean():.1%}")

# Figuras
fig, eixos = plt.subplots(1, 3, figsize=(15, 4))
classes.plot.bar(ax=eixos[0], color=["#4C72B0", "#C44E52"])
eixos[0].set_title("Distribuição das classes")
df["BMI"].plot.hist(bins=40, ax=eixos[1])
eixos[1].set_title("Distribuição do BMI")
df.groupby("Age")[ALVO].mean().plot.bar(ax=eixos[2])
eixos[2].set_title("% com doença por faixa etária (Age)")
plt.tight_layout()
plt.savefig(PASTA_FIGURAS / "exploracao.png", dpi=150)
plt.close()
