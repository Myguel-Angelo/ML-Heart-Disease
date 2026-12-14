"""Cenário B: o modelo generaliza para quem não viu?

Teste: 30% das mulheres 50+ (o mesmo para todos os modelos).
Modelo A: treina com todos os outros + 70% restantes das mulheres 50+.
Modelo B: treina com todos os outros, SEM nenhuma mulher 50+.
Execução (na raiz do projeto): python -m src.run_scenario_b
"""
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

from src.config import SCENARIO_B_TEST_FRAC, SEED, TARGET
from src.data import group_mask, load_data, split_xy
from src.evaluate import plot_confusion, save_table
from src.models import build_knn, build_xgboost

df = load_data()
mask = group_mask(df)
grupo, resto = df[mask], df[~mask]

# Teste único e fixo, estratificado pela classe
grupo_treino, grupo_teste = train_test_split(
    grupo, test_size=SCENARIO_B_TEST_FRAC,
    stratify=grupo[TARGET], random_state=SEED,
)

treinos = {
    "A (com o grupo)": pd.concat([resto, grupo_treino]),
    "B (sem o grupo)": resto,
}
X_te, y_te = split_xy(grupo_teste)

print(f"Grupo (mulheres 50+): {len(grupo)} | teste: {len(grupo_teste)} "
      f"| treino do grupo: {len(grupo_treino)}")
for nome, tr in treinos.items():
    print(f"Treino {nome}: {len(tr)} linhas, {tr[TARGET].mean():.1%} positivos")
print(f"Teste: {y_te.mean():.1%} positivos\n")

construtores = {"KNN": build_knn, "XGBoost": build_xgboost}
rows = {}
for alg, build in construtores.items():
    for nome, tr in treinos.items():
        X_tr, y_tr = split_xy(tr)
        modelo = build()  # modelo novo a cada treino
        modelo.fit(X_tr, y_tr)
        proba = modelo.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        rows[f"{alg} | Modelo {nome}"] = {
            "accuracy": accuracy_score(y_te, pred),
            "precision": precision_score(y_te, pred),
            "recall": recall_score(y_te, pred),
            "f1": f1_score(y_te, pred),
            "roc_auc": roc_auc_score(y_te, proba),
            "falsos_negativos": int(((y_te == 1) & (pred == 0)).sum()),
        }
        plot_confusion(f"{alg}_modelo_{nome[0]}", y_te, pred)

tabela = save_table(rows, "scenario_b_metrics.csv").round(4)
print(tabela)

# Quanto se perde quando o grupo não está no treino (A -> B)
perdas = {}
for alg in construtores:
    a = tabela.loc[f"{alg} | Modelo A (com o grupo)"]
    b = tabela.loc[f"{alg} | Modelo B (sem o grupo)"]
    perdas[alg] = (b - a)[["accuracy", "precision", "recall", "f1", "roc_auc"]]
print("\nVariação B - A (negativo = perdeu desempenho sem o grupo):")
print(save_table(perdas, "scenario_b_delta.csv").round(4))
