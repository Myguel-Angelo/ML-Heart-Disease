"""Estudo de caso dos falsos negativos (parte comum).

Falso negativo (FN) = pessoa doente que o modelo classificou como saudável.
Usa as previsões da validação cruzada de 5 folds (mesmas partições para os
dois modelos), então cada pessoa é avaliada por um modelo que não a viu.

Partes:
  1) Quantos FN cada modelo tem e se os dois erram nas mesmas pessoas.
  2) Perfil médio: FN x doentes detectados (VP) x saudáveis.
  3) Taxa de FN por subgrupo (idade, sexo, saúde autoavaliada, ...).
  4) Features que mais separam FN de VP.
  5) Casos difíceis: os FN que os dois modelos erram.
  6) Troca FN x FP ao baixar o limiar (por que o FN pesa mais em saúde).
Execução (na raiz do projeto): python -m src.run_false_negatives
"""
import matplotlib.pyplot as plt
import pandas as pd

from src.config import LIMIAR, PASTA_FIGURAS, PASTA_TABELAS
from src.data import carregar_dados, separar_x_y
from src.evaluate import classificar, validacao_cruzada
from src.models import criar_knn, criar_xgboost

pd.set_option("display.width", 200)
PASTA_TABELAS.mkdir(parents=True, exist_ok=True)
PASTA_FIGURAS.mkdir(parents=True, exist_ok=True)

df = carregar_dados()
X, y = separar_x_y(df)
doentes = y == 1

modelos = {"KNN": criar_knn(), "XGBoost": criar_xgboost()}
probas, falsos_neg, verdadeiros_pos = {}, {}, {}

# ---------------------------------------------------------------------------
# 1) Quantos FN e se os dois modelos erram nas mesmas pessoas
# ---------------------------------------------------------------------------
for nome, modelo in modelos.items():
    _, probas[nome] = validacao_cruzada(modelo, X, y)
    previsto = classificar(probas[nome])
    falsos_neg[nome] = doentes & (previsto == 0)       # doentes não detectados
    verdadeiros_pos[nome] = doentes & (previsto == 1)  # doentes detectados
    print(f"{nome}: {falsos_neg[nome].sum()} falsos negativos "
          f"({falsos_neg[nome].sum() / doentes.sum():.1%} dos doentes)")

ambos = falsos_neg["KNN"] & falsos_neg["XGBoost"]
so_knn = falsos_neg["KNN"] & ~falsos_neg["XGBoost"]
so_xgb = falsos_neg["XGBoost"] & ~falsos_neg["KNN"]
algum = falsos_neg["KNN"] | falsos_neg["XGBoost"]
jaccard = ambos.sum() / algum.sum()  # fração dos erros que são comuns aos dois
print(f"\nErram nos dois: {ambos.sum()} | só KNN: {so_knn.sum()} | "
      f"só XGBoost: {so_xgb.sum()} | Jaccard: {jaccard:.1%}")

pd.DataFrame({
    "so_KNN": [so_knn.sum()], "so_XGBoost": [so_xgb.sum()],
    "ambos": [ambos.sum()], "jaccard": [jaccard],
}).to_csv(PASTA_TABELAS / "fn_sobreposicao.csv", index=False)

# ---------------------------------------------------------------------------
# 2) Perfil médio: FN x doentes detectados x saudáveis
# ---------------------------------------------------------------------------
for nome in modelos:
    perfil = pd.DataFrame({
        "FN (nao detectados)": X[falsos_neg[nome]].mean(),
        "VP (detectados)": X[verdadeiros_pos[nome]].mean(),
        "Saudaveis (classe 0)": X[y == 0].mean(),
    }).round(3)
    perfil.to_csv(PASTA_TABELAS / f"fn_perfil_{nome.lower()}.csv")
    print(f"\nPerfil médio - {nome}:\n{perfil}")

# ---------------------------------------------------------------------------
# 3) Taxa de FN por subgrupo: entre os doentes de cada subgrupo, quantos % o
#    modelo deixou passar (FN% = 1 - recall do subgrupo)
# ---------------------------------------------------------------------------
# Diagnósticos prévios: o que um profissional de saúde já disse à pessoa
DIAGNOSTICOS = ["HighBP", "HighChol", "Stroke", "Diabetes"]
n_diagnosticos = (X[DIAGNOSTICOS] > 0).sum(axis=1)

faixa_etaria = pd.cut(X["Age"], bins=[0, 6, 8, 10, 13],
                      labels=["18-49", "50-59", "60-69", "70+"])
subgrupos = {
    "faixa_etaria": faixa_etaria,
    "sexo": X["Sex"].map({0: "feminino", 1: "masculino"}),
    "saude_autoavaliada": X["GenHlth"].map(
        {1: "1 excelente", 2: "2 muito boa", 3: "3 boa", 4: "4 regular", 5: "5 ruim"}),
    "n_diagnosticos": n_diagnosticos,
    "dificuldade_andar": X["DiffWalk"].map({0: "não", 1: "sim"}),
}

print("\nTaxa de FN por subgrupo (% dos doentes do subgrupo não detectados):")
for nome_sub, rotulo in subgrupos.items():
    taxa = pd.DataFrame({"n_doentes": rotulo[doentes].value_counts()})
    for nome in modelos:
        taxa[f"FN% {nome}"] = (falsos_neg[nome][doentes]
                               .groupby(rotulo[doentes], observed=True).mean() * 100).round(1)
    taxa = taxa.sort_index()
    taxa.to_csv(PASTA_TABELAS / f"fn_por_{nome_sub}.csv")
    print(f"\n-- {nome_sub}\n{taxa}")
    if nome_sub == "faixa_etaria":
        taxa_idade = taxa  # usada na figura

# ---------------------------------------------------------------------------
# 4) Features que mais separam FN de VP
#    diferença padronizada = (média nos FN - média nos VP) / desvio entre doentes
#    Negativo: os FN têm MENOS daquilo que os doentes detectados.
# ---------------------------------------------------------------------------
desvio = X[doentes].std()
diferenca = pd.DataFrame({
    nome: (X[falsos_neg[nome]].mean() - X[verdadeiros_pos[nome]].mean()) / desvio
    for nome in modelos
}).round(2)
diferenca = diferenca.reindex(diferenca["XGBoost"].abs().sort_values(ascending=False).index)
diferenca.to_csv(PASTA_TABELAS / "fn_vs_vp_diferenca.csv")
print(f"\nFeatures que mais separam FN de VP (negativo = FN têm menos):\n{diferenca.head(10)}")

# ---------------------------------------------------------------------------
# 5) Casos difíceis: comparar os FN dos dois modelos com os saudáveis
# ---------------------------------------------------------------------------
colunas = ["Age", "GenHlth", "HighBP", "HighChol", "Diabetes", "Stroke",
           "DiffWalk", "PhysHlth", "Sex"]
casos = pd.DataFrame({
    "FN nos dois": X[ambos][colunas].mean(),
    "FN so KNN": X[so_knn][colunas].mean(),
    "FN so XGBoost": X[so_xgb][colunas].mean(),
    "VP nos dois": X[verdadeiros_pos["KNN"] & verdadeiros_pos["XGBoost"]][colunas].mean(),
    "Saudaveis": X[y == 0][colunas].mean(),
}).round(2)
casos.to_csv(PASTA_TABELAS / "fn_casos_dificeis.csv")
print(f"\nCasos difíceis (médias):\n{casos}")

sem_diag = doentes & (n_diagnosticos == 0)
print(f"\nDoentes sem nenhum diagnóstico prévio: {sem_diag.sum()} "
      f"({sem_diag.sum() / doentes.sum():.1%} dos doentes)")
for nome in modelos:
    print(f"  {nome} deixa passar {falsos_neg[nome][sem_diag].mean():.1%} deles "
          f"(vs {falsos_neg[nome][doentes & ~sem_diag].mean():.1%} dos que têm diagnóstico)")

# ---------------------------------------------------------------------------
# 6) Troca FN x FP ao baixar o limiar
#    Baixar o limiar detecta mais doentes (menos FN) ao custo de mais alarmes
#    falsos (mais FP). Obs.: o KNN com k=5 só gera probabilidades 0, 0.2, ...,
#    1 (fração de vizinhos doentes), por isso 0.4 e 0.3 dão o mesmo resultado.
# ---------------------------------------------------------------------------
linhas = {}
for nome, proba in probas.items():
    for limiar in [0.5, 0.4, 0.3, 0.2]:
        previsto = (proba >= limiar).astype(int)
        linhas[f"{nome} | limiar {limiar}"] = {
            "recall": previsto[doentes].mean(),
            "precisao": y[previsto == 1].mean(),
            "FN": int((doentes & (previsto == 0)).sum()),
            "FP": int((~doentes & (previsto == 1)).sum()),
        }
troca = pd.DataFrame(linhas).T
troca.to_csv(PASTA_TABELAS / "fn_troca_limiar.csv")
print(f"\nTroca FN x FP ao baixar o limiar:\n{troca.round(3)}")

# ---------------------------------------------------------------------------
# Figura: FN por faixa etária e probabilidade prevista para os doentes
# ---------------------------------------------------------------------------
fig, eixos = plt.subplots(1, 2, figsize=(13, 4.5))
taxa_idade[[f"FN% {n}" for n in modelos]].plot.bar(ax=eixos[0], rot=0)
eixos[0].set_title("% de doentes não detectados por faixa etária")
eixos[0].set_ylabel("% falsos negativos")
for nome, cor in [("KNN", "#4C72B0"), ("XGBoost", "#C44E52")]:
    eixos[1].hist(probas[nome][doentes], bins=30, alpha=0.5, label=nome, color=cor)
eixos[1].axvline(LIMIAR, color="k", ls="--", label=f"limiar {LIMIAR}")
eixos[1].set_title("Probabilidade prevista para os doentes\n"
                   "(à esquerda do limiar = falso negativo)")
eixos[1].legend()
plt.tight_layout()
plt.savefig(PASTA_FIGURAS / "fn_analise.png", dpi=150)
plt.close()
