"""Validação cruzada, métricas, gráficos (ROC e matriz de confusão) e tabelas."""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold

from src.config import LIMIAR, N_FOLDS, PASTA_FIGURAS, PASTA_TABELAS, SEMENTE

# Métricas pedidas no enunciado
METRICAS = {
    "acuracia": accuracy_score,
    "precisao": precision_score,
    "recall": recall_score,
    "f1": f1_score,
}


def classificar(proba):
    """Converte a probabilidade de doença em classe: 1 (doente) ou 0."""
    return (proba >= LIMIAR).astype(int)


def calcular_metricas(y_real, y_previsto) -> dict:
    return {nome: metrica(y_real, y_previsto) for nome, metrica in METRICAS.items()}


def validacao_cruzada(modelo, X, y):
    """Validação cruzada estratificada de N_FOLDS folds.

    A mesma semente gera as mesmas partições para qualquer modelo, então
    KNN e XGBoost são treinados e testados exatamente nos mesmos dados.

    Em cada fold: treina um modelo novo com 4/5 dos dados e testa no 1/5
    restante. Ao final, cada pessoa foi testada exatamente uma vez.

    Retorna:
      metricas_por_fold: DataFrame com uma linha por fold.
      proba: probabilidade de doença de cada pessoa, dada pelo modelo do fold
             em que ela ficou no teste (usada na ROC, na matriz de confusão
             e no estudo dos falsos negativos).
    """
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEMENTE)
    proba = pd.Series(0.0, index=y.index)
    metricas_por_fold = []

    for idx_treino, idx_teste in folds.split(X, y):
        m = clone(modelo)  # modelo novo, sem nada aprendido em outro fold
        m.fit(X.iloc[idx_treino], y.iloc[idx_treino])
        p = m.predict_proba(X.iloc[idx_teste])[:, 1]
        proba.iloc[idx_teste] = p
        metricas_por_fold.append(calcular_metricas(y.iloc[idx_teste], classificar(p)))

    return pd.DataFrame(metricas_por_fold), proba


def resumir_folds(metricas_por_fold: pd.DataFrame) -> dict:
    """Média e desvio-padrão de cada métrica entre os folds."""
    resumo = {}
    for nome, valores in metricas_por_fold.items():
        resumo[f"{nome}_media"] = valores.mean()
        resumo[f"{nome}_desvio"] = valores.std(ddof=0)
    return resumo


def media_desvio_texto(tabela: pd.DataFrame) -> pd.DataFrame:
    """Junta média e desvio em 'média ± desvio', só para exibir."""
    return pd.DataFrame({
        nome: tabela[f"{nome}_media"].map("{:.4f}".format)
        + " ± " + tabela[f"{nome}_desvio"].map("{:.4f}".format)
        for nome in METRICAS
    })


def plotar_roc(probas: dict, y, arquivo: str, titulo: str = ""):
    """Curva ROC de vários modelos no mesmo gráfico.

    probas = {"nome do modelo": probabilidades previstas}
    """
    PASTA_FIGURAS.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 5))
    for nome, proba in probas.items():
        tfp, tvp, _ = roc_curve(y, proba)
        plt.plot(tfp, tvp, label=f"{nome} (AUC = {roc_auc_score(y, proba):.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)  # classificador aleatório
    plt.xlabel("Taxa de falsos positivos")
    plt.ylabel("Taxa de verdadeiros positivos (recall)")
    plt.title(titulo)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PASTA_FIGURAS / arquivo, dpi=150)
    plt.close()


def plotar_matriz_confusao(nome: str, y_real, y_previsto):
    PASTA_FIGURAS.mkdir(parents=True, exist_ok=True)
    ConfusionMatrixDisplay.from_predictions(y_real, y_previsto, cmap="Blues")
    plt.title(nome)
    plt.tight_layout()
    plt.savefig(PASTA_FIGURAS / f"matriz_confusao_{nome.lower()}.png", dpi=150)
    plt.close()


def salvar_tabela(linhas: dict, arquivo: str) -> pd.DataFrame:
    """linhas = {"nome da linha": {coluna: valor}}; salva em CSV e retorna."""
    PASTA_TABELAS.mkdir(parents=True, exist_ok=True)
    tabela = pd.DataFrame(linhas).T
    tabela.to_csv(PASTA_TABELAS / arquivo)
    return tabela
