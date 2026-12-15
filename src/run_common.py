"""Parte comum: KNN x XGBoost com validação cruzada de 5 folds.

Gera: tabela de métricas (média e desvio), curva ROC e matrizes de confusão.
Execução (na raiz do projeto): python -m src.run_common
"""
from src.data import carregar_dados, separar_x_y
from src.evaluate import (classificar, media_desvio_texto, plotar_matriz_confusao,
                          plotar_roc, resumir_folds, salvar_tabela,
                          validacao_cruzada)
from src.models import criar_knn, criar_xgboost

df = carregar_dados()
X, y = separar_x_y(df)

modelos = {"KNN": criar_knn(), "XGBoost": criar_xgboost()}
resumo, probas = {}, {}

for nome, modelo in modelos.items():
    metricas_por_fold, probas[nome] = validacao_cruzada(modelo, X, y)
    resumo[nome] = resumir_folds(metricas_por_fold)
    plotar_matriz_confusao(nome, y, classificar(probas[nome]))

plotar_roc(probas, y, "roc_parte_comum.png", "Parte comum: validação cruzada de 5 folds")
tabela = salvar_tabela(resumo, "metricas_parte_comum.csv")
print(media_desvio_texto(tabela))
