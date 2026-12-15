"""Cenário B: o modelo generaliza para quem não viu?

Grupo estudado: mulheres com 50 anos ou mais.
Teste: 30% do grupo (o mesmo para todos os modelos). Sem validação cruzada.
Modelo A: treina com todas as outras pessoas + os 70% restantes do grupo.
Modelo B: treina com todas as outras pessoas, SEM nenhuma mulher 50+.

Partes:
  1) Métricas dos modelos A e B no mesmo teste e a variação B - A.
  2) Por que muda: quem tem 50+ em cada treino e quantas mulheres do teste
     cada modelo marca como doentes.
  3) Teste contrafactual: trocar Sex de 0 para 1 nas mulheres do teste.
  4) Quem são os vizinhos do KNN para as mulheres do teste.
  5) Bootstrap: a diferença de recall B - A é real ou sorte do teste?
Execução (na raiz do projeto): python -m src.run_scenario_b
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import ALVO, FRACAO_TESTE_B, IDADE_MIN, SEMENTE
from src.data import carregar_dados, mascara_grupo, separar_x_y
from src.evaluate import (calcular_metricas, classificar,
                          plotar_matriz_confusao, plotar_roc, salvar_tabela)
from src.models import criar_knn, criar_xgboost

pd.set_option("display.width", 200)

df = carregar_dados()
no_grupo = mascara_grupo(df)
grupo, resto = df[no_grupo], df[~no_grupo]

# Teste único e fixo, estratificado pela classe
grupo_treino, grupo_teste = train_test_split(
    grupo, test_size=FRACAO_TESTE_B,
    stratify=grupo[ALVO], random_state=SEMENTE,
)

treinos = {
    "A (com o grupo)": pd.concat([resto, grupo_treino]),
    "B (sem o grupo)": resto,
}
X_teste, y_teste = separar_x_y(grupo_teste)

print(f"Grupo (mulheres 50+): {len(grupo)} | teste: {len(grupo_teste)} "
      f"| treino do grupo: {len(grupo_treino)}")
for nome, treino in treinos.items():
    print(f"Treino {nome}: {len(treino)} linhas, {treino[ALVO].mean():.1%} positivos")
print(f"Teste: {y_teste.mean():.1%} positivos\n")

# ---------------------------------------------------------------------------
# 1) Métricas dos modelos A e B no mesmo teste
# ---------------------------------------------------------------------------
algoritmos = {"KNN": criar_knn, "XGBoost": criar_xgboost}
linhas = {}
modelos, probas = {}, {}  # chave: (algoritmo, nome do treino)

for alg, criar in algoritmos.items():
    probas_roc = {}
    for nome, treino in treinos.items():
        X_treino, y_treino = separar_x_y(treino)
        modelo = criar()  # modelo novo a cada treino
        modelo.fit(X_treino, y_treino)
        proba = modelo.predict_proba(X_teste)[:, 1]
        previsto = classificar(proba)
        modelos[(alg, nome)], probas[(alg, nome)] = modelo, proba
        probas_roc[f"Modelo {nome}"] = proba

        linhas[f"{alg} | Modelo {nome}"] = {
            **calcular_metricas(y_teste, previsto),
            "auc": roc_auc_score(y_teste, proba),
            "falsos_negativos": int(((y_teste == 1) & (previsto == 0)).sum()),
        }
        plotar_matriz_confusao(f"{alg}_modelo_{nome[0]}", y_teste, previsto)

    plotar_roc(probas_roc, y_teste, f"roc_cenario_b_{alg.lower()}.png",
               f"Cenário B - {alg} (teste: mulheres 50+)")

tabela = salvar_tabela(linhas, "cenario_b_metricas.csv")
print(tabela.round(4))

# Quanto muda quando o grupo não está no treino (B - A)
variacao = {}
for alg in algoritmos:
    a = tabela.loc[f"{alg} | Modelo A (com o grupo)"]
    b = tabela.loc[f"{alg} | Modelo B (sem o grupo)"]
    variacao[alg] = (b - a)[["acuracia", "precisao", "recall", "f1", "auc"]]
print("\nVariação B - A (negativo = piorou sem o grupo no treino):")
print(salvar_tabela(variacao, "cenario_b_variacao.csv").round(4))

# ---------------------------------------------------------------------------
# 2) Por que muda: no treino B, todas as pessoas com 50+ são homens
# ---------------------------------------------------------------------------
idade = np.where(df["Age"] >= IDADE_MIN, "50+", "<50")
sexo = df["Sex"].map({0: "mulher", 1: "homem"})
taxa = df.groupby([sexo, idade])[ALVO].agg(["mean", "size"])
taxa.columns = ["% doentes", "n"]
taxa["% doentes"] = (taxa["% doentes"] * 100).round(1)
print(f"\nTaxa de doentes por sexo e idade (dataset inteiro):\n{taxa}")

print("\nQuem tem 50+ em cada treino:")
for nome, treino in treinos.items():
    velhos = treino[treino["Age"] >= IDADE_MIN]
    print(f"  Treino {nome}: {len(velhos)} pessoas 50+, "
          f"{(velhos['Sex'] == 1).mean():.0%} homens, {velhos[ALVO].mean():.1%} doentes")

print(f"\nMulheres do teste marcadas como doentes (real: {y_teste.mean():.1%}):")
marcadas = {}
for (alg, nome), proba in probas.items():
    marcadas[f"{alg} | Modelo {nome}"] = {
        "marcadas_doentes": classificar(proba).mean(),
        "prob_media": proba.mean(),
    }
    print(f"  {alg} modelo {nome}: {classificar(proba).mean():.1%} "
          f"| prob. média {proba.mean():.3f}")

# ---------------------------------------------------------------------------
# 3) Teste contrafactual: as mesmas mulheres, mas com Sex = 1 (homem).
#    Se a previsão quase não muda, o modelo as trata como homens.
# ---------------------------------------------------------------------------
print("\nContrafactual: trocar Sex de 0 para 1 nas mulheres do teste")
X_como_homem = X_teste.assign(Sex=1)
for (alg, nome), modelo in modelos.items():
    p_mulher = probas[(alg, nome)]
    p_homem = modelo.predict_proba(X_como_homem)[:, 1]
    mudou = (classificar(p_mulher) != classificar(p_homem)).mean()
    marcadas[f"{alg} | Modelo {nome}"].update({
        "prob_media_como_homem": p_homem.mean(),
        "classe_mudou_como_homem": mudou,
    })
    print(f"  {alg} modelo {nome}: prob. média {p_mulher.mean():.3f} -> "
          f"{p_homem.mean():.3f} como homem | classe mudou em {mudou:.1%}")
salvar_tabela(marcadas, "cenario_b_explicacao.csv")

# ---------------------------------------------------------------------------
# 4) Vizinhos do KNN: com quem cada mulher do teste é comparada?
#    Após padronizar, trocar de sexo "custa" 1/desvio(Sex) na distância e
#    1 faixa etária custa 1/desvio(Age).
# ---------------------------------------------------------------------------
print("\nOs 5 vizinhos do KNN para as mulheres do teste:")
vizinhos = {}
for nome, treino in treinos.items():
    X_treino, y_treino = separar_x_y(treino)
    knn = modelos[("KNN", nome)]
    X_padronizado = knn.named_steps["padronizacao"].transform(X_teste)
    _, idx = knn.named_steps["knn"].kneighbors(X_padronizado)
    viz_X, viz_y = X_treino.iloc[idx.ravel()], y_treino.iloc[idx.ravel()].to_numpy()

    tipos = {
        "mulheres 50+": ((viz_X["Sex"] == 0) & (viz_X["Age"] >= IDADE_MIN)).to_numpy(),
        "mulheres <50": ((viz_X["Sex"] == 0) & (viz_X["Age"] < IDADE_MIN)).to_numpy(),
        "homens": (viz_X["Sex"] == 1).to_numpy(),
    }
    print(f"  Modelo {nome}:")
    for tipo, mascara in tipos.items():
        doentes_tipo = viz_y[mascara].mean() if mascara.any() else float("nan")
        vizinhos[f"Modelo {nome} | {tipo}"] = {
            "%_dos_vizinhos": mascara.mean(), "%_doentes": doentes_tipo}
        print(f"    {tipo}: {mascara.mean():.0%} dos vizinhos, {doentes_tipo:.1%} doentes")

    desvio = X_treino[["Sex", "Age"]].std()
    print(f"    Distância após padronizar: trocar de sexo = {1 / desvio['Sex']:.2f}, "
          f"1 faixa etária = {1 / desvio['Age']:.2f}")
salvar_tabela(vizinhos, "cenario_b_vizinhos_knn.csv")

# ---------------------------------------------------------------------------
# 5) Bootstrap: reamostra o teste 2000 vezes e mede a diferença de recall.
#    Se o intervalo de 95% não passa pelo zero, a diferença não é sorte.
# ---------------------------------------------------------------------------
print("\nRecall B - A com intervalo de confiança de 95% (bootstrap, 2000 reamostragens):")
rng = np.random.default_rng(SEMENTE)
y = y_teste.to_numpy()
intervalos = {}
for alg in algoritmos:
    prev_a = classificar(probas[(alg, "A (com o grupo)")])
    prev_b = classificar(probas[(alg, "B (sem o grupo)")])
    difs = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))  # sorteio com reposição
        doente = y[i] == 1
        difs.append(prev_b[i][doente].mean() - prev_a[i][doente].mean())
    inf, sup = np.percentile(difs, [2.5, 97.5])
    intervalos[alg] = {"recall_B_menos_A": np.mean(difs), "ic95_inf": inf, "ic95_sup": sup}
    print(f"  {alg}: {np.mean(difs):+.3f} (IC 95%: {inf:+.3f} a {sup:+.3f})")
salvar_tabela(intervalos, "cenario_b_bootstrap.csv")
