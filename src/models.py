"""Os dois algoritmos comparados: KNN (baseline) e XGBoost (sorteado)."""
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import SEMENTE


def criar_knn(k: int = 5) -> Pipeline:
    """KNN com padronização antes (média 0, desvio 1 em cada feature).

    O KNN decide pela distância entre pessoas. Sem padronizar, features de
    escala grande (BMI até 98, PhysHlth até 30) dominariam as binárias (0 ou 1).
    Dentro do Pipeline, a padronização é aprendida só com os dados de treino.
    """
    return Pipeline([
        ("padronizacao", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k)),
    ])


def criar_xgboost() -> XGBClassifier:
    """XGBoost com os hiperparâmetros padrão da biblioteca.

    Sem padronização: as árvores comparam cada feature com um limiar
    (ex.: Age >= 9), então a escala da feature não muda o resultado.
    n_jobs=1 (um núcleo) deixa o resultado idêntico em qualquer máquina.
    """
    return XGBClassifier(
        eval_metric="logloss",
        random_state=SEMENTE,
        n_jobs=1,
    )
