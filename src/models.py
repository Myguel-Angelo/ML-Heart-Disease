from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from src.config import SEED

def build_knn(n_neighbors: int = 5) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=n_neighbors)),
    ])

def build_xgboost() -> XGBClassifier:
    return XGBClassifier(
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=1,
    )
