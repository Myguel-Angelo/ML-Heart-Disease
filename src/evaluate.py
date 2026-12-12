import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from src.config import FIGURES_DIR, N_SPLITS, SCORING, SEED, TABLES_DIR

def get_cv() -> StratifiedKFold:
    # Mesmo objeto/semente para todos os modelos: folds idênticos
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

def cv_metrics(model, X, y) -> dict:
    res = cross_validate(model, X, y, cv=get_cv(), scoring=SCORING, n_jobs=N_SPLITS)
    out = {}
    for m in SCORING:
        scores = res[f"test_{m}"]
        out[m] = f"{scores.mean():.4f} ± {scores.std():.4f}"
    return out

def oof_predict(model, X, y):
    """Probabilidades e classes previstas fora do fold (para ROC, matriz e FN)."""
    proba = cross_val_predict(model, X, y, cv=get_cv(),
                              method="predict_proba", n_jobs=N_SPLITS)[:, 1]
    return proba, (proba >= 0.5).astype(int)

def plot_roc(results: dict, y, filename: str = "roc.png"):
    """results = {'KNN': proba_knn, 'XGBoost': proba_xgb}"""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 5))
    for name, proba in results.items():
        fpr, tpr, _ = roc_curve(y, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y, proba):.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("Taxa de falsos positivos"); plt.ylabel("Taxa de verdadeiros positivos")
    plt.legend(); plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=150); plt.close()

def plot_confusion(name: str, y, pred):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ConfusionMatrixDisplay.from_predictions(y, pred, cmap="Blues")
    plt.title(name); plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"confusion_{name.lower()}.png", dpi=150); plt.close()

def save_table(rows: dict, filename: str):
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).T
    df.to_csv(TABLES_DIR / filename)
    return df
