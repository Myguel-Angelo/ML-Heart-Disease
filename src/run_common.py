from src.data import load_data, split_xy
from src.models import build_knn, build_xgboost
from src.evaluate import cv_metrics, oof_predict, plot_roc, plot_confusion, save_table

df = load_data()
X, y = split_xy(df)

models = {"KNN": build_knn(), "XGBoost": build_xgboost()}
rows, probas = {}, {}

for name, model in models.items():
    rows[name] = cv_metrics(model, X, y)
    probas[name], pred = oof_predict(model, X, y)
    plot_confusion(name, y, pred)

plot_roc(probas, y)
print(save_table(rows, "common_metrics.csv"))
