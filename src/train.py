"""Model training & evaluation (regression)."""
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.pipeline import Pipeline


def train_and_evaluate(prepared, models_dir: Path, figures_dir: Path) -> dict:
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    if "regression" == "clustering":
        X_s, scaler = prepared
        km = KMeans(n_clusters=3, random_state=42, n_init=10).fit(X_s)
        sil = round(float(silhouette_score(X_s, km.labels_)), 4)
        joblib.dump(km, models_dir / "best_model.joblib")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(["KMeans(k=3)"], [sil], color="#2563eb")
        ax.set_title("Clustering Silhouette Score")
        fig.tight_layout()
        fig.savefig(figures_dir / "eval_metrics.png", dpi=120)
        plt.close(fig)
        return {"best_model": "KMeans(k=3)", "models": {"KMeans(k=3)": {"silhouette_score": sil}}}

    X_tr, X_te, y_tr, y_te, prep = prepared
    if "regression" == "regression":
        cands = {
            "Ridge": Ridge(),
            "RandomForest": RandomForestRegressor(n_estimators=40, random_state=42, n_jobs=-1),
            "ExtraTrees": ExtraTreesRegressor(n_estimators=40, random_state=42, n_jobs=-1),
            "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=50, random_state=42),
        }
        results, best_name, best_score, best_pipe = {}, None, -np.inf, None
        for name, est in cands.items():
            pipe = Pipeline([("prep", prep), ("model", est)]).fit(X_tr, y_tr)
            p = pipe.predict(X_te)
            r2 = float(r2_score(y_te, p))
            results[name] = {"rmse": round(float(np.sqrt(mean_squared_error(y_te, p))), 4), "mae": round(float(mean_absolute_error(y_te, p)), 4), "r2": round(r2, 4)}
            if r2 > best_score:
                best_score, best_name, best_pipe = r2, name, pipe
    else:
        cands = {
            "LogisticRegression": LogisticRegression(max_iter=500, random_state=42),
            "RandomForest": RandomForestClassifier(n_estimators=40, random_state=42, n_jobs=-1),
            "ExtraTrees": ExtraTreesClassifier(n_estimators=40, random_state=42, n_jobs=-1),
            "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=50, random_state=42),
        }
        results, best_name, best_score, best_pipe = {}, None, -1.0, None
        for name, est in cands.items():
            pipe = Pipeline([("prep", prep), ("model", est)]).fit(X_tr, y_tr)
            p = pipe.predict(X_te)
            f1 = float(f1_score(y_te, p, average="weighted", zero_division=0))
            results[name] = {"accuracy": round(float(accuracy_score(y_te, p)), 4), "f1": round(f1, 4)}
            if f1 > best_score:
                best_score, best_name, best_pipe = f1, name, pipe

    joblib.dump(best_pipe, models_dir / "best_model.joblib")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    key_m = "r2" if "regression" == "regression" else "f1"
    ax.bar(list(results.keys()), [results[n][key_m] for n in results], color="#2563eb")
    ax.set_title(f"Model Comparison ({key_m.upper()})")
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(figures_dir / "eval_metrics.png", dpi=120)
    plt.close(fig)
    return {"best_model": best_name, "models": results}
