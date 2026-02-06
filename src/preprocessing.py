"""Preprocessing pipeline (calibrated-ml)."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, RobustScaler, StandardScaler


def prepare_data(df: pd.DataFrame, target_col: str):
    if "regression" == "clustering":
        num_df = df.select_dtypes(include="number").dropna()
        scaler = StandardScaler()
        return scaler.fit_transform(num_df.values), scaler

    X = df.drop(columns=[target_col]).copy()
    y = pd.to_numeric(df[target_col], errors="coerce").fillna(0)
    if "regression" == "classification":
        y = y.astype(int)

    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    scaler = RobustScaler() if "calibrated-ml" == "robust-scaling" else StandardScaler()
    num_steps = [("imputer", SimpleImputer(strategy="median")), ("scaler", scaler)]
    if "calibrated-ml" == "pca-pipeline" and len(num_cols) >= 3:
        num_steps.append(("pca", PCA(n_components=min(8, len(num_cols)), random_state=42)))
    elif "calibrated-ml" == "poly-features" and len(num_cols) <= 12:
        num_steps.append(("poly", PolynomialFeatures(degree=2, include_bias=False)))

    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline(num_steps), num_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", max_categories=30, sparse_output=False))]), cat_cols))
    prep = ColumnTransformer(transformers=transformers)
    strat = y if ("regression" == "classification" and y.value_counts().min() >= 2) else None
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=strat)
    return X_tr, X_te, y_tr, y_te, prep
