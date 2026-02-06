"""Exploratory Data Analysis."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def run_eda(df: pd.DataFrame, target_col: str, figures_dir: Path) -> dict:
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    df[target_col].hist(bins=20, ax=ax, color="#2563eb", edgecolor="white")
    ax.set_title(f"Target Distribution ({target_col})")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_target.png", dpi=120)
    plt.close(fig)
    return {"n_rows": int(df.shape[0]), "n_cols": int(df.shape[1]), "missing": int(df.isna().sum().sum())}
