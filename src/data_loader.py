"""Dataset loader."""
from pathlib import Path
import pandas as pd


def load_data(data_dir: Path | None = None) -> tuple[pd.DataFrame, str]:
    base = Path(data_dir) if data_dir else Path("data/raw")
    df = pd.read_csv(base / "dataset.csv")
    target_col = df.columns[-1]
    return df, target_col
