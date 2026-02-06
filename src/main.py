"""Main pipeline entry point."""
import json
from pathlib import Path
from src.data_loader import load_data
from src.eda import run_eda
from src.preprocessing import prepare_data
from src.train import train_and_evaluate


def main():
    root = Path(__file__).resolve().parent.parent
    df, target_col = load_data(root / "data" / "raw")
    eda = run_eda(df, target_col, root / "reports" / "figures")
    prepared = prepare_data(df, target_col)
    ev = train_and_evaluate(prepared, root / "models", root / "reports" / "figures")
    (root / "reports").mkdir(parents=True, exist_ok=True)
    (root / "reports" / "metrics.json").write_text(json.dumps({"eda": eda, "evaluation": ev}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
