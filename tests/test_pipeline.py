"""Pytest suite."""
import json
from pathlib import Path
from src.data_loader import load_data


def test_dataset_and_metrics():
    root = Path(__file__).resolve().parent.parent
    df, _ = load_data(root / "data" / "raw")
    assert len(df) > 50
    m = json.loads((root / "reports" / "metrics.json").read_text(encoding="utf-8"))
    assert "best_model" in m["evaluation"]
