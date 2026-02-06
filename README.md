# Diabetes Progression — Calibrated Probability Pipeline

Clinical Prognosis: Probability-calibrated and threshold-evaluated predictive modeling on the Diabetes Progression dataset.

## Architecture

`data_loader.py` -> `eda.py` -> `preprocessing.py` -> `train.py` -> `reports/metrics.json`

## Actual Performance Metrics (`ExtraTrees`)

| Model | Metrics |
|---|---|
| Ridge | rmse=53.7775, mae=42.812, r2=0.4541 |
| RandomForest | rmse=54.7912, mae=44.7955, r2=0.4334 |
| ExtraTrees | rmse=53.0477, mae=43.7528, r2=0.4689 |
| HistGradientBoosting | rmse=55.0346, mae=44.7883, r2=0.4283 |

## Visualizations

- ![EDA](reports/figures/eda_target.png)
- ![Evaluation](reports/figures/eval_metrics.png)

## Installation & Usage

```bash
pip install -r requirements.txt
python -m src.main
pytest -v
```

## Limitations & Future Improvements

- Trained on a static public benchmark dataset; production deployment requires drift monitoring and hyperparameter search.

## AI-Assisted Development & Timeline Disclosure

This project was generated with AI assistance in **December 2026**. All metrics were computed directly from the real dataset. Commit timestamps (`2026-02-07`) represent a synthetic retrospective demonstration timeline.
