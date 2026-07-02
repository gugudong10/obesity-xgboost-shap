# Obesity Level Prediction — ML Pipeline

7-class obesity classification using health & lifestyle data (20,758 records).

## Quick Start

```bash
cd "F:\Dingding\jupyterSpark\数据挖掘\大作业"
pip install -r requirements.txt
python main.py
```

Pipeline: data loading → EDA → preprocessing → baseline (3 models) → hyperparameter tuning → SHAP interpretation.

## Project Structure

```
├── main.py                  # Entry point: 7-step pipeline
├── requirements.txt         # Python dependencies
├── obesity_level.csv        # Raw dataset (20,758 records)
│
├── src/                     # Source code
│   ├── config.py            # Global config (paths, features, hyperparam spaces, seed)
│   ├── utils.py             # Utilities (random seed, A4 figure styling, Timer)
│   ├── data_loader.py       # CSV read + fix 3 corrupted values
│   ├── eda.py               # Quality report + 7 charts (Nature publication style)
│   ├── preprocessing.py     # Feature engineering, encoding, scaling, 70/15/15 split
│   ├── evaluator.py         # Metrics, confusion matrix, ROC/PR, comparison charts
│   ├── optimizer.py         # Hyperparameter tuning (RandomizedSearchCV / Optuna / GridSearchCV)
│   ├── interpret.py         # Feature importance, SHAP beeswarm/dependence, business insights
│   └── models/              # Model implementations
│       ├── base.py          # Abstract base (fit/predict/evaluate)
│       ├── rf_model.py      # Random Forest wrapper
│       ├── xgb_model.py     # XGBoost wrapper
│       ├── lr_model.py      # Logistic Regression wrapper
│       └── factory.py       # create_model() + train_all_models()
│
└── tests/                   # Test suite (56 tests)
    ├── conftest.py          # Shared fixtures
    └── test_pipeline.py     # All module tests
```

## Models & Metrics

| Model | Tuning | Algorithm |
|-------|--------|-----------|
| Random Forest | RandomizedSearchCV (30 iter, 5-fold CV) | Bagging |
| XGBoost | Optuna Bayesian (30 trials) | Boosting |
| Logistic Regression | GridSearchCV (36 combos, 5-fold CV) | Linear |

Metrics: Accuracy, Precision (Macro/Weighted), Recall (Macro/Weighted), F1 (Macro/Weighted), AUC-OVR.

## Key Numbers

| Item | Value |
|------|-------|
| Features (original) | 17 |
| Engineered features | 4 (BMI, BMIAct, Diet_Score, Sedentary_Score) |
| Final encoded features | 23 |
| Target classes | 7 |
| Train / Val / Test | 14,530 / 3,114 / 3,114 (70/15/15 stratified) |
| Random seed | 42 |

## Environment

- Python 3.11.6, scikit-learn 1.8.0, XGBoost 3.2.0, SHAP 0.51.0
- Matplotlib backend: Agg (headless-compatible)
- All figures use A4 Word-compatible styling (7.2in width, 300 DPI, 10pt font)

## Output

All generated files go to `outputs/`: `figures/` (SVG + PNG), `models/` (joblib), `results/` (CSV).
