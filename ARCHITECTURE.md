# ARCHITECTURE.md

Project architecture and navigation map for the Obesity Level Prediction ML Pipeline.

## Directory Layout

```
├── main.py                    ← Entry point: run the full pipeline
├── requirements.txt           ← Python dependencies
├── obesity_level.csv          ← Raw dataset (20,758 records, read-only)
├── ARCHITECTURE.md            ← This file: project navigation
│
├── src/                       ← All source code
│   ├── config.py              ← Global config (paths, features, hyperparam spaces, seed)
│   ├── utils.py               ← set_random_seed(), apply_a4_style(), a4_figsize(), save_pub(), Timer
│   ├── data_loader.py         ← CSV read + fix corrupted names/values
│   ├── eda.py                 ← Quality report, 7 charts, outlier detection
│   ├── preprocessing.py       ← Feature engineering, encoding, scaling, train/val/test split
│   ├── evaluator.py           ← Metrics, confusion matrix, ROC/PR curves, comparison plots
│   ├── optimizer.py           ← Hyperparameter tuning (Grid/Random/Optuna + 5-fold CV)
│   ├── interpret.py           ← Feature importance, SHAP, business report (Chinese)
│   └── models/                ← Model implementations
│       ├── base.py            ← BaseModel ABC (fit/predict/predict_proba/evaluate)
│       ├── rf_model.py        ← RandomForestClassifier wrapper
│       ├── xgb_model.py       ← XGBClassifier wrapper
│       ├── lr_model.py        ← LogisticRegression wrapper
│       └── factory.py         ← create_model() + train_all_models()
│
├── tests/                     ← Test suite
│   ├── conftest.py            ← Shared fixtures (df, prep — session-scoped)
│   └── test_pipeline.py       ← 56 tests covering all modules
│
└── outputs/                   ← All generated artifacts (gitignored)
    ├── figures/               ← Charts: EDA, confusion matrices, ROC, PR, SHAP
    ├── models/                ← Trained model .joblib files
    └── results/               ← metrics_comparison.csv
```

## How to Find Things

| What you need | Where to look |
|---------------|---------------|
| Run the pipeline | `main.py` |
| Change hyperparameters | `src/config.py` → `*_PARAM_*` blocks |
| Add a new feature | `src/preprocessing.py` → `engineer_features()` |
| Add a new model | `src/models/base.py` (ABC), `src/models/factory.py` (register) |
| Change preprocessing logic | `src/preprocessing.py` → `run_preprocessing_pipeline()` |
| Add an evaluation metric | `src/evaluator.py` → `compute_metrics()` |
| Customize tuning | `src/optimizer.py` → per-model `tune_*()` functions |
| Change visualization style | `src/config.py` → `PLOT_STYLE`, `FIGURE_DPI` |
| Understand data | `src/data_loader.py` docstring |

## Data Flow

```
obesity_level.csv
    │ data_loader.load_data()
    │   ├─ Rename 0be1dad → Obesity_Level
    │   ├─ Fix 0rmal_Weight → Normal_Weight
    │   └─ Fix CAEC/CALC '0' → 'Never'
    ▼
    │ eda.run_full_eda()
    │   └─ 7 charts → outputs/figures/
    ▼
    │ preprocessing.run_preprocessing_pipeline()
    │   ├─ Engineer 4 features (BMI, BMIAct, Diet_Score, Sedentary_Score)
    │   ├─ OrdinalEncoder: CAEC, CALC (predefined categories)
    │   ├─ OneHotEncoder: Gender, MTRANS
    │   ├─ LabelEncoder: target (CLASS_ORDER)
    │   ├─ Train/Val/Test split (70/15/15 stratified)
    │   ├─ Age Winsorization (fit on train only)
    │   └─ StandardScaler: numeric columns (fit on train only)
    ▼
    │ models/factory.train_all_models()
    │   └─ RF + XGB + LR (default params)
    ▼
    │ evaluator.*
    │   ├─ Metrics per model
    │   ├─ Confusion matrix heatmaps
    │   ├─ ROC curves (OVR + macro avg)
    │   ├─ PR curves (OVR)
    │   ├─ Metrics comparison bar chart
    │   └─ Training time bar chart
    ▼
    │ optimizer.run_full_optimization()
    │   ├─ RF: RandomizedSearchCV (30 iters, 5-fold)
    │   ├─ XGB: Optuna Bayesian (30 trials) / fallback RandomizedSearchCV
    │   └─ LR: GridSearchCV (36 combos, 5-fold)
    ▼
    │ Re-train with best params → evaluator (tuned confusion matrices)
    ▼
    │ interpret.*
    │   ├─ Feature importance bar charts (RF + XGB)
    │   ├─ SHAP summary beeswarm
    │   ├─ SHAP dependence plots (top 5 features)
    │   └─ Business insights report (Chinese)
    ▼
    │ Summary: baseline vs tuned F1 comparison
```

## Key Numbers

| Item | Value |
|------|-------|
| Records | 20,758 |
| Original features | 17 (excluding id) |
| Engineered features | 4 |
| Final encoded features | 23 |
| Target classes | 7 |
| Train / Val / Test | 14,530 / 3,114 / 3,114 (70/15/15 stratified) |
| Random seed | 42 |
