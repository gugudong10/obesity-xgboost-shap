# CODE_MAP.md

Project navigation map for the Obesity Level Prediction ML Pipeline.

## Directory Layout

```
大作业/
├── main.py                         ← 🔵 Entry point: run the full pipeline
├── gen_eda.py                      ← Regenerate EDA figures only (~5s)
├── gen_eval.py                     ← Regenerate evaluation figures (~30s)
├── gen_metrics.py                  ← Regenerate metrics_comparison only (~10s)
├── obesity_level.csv               ← Raw dataset (read-only, never edit)
├── requirements.txt                ← Python dependencies
├── 数据字典_obesity_level.md       ← Data dictionary (Chinese)
├── 4230214118.DOCX                 ← Course report (Chinese)
├── 报告生成 prompt.md              ← Report generation prompt template
├── 对话记录.md                     ← Full conversation log (Chinese)
│
├── CODE_MAP.md                     ← This file: project navigation
├── CLAUDE.md                       ← Root: overview, run command, env, quirks
│
├── src/                            ← All source code
│   ├── CLAUDE.md                   ← Architecture, data flow, module guide
│   ├── config.py                   ← Global config (paths, features, hyperparam spaces, seed)
│   ├── utils.py                    ← set_random_seed(), apply_a4_style(), a4_figsize(), save_pub(), Timer
│   ├── data_loader.py              ← CSV read + fix corrupted names/values
│   ├── eda.py                      ← Quality report, 7 charts, outlier detection
│   ├── preprocessing.py            ← Feature engineering, encoding, scaling, train/val/test split
│   ├── evaluator.py                ← Metrics, confusion matrix, ROC/PR curves, comparison plots
│   ├── optimizer.py                ← Hyperparameter tuning (Grid/Random/Optuna + 5-fold CV)
│   ├── interpret.py                ← Feature importance, SHAP, business report (Chinese)
│   └── models/                     ← Model implementations
│       ├── CLAUDE.md               ← Model API, factory pattern, adding new models
│       ├── base.py                 ← BaseModel ABC (fit/predict/predict_proba/evaluate)
│       ├── rf_model.py             ← RandomForestClassifier wrapper
│       ├── xgb_model.py            ← XGBClassifier wrapper
│       ├── lr_model.py             ← LogisticRegression wrapper
│       └── factory.py              ← create_model() + train_all_models()
│
├── tests/                          ← Test suite
│   ├── conftest.py                  ← Shared fixtures (df, prep — session-scoped)
│   └── test_pipeline.py             ← 38 tests covering all modules
│
└── outputs/                        ← All generated artifacts
    ├── CLAUDE.md                   ← Output directory conventions
    ├── figures/                    ← Charts: EDA, confusion matrices, ROC, PR, SHAP
    ├── models/                     ← Trained model .joblib files
    └── results/                    ← metrics_comparison.csv
```

## How to Find Things

| What you need | Where to look |
|---------------|---------------|
| Run the pipeline | `main.py` |
| Change hyperparameters | `src/config.py` → `*_PARAM_*` blocks |
| Add a new feature | `src/preprocessing.py` → `engineer_features()` |
| Add a new model | `src/models/base.py` (ABC), `src/models/factory.py` (register), `src/models/CLAUDE.md` (guide) |
| Change preprocessing logic | `src/preprocessing.py` → `run_preprocessing_pipeline()` |
| Add an evaluation metric | `src/evaluator.py` → `compute_metrics()` |
| Customize tuning | `src/optimizer.py` → per-model `tune_*()` functions |
| Change visualization style | `src/config.py` → `PLOT_STYLE`, `FIGURE_DPI` |
| Understand data | `数据字典_obesity_level.md` or `src/data_loader.py` docstring |
| Understand architecture | `src/CLAUDE.md` |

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
    │   ├─ Winsorize Age (1%/99% clip)
    │   ├─ OrdinalEncoder: CAEC, CALC
    │   ├─ OneHotEncoder: Gender, MTRANS
    │   ├─ LabelEncoder: target (CLASS_ORDER)
    │   ├─ StandardScaler: numeric columns
    │   └─ Stratified split: 70% train / 15% val / 15% test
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
| Train/Val/Test split | 14,530 / 3,114 / 3,114 |
| Random seed | 42 |
