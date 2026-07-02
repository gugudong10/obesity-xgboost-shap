# CLAUDE.md — src/models/

Model layer: abstract base class, three algorithm wrappers, and a factory for instantiation.

## Design

All models extend `BaseModel` (ABC), which enforces a uniform interface:

```
BaseModel (ABC)
├── fit(X_train, y_train, X_val=None, y_val=None) → self
├── predict(X) → np.ndarray
├── predict_proba(X) → np.ndarray shape=(n_samples, n_classes)
├── evaluate(X_test, y_test, class_names) → dict
├── get_feature_importance() → np.ndarray
├── save(filepath) / load(filepath)
└── attributes: name, model (the sklearn/xgb estimator), training_time, best_params_
```

`evaluate()` returns:
```python
{
    "accuracy": float,
    "precision_macro": float, "recall_macro": float, "f1_macro": float,
    "precision_weighted": float, "recall_weighted": float, "f1_weighted": float,
    "auc_ovr_macro": float or None,
    "y_pred": np.ndarray, "y_prob": np.ndarray,
    "confusion_matrix": np.ndarray,
    "classification_report": str,
}
```

## Algorithm Details

### RandomForestModel (`rf_model.py`)
- Default: n_estimators=200, class_weight="balanced", n_jobs=-1, max_features="sqrt"
- Bagging ensemble — robust to outliers, provides `feature_importances_`

### XGBoostModel (`xgb_model.py`)
- Default: n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8
- Gradient boosting — usually the best performer
- `get_feature_importance()` uses `importance_type="gain"` from the booster

### LogisticRegressionModel (`lr_model.py`)
- Default: solver="lbfgs", max_iter=2000, C=1.0, class_weight="balanced", n_jobs=-1
- **sklearn ≥1.8**: do NOT pass `multi_class` — the solver auto-selects multinomial for lbfgs/saga
- Linear baseline — fastest training, highest interpretability, lowest accuracy

## Factory

`factory.py` provides two functions:

```python
create_model("rf"|"xgb"|"lr", **kwargs) → BaseModel
train_all_models(X_train, y_train, X_val, y_val, **kwargs) → dict[str, BaseModel]
```

Accepted model type strings: `"rf"`, `"random_forest"`, `"xgb"`, `"xgboost"`, `"lr"`, `"logistic_regression"`.

## Adding a New Model

1. Create `src/models/<name>_model.py` with a class extending `BaseModel`
2. Implement: `__init__`, `fit`, `predict`, `predict_proba`
3. Optionally override `get_feature_importance`
4. Register in `src/models/factory.py` → `MODEL_REGISTRY` dict
5. Add its hyperparameter search space to `src/config.py`
6. Add a tuning function in `src/optimizer.py`

Example skeleton:
```python
from src.models.base import BaseModel
from sklearn.svm import SVC

class SVMModel(BaseModel):
    def __init__(self, name="SVM", random_state=42, **kwargs):
        super().__init__(name, random_state)
        defaults = {"kernel": "rbf", "C": 1.0, "probability": True, "random_state": random_state}
        defaults.update(kwargs)
        self.model = SVC(**defaults)

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        t0 = time.time()
        self.model.fit(X_train, y_train)
        self.training_time = time.time() - t0
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)
```
