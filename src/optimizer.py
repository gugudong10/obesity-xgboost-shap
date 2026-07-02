"""
超参调优模块：GridSearch / RandomizedSearchCV / Bayesian Optimization (Optuna)。
"""
import time
import numpy as np
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, StratifiedKFold,
)
from sklearn.metrics import f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

from src.config import (
    RF_PARAM_DISTRIBUTIONS, XGB_PARAM_DISTRIBUTIONS, LR_PARAM_GRID,
    RANDOM_STATE, N_FOLDS, CLASS_ORDER,
)
import warnings
warnings.filterwarnings("ignore")


def _cv_strategy():
    """5 折分层交叉验证。"""
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)


# ═══════════════════════════════════════════════════════════════
# 随机森林调优 — RandomizedSearchCV
# ═══════════════════════════════════════════════════════════════

def tune_random_forest(X_train, y_train, param_distributions=None,
                       n_iter=30, cv=None, scoring="f1_macro", verbose=1):
    """随机搜索调优随机森林。"""
    if param_distributions is None:
        param_distributions = RF_PARAM_DISTRIBUTIONS
    if cv is None:
        cv = _cv_strategy()

    print(f"    搜索空间: {len(param_distributions)} 个参数, n_iter={n_iter}")
    rf = RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)
    search = RandomizedSearchCV(
        rf, param_distributions, n_iter=n_iter, cv=cv,
        scoring=scoring, random_state=RANDOM_STATE, n_jobs=-1,
        verbose=verbose, return_train_score=True,
    )
    t0 = time.time()
    search.fit(X_train, y_train)
    elapsed = time.time() - t0

    print(f"    最优参数: {search.best_params_}")
    print(f"    最优 {scoring}: {search.best_score_:.4f}")
    print(f"    耗时: {elapsed:.1f}s")
    return search


# ═══════════════════════════════════════════════════════════════
# XGBoost 调优 — Optuna（退化至 RandomizedSearchCV）
# ═══════════════════════════════════════════════════════════════

def tune_xgboost(X_train, y_train, n_trials=30, cv=None, scoring="f1_macro"):
    """
    XGBoost 贝叶斯调优（Optuna）。
    若 Optuna 不可用，退化至 RandomizedSearchCV。
    """
    if cv is None:
        cv = _cv_strategy()

    # 尝试 Optuna
    try:
        return _tune_xgb_optuna(X_train, y_train, n_trials, cv, scoring)
    except ImportError:
        print("    Optuna 不可用，退化为 RandomizedSearchCV")
        return _tune_xgb_randomized(X_train, y_train, n_trials, cv, scoring)


def _tune_xgb_optuna(X_train, y_train, n_trials, cv, scoring):
    """Optuna 贝叶斯搜索。"""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "n_estimators": trial.suggest_int("n_estimators", 50, 500),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma": trial.suggest_float("gamma", 1e-8, 5, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 1, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 1, log=True),
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbosity": 0,
        }
        model = xgb.XGBClassifier(**params)
        scores = []
        for train_idx, val_idx in cv.split(X_train, y_train):
            X_tr, X_va = X_train.iloc[train_idx], X_train.iloc[val_idx]
            y_tr, y_va = y_train.iloc[train_idx], y_train.iloc[val_idx]
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            scores.append(f1_score(y_va, model.predict(X_va), average="macro"))
        return np.mean(scores)

    print(f"    Optuna 贝叶斯搜索, n_trials={n_trials}")
    t0 = time.time()
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    elapsed = time.time() - t0

    print(f"    最优参数: {study.best_params}")
    print(f"    最优 {scoring}: {study.best_value:.4f}")
    print(f"    耗时: {elapsed:.1f}s")

    # 返回包含 best_params_ 的对象
    class OptunaResult:
        def __init__(self, best_params, best_score, elapsed):
            self.best_params_ = best_params
            self.best_score_ = best_score
            self.elapsed = elapsed
    # 去除非模型参数
    clean_params = {k: v for k, v in study.best_params.items()}
    clean_params["random_state"] = RANDOM_STATE
    clean_params["n_jobs"] = -1
    clean_params["verbosity"] = 0
    return OptunaResult(clean_params, study.best_value, elapsed)


def _tune_xgb_randomized(X_train, y_train, n_iter, cv, scoring):
    """退化：RandomizedSearchCV。"""
    print(f"    RandomizedSearchCV fallback, n_iter={n_iter}")
    param_dist = XGB_PARAM_DISTRIBUTIONS
    model = xgb.XGBClassifier(random_state=RANDOM_STATE, n_jobs=-1, verbosity=0)
    search = RandomizedSearchCV(
        model, param_dist, n_iter=n_iter, cv=cv,
        scoring=scoring, random_state=RANDOM_STATE, n_jobs=-1,
        verbose=1, return_train_score=True,
    )
    t0 = time.time()
    search.fit(X_train, y_train)
    elapsed = time.time() - t0
    print(f"    最优参数: {search.best_params_}")
    print(f"    最优 {scoring}: {search.best_score_:.4f}")
    print(f"    耗时: {elapsed:.1f}s")
    return search


# ═══════════════════════════════════════════════════════════════
# 逻辑回归调优 — GridSearchCV
# ═══════════════════════════════════════════════════════════════

def tune_logistic_regression(X_train, y_train, param_grid=None,
                             cv=None, scoring="f1_macro", verbose=1):
    """网格搜索调优逻辑回归。"""
    if param_grid is None:
        param_grid = LR_PARAM_GRID
    if cv is None:
        cv = _cv_strategy()

    n_combos = 1
    for v in param_grid.values():
        n_combos *= len(v)
    print(f"    搜索空间: {n_combos} 个组合")

    lr = LogisticRegression(
        class_weight="balanced",
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    search = GridSearchCV(
        lr, param_grid, cv=cv, scoring=scoring,
        n_jobs=-1, verbose=verbose, return_train_score=True,
    )
    t0 = time.time()
    search.fit(X_train, y_train)
    elapsed = time.time() - t0

    print(f"    最优参数: {search.best_params_}")
    print(f"    最优 {scoring}: {search.best_score_:.4f}")
    print(f"    耗时: {elapsed:.1f}s")
    return search


# ═══════════════════════════════════════════════════════════════
# 汇总调优
# ═══════════════════════════════════════════════════════════════

def run_full_optimization(X_train, y_train) -> dict:
    """
    执行全部三种模型的超参调优。
    Returns: {
        "rf": {"best_params": {...}, "best_score": float},
        "xgb": {...},
        "lr": {...},
    }
    """
    results = {}

    print("\n  --- RandomForest (RandomizedSearchCV) ---")
    rf_search = tune_random_forest(X_train, y_train, verbose=0)
    results["rf"] = {
        "best_params": rf_search.best_params_,
        "best_score": rf_search.best_score_,
    }

    print("\n  --- XGBoost (Optuna / RandomizedSearchCV) ---")
    xgb_search = tune_xgboost(X_train, y_train)
    results["xgb"] = {
        "best_params": xgb_search.best_params_,
        "best_score": xgb_search.best_score_,
    }

    print("\n  --- LogisticRegression (GridSearchCV) ---")
    lr_search = tune_logistic_regression(X_train, y_train, verbose=0)
    results["lr"] = {
        "best_params": lr_search.best_params_,
        "best_score": lr_search.best_score_,
    }

    return results
