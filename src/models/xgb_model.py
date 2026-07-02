"""
XGBoost 分类器（Boosting 集成）。
"""
import time
import numpy as np
import xgboost as xgb
from src.models.base import BaseModel


class XGBoostModel(BaseModel):
    """
    XGBoost 分类器：
      - 基于梯度提升的决策树集成
      - 表格数据 SOTA 性能
      - 内置 L1/L2 正则化
      - 自动处理缺失值
    """

    def __init__(self, name: str = "XGBoost", random_state: int = 42, **kwargs):
        super().__init__(name, random_state)
        default_params = {
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 1,
            "gamma": 0,
            "reg_alpha": 0,
            "reg_lambda": 1,
            "eval_metric": "mlogloss",
            "random_state": random_state,
            "n_jobs": -1,
            "verbosity": 0,
        }
        default_params.update(kwargs)
        self.model = xgb.XGBClassifier(**default_params)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray = None, y_val: np.ndarray = None) -> "XGBoostModel":
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))
        t0 = time.time()
        self.model.fit(X_train, y_train, eval_set=eval_set, verbose=False)
        self.training_time = time.time() - t0
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def get_feature_importance(self) -> np.ndarray:
        importance = self.model.get_booster().get_score(importance_type="gain")
        all_features = np.zeros(self.model.n_features_in_)
        feature_names = self.model.get_booster().feature_names
        if feature_names:
            name_to_idx = {name: i for i, name in enumerate(feature_names)}
            for k, v in importance.items():
                idx = name_to_idx.get(k)
                if idx is not None:
                    all_features[idx] = v
        else:
            # 无列名时按 f0, f1... 解析
            for k, v in importance.items():
                idx = int(k.replace("f", ""))
                all_features[idx] = v
        return all_features
