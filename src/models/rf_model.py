"""
随机森林分类器（Bagging 集成）。
"""
import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from src.models.base import BaseModel


class RandomForestModel(BaseModel):
    """
    随机森林分类器：
      - 基于 Bagging 的决策树集成
      - 对异常值和混合类型特征鲁棒
      - 提供 feature_importances_
      - class_weight='balanced' 处理类别不平衡
    """

    def __init__(self, name: str = "RandomForest", random_state: int = 42, **kwargs):
        super().__init__(name, random_state)
        default_params = {
            "n_estimators": 200,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "max_features": "sqrt",
            "class_weight": "balanced",
            "random_state": random_state,
            "n_jobs": -1,
        }
        default_params.update(kwargs)
        self.model = RandomForestClassifier(**default_params)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray = None, y_val: np.ndarray = None) -> "RandomForestModel":
        t0 = time.time()
        self.model.fit(X_train, y_train)
        self.training_time = time.time() - t0
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def get_feature_importance(self) -> np.ndarray:
        return self.model.feature_importances_
