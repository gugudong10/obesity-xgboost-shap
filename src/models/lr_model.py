"""
逻辑回归分类器（线性基线）。
"""
import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from src.models.base import BaseModel


class LogisticRegressionModel(BaseModel):
    """
    多分类逻辑回归 (Softmax)：
      - 线性决策边界，可解释性最强
      - class_weight='balanced' 处理类别不平衡
      - L2 正则化防过拟合
    """

    def __init__(self, name: str = "LogisticRegression", random_state: int = 42, **kwargs):
        super().__init__(name, random_state)
        default_params = {
            "solver": "lbfgs",
            "max_iter": 2000,
            "C": 1.0,
            "class_weight": "balanced",
            "random_state": random_state,
            "n_jobs": -1,
        }
        default_params.update(kwargs)
        self.model = LogisticRegression(**default_params)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray = None, y_val: np.ndarray = None) -> "LogisticRegressionModel":
        t0 = time.time()
        self.model.fit(X_train, y_train)
        self.training_time = time.time() - t0
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)
