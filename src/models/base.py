"""
模型抽象基类：统一所有模型的接口。
"""
import os
import joblib
import numpy as np
from abc import ABC, abstractmethod
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)


class BaseModel(ABC):
    """所有模型的统一接口。"""

    def __init__(self, name: str, random_state: int = 42):
        self.name = name
        self.random_state = random_state
        self.model = None
        self.best_params_ = None
        self.training_time = 0.0

    @abstractmethod
    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray = None, y_val: np.ndarray = None) -> "BaseModel":
        """训练模型，返回 self。"""
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测类别。"""
        pass

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """预测概率，shape=(n_samples, n_classes)。"""
        pass

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray,
                 class_names: list = None) -> dict:
        """
        完整评估：accuracy, precision, recall, f1 (macro & weighted),
        AUC-OVR, confusion matrix, classification report。
        """
        y_pred = self.predict(X_test)
        y_prob = self.predict_proba(X_test)

        metrics = {
            "model": self.name,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
            "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
            "precision_weighted": precision_score(y_test, y_pred, average="weighted", zero_division=0),
            "recall_weighted": recall_score(y_test, y_pred, average="weighted", zero_division=0),
            "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
            "y_pred": y_pred,
            "y_prob": y_prob,
            "confusion_matrix": confusion_matrix(y_test, y_pred),
            "classification_report": classification_report(
                y_test, y_pred, target_names=class_names, zero_division=0
            ),
        }

        # AUC-OVR (macro)
        try:
            metrics["auc_ovr_macro"] = roc_auc_score(
                y_test, y_prob, multi_class="ovr", average="macro"
            )
        except ValueError:
            # 若某类别缺失
            metrics["auc_ovr_macro"] = None

        return metrics

    def get_feature_importance(self) -> np.ndarray:
        """返回特征重要性（树模型实现）。"""
        if hasattr(self.model, "feature_importances_"):
            return self.model.feature_importances_
        return np.array([])

    def save(self, filepath: str) -> None:
        """序列化保存模型。"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath: str) -> "BaseModel":
        """反序列化加载模型。"""
        return joblib.load(filepath)
