"""
模型工厂：按名称创建模型实例，批量训练。
"""
from src.models.rf_model import RandomForestModel
from src.models.xgb_model import XGBoostModel
from src.models.lr_model import LogisticRegressionModel

MODEL_REGISTRY = {
    "rf": RandomForestModel,
    "random_forest": RandomForestModel,
    "xgb": XGBoostModel,
    "xgboost": XGBoostModel,
    "lr": LogisticRegressionModel,
    "logistic_regression": LogisticRegressionModel,
}


def create_model(model_type: str, **kwargs) -> "BaseModel":
    """
    模型工厂：按名称创建模型实例。

    Args:
        model_type: "rf" / "xgb" / "lr" (支持全名和缩写)
        **kwargs: 传递给模型构造函数的额外参数

    Returns:
        BaseModel 实例
    """
    model_type = model_type.lower().strip()
    model_cls = MODEL_REGISTRY.get(model_type)
    if model_cls is None:
        raise ValueError(
            f"未知模型类型: '{model_type}'。支持的类型: {list(MODEL_REGISTRY.keys())}"
        )
    return model_cls(**kwargs)


def train_all_models(X_train, y_train, X_val, y_val, **kwargs) -> dict:
    """
    使用默认参数训练全部 3 个模型。

    Returns:
        dict: {"ModelName": model_instance, ...}
    """
    models = {}
    for mtype in ["rf", "xgb", "lr"]:
        print(f"    训练 {mtype.upper()} ...")
        m = create_model(mtype, **kwargs)
        m.fit(X_train, y_train, X_val, y_val)
        models[m.name] = m
        print(f"      训练耗时: {m.training_time:.2f}s")
    return models
