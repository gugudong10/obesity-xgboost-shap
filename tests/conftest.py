"""共享 fixtures：只加载一次数据，所有测试复用。"""
import sys
import os
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import set_random_seed, suppress_warnings
set_random_seed(42)
suppress_warnings()


@pytest.fixture(scope="session")
def df():
    """加载并清洗原始数据（整个 session 只执行一次）。"""
    from src.data_loader import load_data
    return load_data(
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "obesity_level.csv")
    )


@pytest.fixture(scope="session")
def prep(df):
    """预处理结果（只执行一次，所有模型测试复用）。"""
    from src.preprocessing import run_preprocessing_pipeline
    return run_preprocessing_pipeline(df)
