"""
工具函数：固定随机种子、计时器、目录创建。
"""
import os
import time
import random
import numpy as np
import warnings


def set_random_seed(seed: int = 42) -> None:
    """固定 Python / NumPy / sklearn 的随机种子，确保可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import sklearn
        sklearn.utils.check_random_state(seed)
    except ImportError:
        pass


class Timer:
    """上下文管理器，用于计时。"""
    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        self.elapsed = time.time() - self.start


def timer_decorator(func):
    """装饰器，打印函数执行耗时。"""
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        print(f"  [{func.__name__}] 耗时: {elapsed:.2f}s")
        return result
    return wrapper


def ensure_dir(dir_path: str) -> None:
    """确保目录存在，若不存在则创建。"""
    os.makedirs(dir_path, exist_ok=True)


def print_section(title: str) -> None:
    """打印分隔线 + 标题。"""
    width = 70
    print(f"\n{'=' * width}")
    print(f"  {title}")
    print(f"{'=' * width}")


def suppress_warnings() -> None:
    """抑制 sklearn 等库的冗余警告。"""
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)


def apply_publication_style(font_size: int = 7, axes_linewidth: float = 0.8) -> None:
    """
    Nature 风格全局 rcParams — 非等宽字体、可编辑 SVG、隐藏右侧/顶部脊线。
    在所有绘图模块中首次导入 matplotlib 后调用一次。
    """
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",          # 可编辑文本（非路径）
        "pdf.fonttype": 42,
        "font.size": font_size,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": axes_linewidth,
        "legend.frameon": False,
    })


# ═══════════════════════════════════════════════════════════════
# A4 Word 文档适配
# ═══════════════════════════════════════════════════════════════

A4_WIDTH = 7.2       # 图表宽度（inch），≈ A4 可用宽度 15cm
A4_DPI = 300         # 分辨率，印刷标准
A4_FONT_SIZE = 10    # 基础字号，Word 中可读
A4_LINE_WIDTH = 1.2  # 轴线宽


def apply_a4_style() -> None:
    """
    全局 A4 Word 文档适配样式——调用一次即可。
    等价于: apply_publication_style(font_size=10, axes_linewidth=1.2)
    所有图表 figsize 宽度应为 A4_WIDTH (7.2 inch)。
    """
    apply_publication_style(font_size=A4_FONT_SIZE, axes_linewidth=A4_LINE_WIDTH)


def a4_figsize(height: float, width: float = A4_WIDTH) -> tuple:
    """快捷返回 A4 适配的 figsize。"""
    return (width, height)


def save_pub(fig, base_path: str, dpi: int = A4_DPI) -> list:
    """
    Nature 风格导出：同时保存 SVG + PNG，关闭 figure。
    Args:
        fig: matplotlib Figure
        base_path: 不含扩展名的文件路径
        dpi: 光栅图 DPI
    Returns:
        list of saved file paths
    """
    import os
    import matplotlib.pyplot as plt
    os.makedirs(os.path.dirname(base_path), exist_ok=True)
    saved = []
    # SVG — 可编辑矢量
    svg_path = base_path + ".svg"
    fig.savefig(svg_path, bbox_inches="tight")
    saved.append(svg_path)
    # PNG — 预览
    png_path = base_path + ".png"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    saved.append(png_path)
    plt.close(fig)
    return saved
