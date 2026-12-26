"""Общие настройки для обучения моделей: пути, seed, сохранение графиков."""
import os
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, ScalarFormatter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
MODELS = ROOT / "models"
FIGS = ROOT / "reports" / "figures"
TABLES = ROOT / "reports" / "tables"
for p in (MODELS, FIGS, TABLES):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42
WIDTH = 6.5  # ширина рисунков в дюймах, равна ширине текста в отчёте
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "legend.fontsize": 8.5})


def set_seed(seed=SEED):
    """Фиксируем все генераторы случайных чисел, чтобы результаты повторялись."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def ru(x):
    """Число с десятичной запятой: 0.25 -> 0,25."""
    return f"{x:g}".replace(".", ",").replace("-", "\u2212")


def save_fig(name, legend=None, crop=False):
    """legend - общая легенда под рисунком, crop - обрезать пустые поля."""
    for ax in plt.gcf().axes:
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(FuncFormatter(lambda v, _: ru(v)))
    plt.tight_layout()
    plt.savefig(FIGS / f"{name}.png", dpi=250, bbox_extra_artists=[legend] if legend else None,
                bbox_inches="tight" if legend or crop else None)
    plt.close()
    print(f"[рисунок] reports/figures/{name}.png")


def save_table(df, name):
    df.to_csv(TABLES / f"{name}.csv", encoding="utf-8-sig")
    print(f"[таблица] reports/tables/{name}.csv")
