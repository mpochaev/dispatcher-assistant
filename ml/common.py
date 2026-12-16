"""Общие настройки для обучения моделей: пути, seed, сохранение графиков."""
import os
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
MODELS = ROOT / "models"
FIGS = ROOT / "reports" / "figures"
TABLES = ROOT / "reports" / "tables"
for p in (MODELS, FIGS, TABLES):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42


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


def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIGS / f"{name}.png", dpi=150)
    plt.close()
    print(f"[рисунок] reports/figures/{name}.png")


def save_table(df, name):
    df.to_csv(TABLES / f"{name}.csv", encoding="utf-8-sig")
    print(f"[таблица] reports/tables/{name}.csv")
