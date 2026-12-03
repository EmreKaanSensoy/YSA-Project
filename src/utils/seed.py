"""Tekrarlanabilirlik: tohum sabitleme (B8 — seed 42/123/2026 ile 3 tekrar)."""
from __future__ import annotations

import os
import random


def set_seed(seed: int, deterministic: bool = True) -> None:
    """random / numpy / torch tohumlarını sabitler.

    Not: Bölme tohumu (configs/default.yaml -> split.seed = 42) bundan
    BAĞIMSIZDIR ve hiç değişmez; burada sabitlenen tohum yalnızca ağırlık
    başlatma ve mini-batch sıralamasını etkiler.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
