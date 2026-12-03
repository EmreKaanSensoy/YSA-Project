"""YAML yapılandırmasını yükleme ve noktalı anahtarla erişim."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .paths import DEFAULT_CONFIG, PROJECT_ROOT


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """configs/default.yaml (veya verilen yol) içeriğini sözlük olarak döndürür."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(cfg_path)
    return cfg


def get(cfg: dict[str, Any], dotted_key: str, default: Any = None) -> Any:
    """cfg'den 'train.early_stopping.patience' biçiminde değer okur."""
    node: Any = cfg
    for part in dotted_key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def resolve(path_like: str | Path) -> Path:
    """Yapılandırmadaki göreli yolu proje köküne göre çözer."""
    p = Path(path_like)
    return p if p.is_absolute() else PROJECT_ROOT / p
