"""Proje kökü ve standart dizin yolları (tek doğruluk kaynağı)."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
SPLITS_DIR = DATA_DIR / "splits"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DEFAULT_CONFIG = CONFIGS_DIR / "default.yaml"


def ensure_dirs(*paths: Path) -> None:
    """Verilen dizinleri (varsa dokunmadan) oluşturur."""
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)
