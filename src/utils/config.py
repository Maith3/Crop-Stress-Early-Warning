"""Configuration loader utilities."""
from pathlib import Path
from typing import Any, Dict
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_yaml(rel_or_abs_path: str | Path) -> Dict[str, Any]:
    path = Path(rel_or_abs_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_all_configs() -> Dict[str, Dict[str, Any]]:
    return {
        "settings": load_yaml("config/settings.yaml"),
        "dataset": load_yaml("config/dataset_config.yaml"),
        "model": load_yaml("config/model_config.yaml"),
    }


def resolve_path(rel_or_abs_path: str | Path) -> Path:
    path = Path(rel_or_abs_path)
    return path if path.is_absolute() else PROJECT_ROOT / path
