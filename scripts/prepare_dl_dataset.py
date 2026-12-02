"""CLI entry point for preparing deep-learning dataset tensors."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.dataset import prepare_deep_learning_dataset

if __name__ == "__main__":
    prepare_deep_learning_dataset()
