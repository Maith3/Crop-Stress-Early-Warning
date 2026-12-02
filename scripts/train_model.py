"""CLI entry point for PyTorch multimodal model training and ablation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.trainer import run_training_and_ablation

if __name__ == "__main__":
    run_training_and_ablation()
