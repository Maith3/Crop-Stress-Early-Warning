"""CLI entry point for model evaluation and Captum interpretation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.evaluate import run_evaluation_and_interpretation

if __name__ == "__main__":
    run_evaluation_and_interpretation()
