"""CLI entry point for Exploratory Data Analysis."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.visualization.plots import run_eda_pipeline

if __name__ == "__main__":
    run_eda_pipeline()
