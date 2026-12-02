"""CLI entry point for multimodal dataset integration."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.integration.integrate_multimodal import integrate_multimodal_dataset

if __name__ == "__main__":
    integrate_multimodal_dataset()
