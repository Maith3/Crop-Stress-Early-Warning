"""Execute all 9 project Jupyter notebooks in order and verify zero cell errors."""
from __future__ import annotations

from pathlib import Path
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main(only_prefixes: list[str] | None = None) -> None:
    notebooks = sorted((PROJECT_ROOT / "notebooks").rglob("*.ipynb"))
    if only_prefixes:
        notebooks = [p for p in notebooks if any(p.name.startswith(pref) for pref in only_prefixes)]
    ep = ExecutePreprocessor(timeout=600, kernel_name="python3")
    for nb_path in notebooks:
        print(f"Executing {nb_path.relative_to(PROJECT_ROOT)} ...")
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)
        ep.preprocess(nb, {"metadata": {"path": str(nb_path.parent)}})
        with open(nb_path, "w", encoding="utf-8") as f:
            nbformat.write(nb, f)
        print(f"  OK: {nb_path.name}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None, help="Optional notebook prefixes e.g. 07_ 08_ 09_")
    args = parser.parse_args()
    main(only_prefixes=args.only)
