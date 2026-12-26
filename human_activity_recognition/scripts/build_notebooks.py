"""Generate and execute the five notebooks.

The notebooks import the same functions as the scripts, so nothing is implemented twice.
Findings are written in scripts/notebook_text.py.

Usage:  python scripts/build_notebooks.py [01 02 ...]
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.notebook_text import NOTEBOOKS  # noqa: E402


def build(name: str) -> str:
    nb = nbformat.v4.new_notebook(metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    for kind, text in NOTEBOOKS[name]:
        cell = nbformat.v4.new_markdown_cell if kind == "md" else nbformat.v4.new_code_cell
        nb.cells.append(cell(text.strip()))
    NotebookClient(nb, timeout=600, resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    nbformat.validate(nb)
    nbformat.write(nb, ROOT / "notebooks" / f"{name}.ipynb")
    return f"{name}: {len(nb.cells)} cells executed"


if __name__ == "__main__":
    chosen = [n for n in NOTEBOOKS if len(sys.argv) == 1 or any(n.startswith(a) for a in sys.argv[1:])]
    with ThreadPoolExecutor(3) as pool:
        for line in pool.map(build, chosen):
            print(line, flush=True)
