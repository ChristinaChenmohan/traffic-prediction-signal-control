"""Build the cell-based preprocessing notebook; optionally execute locally."""

import argparse
import json
import os
from pathlib import Path
import sys

import nbformat

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "group_a/notebooks/preprocessing/01_asof_preprocessing.py"


def make_notebook(source=SOURCE):
    cells, lines, kind = [], [], None

    def flush():
        if kind is None:
            return
        content = "".join(lines).strip()
        if kind == "markdown":
            content = "\n".join(line[2:] if line.startswith("# ") else line[1:] if line == "#" else line for line in content.splitlines())
            cells.append(nbformat.v4.new_markdown_cell(content))
        else:
            cells.append(nbformat.v4.new_code_cell(content))

    for line in source.read_text(encoding="utf-8").splitlines(keepends=True):
        if line.startswith("# %%"):
            flush()
            lines = []
            kind = "markdown" if "[markdown]" in line else "code"
        else:
            lines.append(line)
    flush()
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec = {"display_name": "Traffic preprocessing (.venv-preprocessing)", "language": "python", "name": "traffic-preprocessing"}
    notebook.metadata.language_info = {"name": "python", "version": sys.version.split()[0]}
    return notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--export-cells", action="store_true", help="Also export a Markdown copy of the notebook cells")
    parser.add_argument("--source", type=Path, default=SOURCE, help="A # %% Python source within notebooks/")
    args = parser.parse_args()
    source = args.source.resolve()
    allowed = [ROOT / "group_a/notebooks", ROOT / "experiment/notebooks"]
    if source.suffix != ".py" or not any(source.is_relative_to(folder.resolve()) for folder in allowed):
        raise ValueError("Notebook source must be a Python file within notebooks/ or experiment/notebooks/")
    target = source.with_suffix(".ipynb")
    notebook = make_notebook(source)
    if args.execute:
        from nbclient import NotebookClient

        environment = ROOT / ".venv-preprocessing"
        share = environment / "share/jupyter"
        kernel = share / "kernels/traffic-preprocessing"
        kernel.mkdir(parents=True, exist_ok=True)
        (kernel / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Traffic preprocessing (.venv-preprocessing)", "language": "python",
        }, indent=2), encoding="utf-8")
        os.environ["JUPYTER_PATH"] = str(share) + (os.pathsep + os.environ["JUPYTER_PATH"] if os.environ.get("JUPYTER_PATH") else "")
        os.environ["JUPYTER_RUNTIME_DIR"] = str(environment / "jupyter_runtime")
        os.environ["IPYTHONDIR"] = str(environment / "ipython")
        # Keep subprocess execution and runtime files local to this project.
        print("Starting local notebook kernel...", flush=True)
        NotebookClient(
            notebook, timeout=120, startup_timeout=30, kernel_name="traffic-preprocessing",
            resources={"metadata": {"path": str(ROOT)}},
            on_cell_start=lambda cell, cell_index: print(f"Running cell {cell_index + 1}/{len(notebook.cells)}", flush=True),
        ).execute()
    nbformat.validate(notebook)
    nbformat.write(notebook, target)
    if args.export_cells:
        blocks = [cell.source if cell.cell_type == "markdown" else "```python\n" + cell.source + "\n```" for cell in notebook.cells]
        (source.parent / (source.stem + "_cells.md")).write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    print(f"Notebook saved; code cells: {sum(c.cell_type == 'code' for c in notebook.cells)}; executed: {args.execute}")


if __name__ == "__main__":
    main()
