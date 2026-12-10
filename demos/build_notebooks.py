"""Turn the demo scripts (``# %%`` cells) into Jupyter notebooks.

The ``.py`` files are the source: edit them, then rebuild the notebooks.

    python demos/build_notebooks.py              # write and execute every notebook
    python demos/build_notebooks.py --no-run     # write without executing (no outputs)
    python demos/build_notebooks.py 01 03        # only demos whose name starts with 01 or 03

Cell syntax (the "percent" format understood by VS Code, Spyder, PyCharm and jupytext):
``# %%`` starts a code cell and ``# %% [markdown]`` a markdown cell, whose lines
are written as comments (``# text``). Executing needs ``nbformat nbclient ipykernel``.
"""

from __future__ import annotations

import argparse
import glob
import os
import re

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = os.path.dirname(os.path.abspath(__file__))
MARK = re.compile(r"^# %%(.*)$")


def cells_from_script(text: str):
    """Split a percent-format script into (kind, source) pairs; the module docstring is dropped."""
    text = re.sub(r'\A"""(.*?)"""\n', "", text, flags=re.S)
    cells, kind, buf = [], None, []

    def flush():
        src = "\n".join(buf).strip("\n")
        if kind == "markdown":
            src = "\n".join(re.sub(r"^# ?", "", ln) for ln in src.splitlines())
        if src.strip():
            cells.append((kind, src))

    for line in text.splitlines():
        m = MARK.match(line)
        if m:
            if kind is not None:
                flush()
            kind, buf = ("markdown" if "[markdown]" in m.group(1) else "code"), []
        elif kind is not None:
            buf.append(line)
    if kind is not None:
        flush()
    return cells


def build(path: str, run: bool) -> str:
    with open(path) as f:
        cells = cells_from_script(f.read())
    nb = new_notebook(cells=[new_markdown_cell(s) if k == "markdown" else new_code_cell(s) for k, s in cells])
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    if run:
        from nbclient import NotebookClient

        NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": HERE}}).execute()
    out = path[:-3] + ".ipynb"
    nbformat.write(nb, out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("only", nargs="*", help="name prefixes to build")
    ap.add_argument("--no-run", action="store_true")
    args = ap.parse_args()
    for path in sorted(glob.glob(os.path.join(HERE, "[0-9][0-9]_*.py"))):
        name = os.path.basename(path)
        if args.only and not any(name.startswith(p) for p in args.only):
            continue
        print("building", name, "...", flush=True)
        print("  wrote", build(path, not args.no_run))


if __name__ == "__main__":
    main()
