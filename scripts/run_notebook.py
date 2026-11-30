"""Execute a notebook in place, saving outputs after every cell and logging progress.

usage: python scripts/run_notebook.py <notebook.ipynb>   (scripts/run_notebooks.py calls this for every notebook)
"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

path = Path(sys.argv[1]).resolve()
nb = nbformat.read(path, as_version=4)
code_cells = [i for i, c in enumerate(nb.cells) if c.cell_type == "code"]
start = time.time()


def stamp() -> str:
    m, s = divmod(int(time.time() - start), 60)
    return f"[{m:3d}m{s:02d}s]"


def text_of(cell) -> str:
    out = []
    for o in cell.get("outputs", []):
        if o.get("output_type") == "stream":
            out.append(o.get("text", ""))
        elif o.get("output_type") == "error":
            out.append(f"{o.get('ename')}: {o.get('evalue')}")
        elif "data" in o and "text/plain" in o["data"]:
            out.append(o["data"]["text/plain"])
    return "".join(out)


def on_cell_executed(cell, cell_index, execute_reply=None, **_):
    n = code_cells.index(cell_index) + 1 if cell_index in code_cells else "?"
    tail = text_of(cell).strip().splitlines()[-4:]
    print(f"{stamp()} cell {n}/{len(code_cells)} done", flush=True)
    for line in tail:
        print("      " + line[:200], flush=True)
    nbformat.write(nb, path)


# RUN_NB_CWD: run a COPY of a notebook stored elsewhere with the kernel in the repo's notebooks folder.
import os
kernel_cwd = os.environ.get("RUN_NB_CWD") or str(path.parent)
client = NotebookClient(nb, timeout=None, kernel_name="python3",
                        resources={"metadata": {"path": kernel_cwd}},
                        on_cell_executed=on_cell_executed)
print(f"{stamp()} running {path.name} ({len(code_cells)} code cells)", flush=True)
try:
    client.execute()
    print(f"{stamp()} FINISHED OK", flush=True)
    code = 0
except CellExecutionError as exc:
    print(f"{stamp()} STOPPED WITH ERROR:\n" + str(exc)[-3000:], flush=True)
    code = 1
finally:
    nbformat.write(nb, path)
sys.exit(code)
