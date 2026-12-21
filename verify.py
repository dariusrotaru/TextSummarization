"""Run the self-contained notebook in a new kernel and leave its work locally."""
import json, time, sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from src.notebook import build
root = Path(__file__).resolve().parent
book = nbformat.read(build(), as_version=4)
nbformat.validate(book)
def trace(cell, cell_index, **kwargs):
    print(time.asctime(), cell_index, cell.source[:55], flush=True)
client = NotebookClient(book, timeout=3600, kernel_name="python3",
                        resources={"metadata":{"path":str(root/"notebooks")}},
                        on_cell_start=trace)
try:
    client.execute()
finally:
    nbformat.write(book, root/"results"/"executed.ipynb")
print("ALL CELLS EXECUTED", flush=True)
