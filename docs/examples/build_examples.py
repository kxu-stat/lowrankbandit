"""Run the example notebooks and store their outputs and thumbnails (run by hand after changing an example).

    python build_examples.py                 # all notebooks in this folder, about ten minutes
    python build_examples.py ad_platform     # one notebook

Each notebook is executed in place, so that the site shows its real output, and its first figure is saved as
../assets/examples/NAME.png for the gallery.  Needs jupyter (nbconvert, ipykernel) and matplotlib.
"""
import base64
import glob
import os
import subprocess
import sys

import nbformat

here = os.path.dirname(os.path.abspath(__file__))
names = sys.argv[1:] or sorted(os.path.basename(f)[:-6] for f in glob.glob(os.path.join(here, "*.ipynb")))
os.makedirs(os.path.join(here, "..", "assets", "examples"), exist_ok=True)

for name in names:
    path = os.path.join(here, name + ".ipynb")
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    "--ExecutePreprocessor.timeout=1800", path], check=True)
    notebook = nbformat.read(path, as_version=4)
    for cell in notebook.cells:
        cell.metadata.pop("execution", None)                # the times of the run are not part of the example
    nbformat.write(notebook, path)
    figures = [out["data"]["image/png"] for cell in notebook.cells if cell.cell_type == "code"
               for out in cell.outputs if "image/png" in out.get("data", {})]
    with open(os.path.join(here, "..", "assets", "examples", name + ".png"), "wb") as f:
        f.write(base64.b64decode(figures[0]))
    print(name, "executed;", len(figures), "figures")
