"""Run Activity L and build the matching executed notebook."""
import contextlib
import json
import os
import runpy
import shutil
import tempfile
from pathlib import Path

from build_resampling import ROOT, execute_notebook


def main():
    source = ROOT / "code/unsupervised_methods.py"
    slug = "unsupervised-methods"
    with tempfile.TemporaryDirectory(prefix="math318-unsupervised-") as directory:
        previous = Path.cwd()
        try:
            os.chdir(directory)
            with contextlib.redirect_stdout(None):
                runpy.run_path(str(source))
        finally:
            os.chdir(previous)
        results = Path(directory) / "outputs" / slug
        summary = json.loads((results / "summary.json").read_text())
        for entry in results.iterdir():
            folder = ROOT / ("assets" if entry.suffix == ".svg" else "data") / "unsupervised"
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(entry, folder / entry.name)
    execute_notebook(source, slug, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
