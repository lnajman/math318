"""Regenerate the public experiment artifacts and execute the student notebook."""
from __future__ import annotations

import contextlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import nbformat
from nbclient import NotebookClient
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "code/resampling_lab.py"


def source_cells(source=SOURCE):
    """Parse only the explicit percent-cell delimiters in our source file."""
    chunks = re.split(r"^# %%(?: (\[markdown\]))?\s*$", source.read_text(), flags=re.M)
    assert not chunks[0].strip()
    cells = []
    for offset in range(1, len(chunks), 2):
        kind, body = chunks[offset], chunks[offset + 1].strip("\n")
        if kind:
            text = "\n".join(line[2:] if line.startswith("# ") else "" if line == "#" else line
                             for line in body.splitlines())
            cell = nbformat.v4.new_markdown_cell(text)
        else:
            cell = nbformat.v4.new_code_cell(body)
        cell["id"] = f"math318-{len(cells):02d}"
        cells.append(cell)
    return cells


def table(frame, columns):
    names = {"degree": "Degree", "training_mse": "Training MSE",
             "validation_mse": "Validation MSE", "cv_mse": "Five-fold CV MSE"}
    lines = ["| " + " | ".join(names[c] for c in columns) + " |",
             "| " + " | ".join("---:" for _ in columns) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(int(row[c])) if c == "degree" else f"{row[c]:.4f}"
                                        for c in columns) + " |")
    return "\n".join(lines) + "\n"


def main():
    for folder in ("assets", "data", "notebooks", "_includes", "instructor"):
        (ROOT / folder).mkdir(exist_ok=True)
    import runpy
    original_cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="math318-build-") as folder:
        run_folder = Path(folder)
        try:
            os.chdir(run_folder)
            with contextlib.redirect_stdout(io.StringIO()):
                result = runpy.run_path(str(SOURCE))
        finally:
            os.chdir(original_cwd)
        output = run_folder / "outputs"
        for name in ("synthetic-observations.csv", "holdout-results.csv", "cv-results.csv"):
            shutil.copy2(output / name, ROOT / "data" / name)
        shutil.copy2(output / "model-selection.svg", ROOT / "assets/model-selection.svg")
        summary = json.loads((output / "summary.json").read_text())
        (ROOT / "instructor/reference-summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    holdout, cv = result["holdout_results"], result["cv_results"]
    (ROOT / "_includes/holdout.qmd").write_text(table(holdout, ["degree", "training_mse", "validation_mse"]))
    (ROOT / "_includes/cv.qmd").write_text(table(cv[cv.degree.isin([1, 2, 3, 9, 12])], ["degree", "training_mse", "cv_mse"]))
    (ROOT / "_includes/final.qmd").write_text(
        f"Frozen degree: **{summary['selected_degree']}**. "
        f"Reserved-test MSE: **{summary['test_mse']:.4f}**, "
        f"from **{summary['n_test']} observations**.\n")

    grid = np.linspace(-1, 1, 240).reshape(-1, 1)
    data = {"x": result["X_dev"][:, 0].tolist(), "y": result["y_dev"].tolist(),
            "grid": grid[:, 0].tolist(), "models": []}
    for _, row in cv.iterrows():
        degree = int(row.degree)
        data["models"].append({"degree": degree, "training_mse": float(row.training_mse),
                               "cv_mse": float(row.cv_mse),
                               "predictions": result["fitted_candidates"][degree].predict(grid).tolist()})
    (ROOT / "assets/explorer-data.js").write_text(
        "// Generated from code/resampling_lab.py. Development evidence only.\n"
        "window.MATH318_EXPERIMENT = " + json.dumps(data, separators=(",", ":")) + ";\n")

    with plt.rc_context({"font.size": 11, "axes.edgecolor": "#b4c4ba",
                         "axes.labelcolor": "#435b5e", "xtick.color": "#435b5e",
                         "ytick.color": "#435b5e", "svg.hashsalt": "math318-hero"}):
        fig, ax = plt.subplots(figsize=(6.8, 4.1), facecolor="#f0f4ef")
        ax.set_facecolor("#f0f4ef")
        ax.plot(cv.degree, cv.training_mse, "o-", color="#00695c", linewidth=2.1,
                markersize=4.8, label="Training")
        ax.plot(cv.degree, cv.cv_mse, "s-", color="#a85b1a", linewidth=2.1,
                markersize=4.8, label="Cross-validation")
        ax.set(xlabel="Polynomial degree", ylabel="Mean squared error", xticks=[1, 2, 4, 6, 8, 10, 12],
               ylim=(0.15, 1.16))
        ax.grid(axis="y", color="#dbe3dc", linewidth=.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper right", fontsize=10)
        ax.annotate("Fit keeps improving", xy=(10, float(cv[cv.degree == 10].training_mse.iloc[0])),
                    xytext=(5.7, .66), color="#00695c", fontsize=10,
                    arrowprops={"arrowstyle": "-", "color": "#00695c"})
        fig.tight_layout(pad=1.2)
        fig.savefig(ROOT / "assets/hero-curve.svg", metadata={"Date": None})
        plt.close(fig)

    cells = source_cells()
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": ".".join(map(str, sys.version_info[:3]))},
    })
    # A fresh working directory and temporary kernel avoid hidden notebook state
    # and avoid adding a persistent kernel to the user's machine.
    with tempfile.TemporaryDirectory(prefix="math318-notebook-") as folder:
        scratch = Path(folder)
        kernels = scratch / "jupyter/kernels/math318-build"
        kernels.mkdir(parents=True)
        (kernels / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "MATH318 build", "language": "python",
            "env": {"MPLBACKEND": "module://matplotlib_inline.backend_inline",
                    "IPYTHONDIR": str(scratch / "ipython"),
                    "JUPYTER_CONFIG_DIR": str(scratch / "jupyter-config")},
        }))
        old_data = os.environ.get("JUPYTER_PATH")
        os.environ["JUPYTER_PATH"] = str(scratch / "jupyter") + (os.pathsep + old_data if old_data else "")
        try:
            client = NotebookClient(notebook, timeout=180, kernel_name="math318-build",
                                    resources={"metadata": {"path": str(scratch)}}, record_timing=False)
            client.execute()
        finally:
            if old_data is None:
                os.environ.pop("JUPYTER_PATH", None)
            else:
                os.environ["JUPYTER_PATH"] = old_data
        observed = json.loads((scratch / "outputs/summary.json").read_text())
        for field in ("selected_degree", "selected_cv_mse", "baseline_cv_mse", "test_mse"):
            assert np.isclose(summary[field], observed[field], rtol=1e-10), field
    # The downloadable notebook uses the ordinary kernel name, not the temporary one.
    notebook.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nbformat.validate(notebook)
    nbformat.write(notebook, ROOT / "notebooks/resampling-lab.ipynb")
    print(f"Built tables, 2 figures, explorer data and an executed notebook ({len(cells)} cells).")
    print(f"Degree {summary['selected_degree']} | CV {summary['selected_cv_mse']:.4f} | test {summary['test_mse']:.4f}")


if __name__ == "__main__":
    main()

