"""Build the complete resampling unit's three standalone activities."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import tempfile

os.environ.setdefault("MPLBACKEND", "Agg")
import nbformat
from nbclient import NotebookClient
import numpy as np

from build_materials import ROOT, source_cells

ACTIVITIES = [
    ("cv_methods", "cv-methods"),
    ("bootstrap_methods", "bootstrap-methods"),
    ("prevalidation_permutation", "prevalidation-permutation"),
]


def markdown_table(frame, columns, headings, integer_columns=()):
    lines = ["| " + " | ".join(headings) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for _, row in frame.iterrows():
        values = [str(int(row[c])) if c in integer_columns else f"{row[c]:.4f}" if isinstance(row[c], (float, np.floating)) else str(row[c]) for c in columns]
        lines.append("| " + " | ".join(values) + " |")
    return ('::: {.table-scroll tabindex="0" role="region" aria-label="Reference results"}\n\n'
            + "\n".join(lines) + "\n\n:::\n")


def execute_notebook(source, slug, expected):
    notebook = nbformat.v4.new_notebook(cells=source_cells(source), metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": ".".join(map(str, sys.version_info[:3]))},
        "math318": {"activity": slug, "source": source.name, "data": "synthetic"},
    })
    with tempfile.TemporaryDirectory(prefix="math318-notebook-") as folder:
        scratch = Path(folder)
        kernel = scratch / "jupyter/kernels/math318-resampling"
        kernel.mkdir(parents=True)
        (kernel / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "MATH 318 temporary build", "language": "python",
            "env": {"MPLBACKEND": "module://matplotlib_inline.backend_inline",
                    "IPYTHONDIR": str(scratch / "ipython"),
                    "JUPYTER_CONFIG_DIR": str(scratch / "jupyter-config")},
        }))
        previous_path = os.environ.get("JUPYTER_PATH")
        os.environ["JUPYTER_PATH"] = str(scratch / "jupyter") + (os.pathsep + previous_path if previous_path else "")
        try:
            NotebookClient(notebook, timeout=240, kernel_name="math318-resampling",
                resources={"metadata": {"path": str(scratch)}}, record_timing=False).execute()
        finally:
            if previous_path is None:
                os.environ.pop("JUPYTER_PATH", None)
            else:
                os.environ["JUPYTER_PATH"] = previous_path
        observed = json.loads((scratch / "outputs" / slug / "summary.json").read_text())
        assert observed.keys() == expected.keys()
        for key, value in expected.items():
            if isinstance(value, (int, float)):
                assert np.isclose(value, observed[key], rtol=1e-9, atol=1e-12), (slug, key)
            else:
                assert value == observed[key], (slug, key)
    notebook.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nbformat.validate(notebook)
    nbformat.write(notebook, ROOT / "notebooks" / f"{slug}.ipynb")
    print(f"Executed {slug}: {len(notebook.cells)} cells")


def main():
    for folder in ["data/resampling", "assets/resampling", "notebooks", "_includes", "instructor"]:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    runs, summaries = {}, {}
    original_cwd = Path.cwd()
    for stem, slug in ACTIVITIES:
        source = ROOT / "code" / f"{stem}.py"
        with tempfile.TemporaryDirectory(prefix="math318-resampling-") as folder:
            scratch = Path(folder)
            try:
                os.chdir(scratch)
                with contextlib.redirect_stdout(io.StringIO()):
                    run = runpy.run_path(str(source))
            finally:
                os.chdir(original_cwd)
            generated = scratch / "outputs" / slug
            destination = ROOT / "data/resampling" / slug
            destination.mkdir(exist_ok=True)
            for item in generated.iterdir():
                if item.suffix in {".csv", ".json"}:
                    shutil.copy2(item, destination / item.name)
                elif item.suffix == ".svg":
                    shutil.copy2(item, ROOT / "assets/resampling" / item.name)
            summaries[slug] = json.loads((generated / "summary.json").read_text())
        execute_notebook(source, slug, summaries[slug])
        runs[slug] = run

    cv = runs["cv-methods"]
    (ROOT / "_includes/resampling-cv.qmd").write_text(markdown_table(cv["cv_table"],
        ["degree", "training_mse", "cv5_mse", "cv10_mse", "loocv_mse"],
        ["Degree", "Training", "5-fold CV", "10-fold CV", "LOOCV"], ["degree"]) +
        f"\nMaximum absolute difference between explicit and shortcut LOO residuals: **{summaries['cv-methods']['loo_max_difference']:.2e}**.\n")
    (ROOT / "_includes/resampling-classification.qmd").write_text(markdown_table(cv["class_table"],
        ["fold", "validation_rows", "mistakes", "error_rate"],
        ["Fold", "Held-out rows", "Mistakes", "Error rate"], ["fold", "validation_rows", "mistakes"]) +
        f"\nPooled CV error: **{cv['classification_error']:.4f}**; majority-rule baseline: **{cv['baseline_error']:.4f}**.\n")
    boot = runs["bootstrap-methods"]
    (ROOT / "_includes/resampling-allocation.qmd").write_text(markdown_table(boot["alpha_table"],
        ["quantity", "value"], ["Quantity", "Value"]))
    (ROOT / "_includes/resampling-coefficients.qmd").write_text(markdown_table(boot["regression_table"],
        ["coefficient", "estimate", "classical_se", "bootstrap_se", "percentile_90_lower", "percentile_90_upper"],
        ["Coefficient", "Estimate", "Classical SE", "Bootstrap SE", "90% lower", "90% upper"]))
    s = summaries["bootstrap-methods"]
    (ROOT / "_includes/resampling-overlap.qmd").write_text(
        f"For 96 draws, the expected omitted fraction is **{s['expected_omitted_fraction']:.4f}**; the observed mean is **{s['observed_omitted_fraction']:.4f}**. "
        f"The mean resample-training MSE is **{s['training_mse_mean']:.4f}** and the mean omitted-row MSE is **{s['oob_mse_mean']:.4f}**. These are descriptive results for bootstrap-trained fits.\n")
    s = summaries["prevalidation-permutation"]
    (ROOT / "_includes/resampling-permutation.qmd").write_text(
        f"Observed absolute group mean difference: **{s['group_statistic']:.4f}**. "
        f"Of {s['group_permutations']:,} random permutations, **{s['group_exceedances']}** are at least as extreme; the adjusted Monte Carlo p-value is **{s['group_pvalue']:.4f}**.\n")
    (ROOT / "_includes/resampling-prevalidation.qmd").write_text(
        f"Reused-data MSE: **{s['reused_mse']:.4f}**; out-of-fold MSE: **{s['oof_mse']:.4f}**. "
        f"The optional global-null pipeline test uses {s['pipeline_permutations']} permutations and gives **p = {s['pipeline_pvalue']:.4f}**. "
        "This is not a test of added value conditional on clinical covariates.\n")
    (ROOT / "instructor/resampling-reference.json").write_text(json.dumps(summaries, indent=2) + "\n")
    print("Built 3 executed notebooks, 6 figures, data and generated reference sections.")


if __name__ == "__main__":
    main()

