"""Build Chapter 6 activities from standalone percent-cell sources."""
from __future__ import annotations
import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import tempfile
from build_resampling import ROOT, execute_notebook, markdown_table

ACTIVITIES = [("subset_selection", "subset-selection"),
              ("regularization_methods", "regularization-methods"),
              ("component_regression", "component-regression")]

def main():
    for folder in ["data/model-selection", "assets/model-selection", "notebooks", "_includes", "instructor"]:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    runs, summaries = {}, {}
    original_cwd = Path.cwd()
    for stem, slug in ACTIVITIES:
        source = ROOT / "code" / f"{stem}.py"
        with tempfile.TemporaryDirectory(prefix="math318-models-") as folder:
            scratch = Path(folder)
            try:
                os.chdir(scratch)
                with contextlib.redirect_stdout(io.StringIO()):
                    run = runpy.run_path(str(source))
            finally:
                os.chdir(original_cwd)
            generated = scratch / "outputs" / slug
            destination = ROOT / "data/model-selection" / slug
            destination.mkdir(exist_ok=True)
            for item in generated.iterdir():
                if item.suffix in {".csv", ".json"}:
                    shutil.copy2(item, destination / item.name)
                elif item.suffix == ".svg":
                    shutil.copy2(item, ROOT / "assets/model-selection" / item.name)
            summaries[slug] = json.loads((generated / "summary.json").read_text())
        execute_notebook(source, slug, summaries[slug])
        runs[slug] = run
    subset = runs["subset-selection"]
    (ROOT / "_includes/model-criteria.qmd").write_text(markdown_table(subset["criteria_table"],
        ["k", "rss", "cp", "bic_error_scale", "adjusted_r2"],
        ["k", "RSS", "Cp (error scale)", "BIC (slide scale)", "Adjusted R²"], ["k"]))
    (ROOT / "_includes/model-one-se.qmd").write_text(markdown_table(subset["one_se_table"],
        ["method", "minimum_k", "one_se_k", "threshold"],
        ["Search", "Minimum-CV k", "One-SE k", "MSE threshold"], ["minimum_k", "one_se_k"]))
    regular = runs["regularization-methods"]
    (ROOT / "_includes/model-penalties.qmd").write_text(markdown_table(
        regular["cv_table"].loc[regular["cv_table"].groupby("method").cv_mse.idxmin()],
        ["method", "lambda_math", "software_alpha_full_fit", "cv_mse", "active_at_1e_8"],
        ["Method", "λ in RSS objective", "Software α (n=120)", "CV MSE", "Active slopes"], ["active_at_1e_8"]))
    comp = runs["component-regression"]
    (ROOT / "_includes/model-components.qmd").write_text(markdown_table(comp["cv_table"],
        ["method", "components", "cv_mse", "training_mse"],
        ["Method", "M", "CV MSE", "Training MSE"], ["components"]))
    (ROOT / "_includes/model-low-variance.qmd").write_text(markdown_table(comp["example_table"],
        ["component", "x_variance_fraction", "squared_correlation_with_y"],
        ["Component", "Fraction of X variance", "Squared correlation with y"], ["component"]))
    for _, slug in ACTIVITIES:
        s = summaries[slug]
        (ROOT / f"_includes/model-{slug}-test.qmd").write_text(
            f"The frozen procedure gives reserved-test MSE **{s['test_mse']:.4f}** on {s['n_test']} observations. "
            "This is one finite test sample, not a guarantee or a further tuning criterion.\n")
    (ROOT / "instructor/model-selection-reference.json").write_text(json.dumps(summaries, indent=2)+"\n")
    print("Built three Chapter 6 notebooks, figures, synthetic data, and reference sections.")

if __name__ == "__main__":
    main()
