"""Build the complete Chapter 7 unit from standalone percent-cell sources."""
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

ACTIVITIES = [("polynomial_steps", "polynomial-steps"),
              ("splines_local", "splines-local"),
              ("additive_models", "additive-models")]

def main():
    for folder in ["data/nonlinearity", "assets/nonlinearity", "notebooks", "_includes", "instructor"]:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    runs, summaries = {}, {}
    original_cwd = Path.cwd()
    for stem, slug in ACTIVITIES:
        source = ROOT / "code" / f"{stem}.py"
        with tempfile.TemporaryDirectory(prefix="math318-nonlinearity-") as folder:
            scratch = Path(folder)
            try:
                os.chdir(scratch)
                with contextlib.redirect_stdout(io.StringIO()):
                    run = runpy.run_path(str(source))
            finally:
                os.chdir(original_cwd)
            generated = scratch / "outputs" / slug
            destination = ROOT / "data/nonlinearity" / slug
            destination.mkdir(exist_ok=True)
            for item in generated.iterdir():
                if item.suffix in {".csv", ".json"}:
                    shutil.copy2(item, destination / item.name)
                elif item.suffix == ".svg":
                    shutil.copy2(item, ROOT / "assets/nonlinearity" / item.name)
            summaries[slug] = json.loads((generated / "summary.json").read_text())
        execute_notebook(source, slug, summaries[slug])
        runs[slug] = run
    poly=runs["polynomial-steps"]
    (ROOT/"_includes/nonlinear-polynomial-cv.qmd").write_text(markdown_table(poly["cv_table"],
        ["method","size","cv_mse"],["Family","Degree or bins","CV MSE"],["size"]))
    (ROOT/"_includes/nonlinear-polynomial-tests.qmd").write_text(markdown_table(poly["anova_table"].assign(p_display=lambda df: df.p_pairwise.map(lambda value:f"{value:.3g}")),
        ["education_adjusted","larger_degree","F_pairwise","p_display"],
        ["Education controlled?","Larger degree","Pairwise F","p-value"],["larger_degree"]))
    (ROOT/"_includes/nonlinear-bins.qmd").write_text(markdown_table(poly["bin_table"],
        ["bin","count","mean"],["Bin","Rows","Mean"],["bin","count"]))
    smooth=runs["splines-local"]
    (ROOT/"_includes/nonlinear-smoothing.qmd").write_text(markdown_table(
        smooth["smoothing_table"].iloc[::4].assign(lambda_label=lambda df: df["lambda"].map(lambda value: f"{value:.2e}")),["lambda_label","edf","loocv_mse","gcv"],
        ["Lambda","Effective df","Exact LOO MSE","GCV"]))
    (ROOT/"_includes/nonlinear-alternatives.qmd").write_text(markdown_table(smooth["cv_table"],
        ["method","interior_knots_or_span","cv_mse"],["Method","Interior knots / span","5-fold CV MSE"]))
    additive=runs["additive-models"]
    (ROOT/"_includes/nonlinear-additive-tests.qmd").write_text(markdown_table(additive["nested_table"].assign(p_display=lambda df: df.p.map(lambda value:f"{value:.3g}")),
        ["term","comparison","numerator_df","F","p_display"],["Term","Comparison","Added df","F","p-value"],["numerator_df"]))
    (ROOT/"_includes/nonlinear-event-cells.qmd").write_text(markdown_table(additive["separation_table"],
        ["education","n","events_original","events_separation_demo"],
        ["Level","Rows","Synthetic events","Separate separation example"],["education","n","events_original","events_separation_demo"]))
    for _, slug in ACTIVITIES:
        s = summaries[slug]
        (ROOT / f"_includes/nonlinear-{slug}-test.qmd").write_text(
            f"The frozen procedure gives reserved-test MSE **{s['test_mse']:.4f}** on {s['n_test']} observations. "
            "This is one finite test sample, not a guarantee or a further tuning criterion.\n")
    binary=summaries["additive-models"]
    (ROOT/"_includes/nonlinear-additive-binary-test.qmd").write_text(
        f"The frozen logistic procedure gives reserved-test log loss **{binary['test_log_loss']:.4f}**. "
        "This evaluates a different response/loss from Gaussian MSE.\n")
    (ROOT / "instructor/nonlinearity-reference.json").write_text(json.dumps(summaries, indent=2)+"\n")
    print("Built three Chapter 7 notebooks, figures, synthetic data, and reference sections.")

if __name__ == "__main__":
    main()
