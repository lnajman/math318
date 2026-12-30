"""Numerical, notebook, and information-boundary checks for the pilot."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import tempfile
from unittest.mock import patch

os.environ.setdefault("MPLBACKEND", "Agg")
import nbformat
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error as original_mse
from sklearn.model_selection import cross_val_score as original_cv
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_materials import ROOT, source_cells


def main():
    notebook = nbformat.read(ROOT / "notebooks/resampling-lab.ipynb", as_version=4)
    nbformat.validate(notebook)
    expected = source_cells()
    assert [(c.cell_type, c.source) for c in notebook.cells] == [(c.cell_type, c.source) for c in expected]
    code_cells = [c for c in notebook.cells if c.cell_type == "code"]
    assert all(c.execution_count is not None for c in code_cells)
    assert all(out.output_type != "error" for c in code_cells for out in c.outputs)
    serialized = json.dumps(notebook)
    assert "/Users/" not in serialized and "/var/folders/" not in serialized

    cv_inputs, test_evaluations = [], []
    def tracked_cv(estimator, x, y, **kwargs):
        cv_inputs.append((np.array(x), np.array(y)))
        return original_cv(estimator, x, y, **kwargs)
    def tracked_mse(y_true, y_pred, **kwargs):
        if len(y_true) == 40:
            test_evaluations.append(np.array(y_true))
        return original_mse(y_true, y_pred, **kwargs)

    original_cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="math318-check-") as folder:
        try:
            os.chdir(folder)
            with patch("sklearn.model_selection.cross_val_score", tracked_cv), \
                 patch("sklearn.metrics.mean_squared_error", tracked_mse), \
                 contextlib.redirect_stdout(io.StringIO()):
                run = runpy.run_path(str(ROOT / "code/resampling_lab.py"))
        finally:
            os.chdir(original_cwd)
        summary = json.loads((Path(folder) / "outputs/summary.json").read_text())
        actual = pd.read_csv(Path(folder) / "outputs/cv-results.csv")
        published = pd.read_csv(ROOT / "data/cv-results.csv")
        pd.testing.assert_frame_equal(actual, published, check_exact=False, rtol=1e-10)
        pd.testing.assert_frame_equal(pd.read_csv(Path(folder) / "outputs/synthetic-observations.csv"),
                                      pd.read_csv(ROOT / "data/synthetic-observations.csv"),
                                      check_exact=False, rtol=1e-10)

    assert len(cv_inputs) == 13  # Twelve candidate degrees plus the baseline.
    assert all(np.array_equal(x, run["X_dev"]) and np.array_equal(y, run["y_dev"])
               for x, y in cv_inputs)
    assert len(test_evaluations) == 1 and np.array_equal(test_evaluations[0], run["y_test"])
    assert len(set(run["fit_id"]) & set(run["valid_id"])) == 0
    assert len(run["fit_id"]) == 90 and len(run["valid_id"]) == 30

    # Independent calculation: raw Vandermonde designs and NumPy least squares,
    # without scikit-learn preprocessing, regression, scoring, or CV helpers.
    manual = []
    for degree in range(1, 13):
        design = np.vander(run["X_dev"][:, 0], N=degree + 1, increasing=True)
        predictions = np.full(120, np.nan)
        for train, valid in run["folds"]:
            coef = np.linalg.lstsq(design[train], run["y_dev"][train], rcond=None)[0]
            predictions[valid] = design[valid] @ coef
        assert np.isfinite(predictions).all()
        manual.append(np.mean((run["y_dev"] - predictions) ** 2))
    np.testing.assert_allclose(manual, actual.cv_mse, rtol=1e-7, atol=1e-9)
    chosen = int(np.argmin(manual)) + 1
    assert chosen == summary["selected_degree"]
    assert np.all(np.diff(actual.training_mse) < 1e-8)

    expected_private = json.loads((ROOT / "instructor/reference-summary.json").read_text())
    for key in ("selected_degree", "selected_cv_mse", "baseline_cv_mse", "test_mse"):
        assert np.isclose(summary[key], expected_private[key], rtol=1e-10)
    data_js = (ROOT / "assets/explorer-data.js").read_text()
    assert "test_mse" not in data_js and "y_test" not in data_js
    explorer = json.loads(data_js.split("window.MATH318_EXPERIMENT = ", 1)[1].rstrip(";\n"))
    np.testing.assert_allclose(explorer["x"], run["X_dev"][:, 0])
    np.testing.assert_allclose(explorer["y"], run["y_dev"])
    for model in explorer["models"]:
        row = actual.loc[actual.degree == model["degree"]].iloc[0]
        assert np.isclose(model["cv_mse"], row.cv_mse)
        grid = np.array(explorer["grid"]).reshape(-1, 1)
        np.testing.assert_allclose(model["predictions"], run["fitted_candidates"][model["degree"]].predict(grid))

    with contextlib.redirect_stdout(io.StringIO()):
        audit = runpy.run_path(str(ROOT / "code/ai_review.py"))
    repaired = make_pipeline(SelectKBest(score_func=f_regression, k=15),
                             StandardScaler(), Ridge(alpha=10))
    repaired_mse = float(-original_cv(repaired, audit["X"], audit["y"], cv=audit["folds"],
                                     scoring="neg_mean_squared_error", error_score="raise").mean())
    assert audit["claimed_mse"] < audit["baseline_mse"] < repaired_mse
    audit_record = {"flawed_cv_mse": float(audit["claimed_mse"]),
                    "baseline_cv_mse": float(audit["baseline_mse"]),
                    "repaired_cv_mse": repaired_mse}
    (ROOT / "instructor/audit-reference.json").write_text(json.dumps(audit_record, indent=2) + "\n")
    print("PASS: executed notebook matches source; fresh script matches published data.")
    print("PASS: manual NumPy CV agrees for all 12 degrees; every CV call uses development data.")
    print("PASS: one reserved-test MSE evaluation; explorer contains development evidence only.")
    print(f"PASS: AI audit MSE flawed={audit['claimed_mse']:.4f}, baseline={audit['baseline_mse']:.4f}, repaired={repaired_mse:.4f}.")


if __name__ == "__main__":
    main()

