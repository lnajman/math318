"""Independent numerical and information-use checks for the chapter activities."""
from __future__ import annotations

import contextlib
import io
from itertools import combinations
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
from scipy.stats import linregress, permutation_test
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from build_materials import ROOT, source_cells
from build_resampling import ACTIVITIES


def main():
    results, selection_sizes = {}, []
    original_fit = SelectKBest.fit
    def record_selection(self, X, y, **kwargs):
        selection_sizes.append(len(y))
        return original_fit(self, X, y, **kwargs)

    original_cwd = Path.cwd()
    for stem, slug in ACTIVITIES:
        source = ROOT / "code" / f"{stem}.py"
        notebook = nbformat.read(ROOT / "notebooks" / f"{slug}.ipynb", as_version=4)
        nbformat.validate(notebook)
        assert [(c.cell_type, c.source) for c in notebook.cells] == [(c.cell_type, c.source) for c in source_cells(source)]
        assert all(c.execution_count is not None for c in notebook.cells if c.cell_type == "code")
        assert not [out for c in notebook.cells if c.cell_type == "code" for out in c.outputs if out.output_type == "error"]
        serialized = json.dumps(notebook)
        assert "/Users/" not in serialized and "/var/folders/" not in serialized
        assert "FutureWarning" not in serialized
        with tempfile.TemporaryDirectory(prefix="math318-check-") as folder:
            try:
                os.chdir(folder)
                with contextlib.redirect_stdout(io.StringIO()), patch.object(SelectKBest, "fit", record_selection):
                    result = runpy.run_path(str(source))
            finally:
                os.chdir(original_cwd)
            observed_folder = Path(folder) / "outputs" / slug
            for published in (ROOT / "data/resampling" / slug).glob("*.csv"):
                observed = pd.read_csv(observed_folder / published.name)
                pd.testing.assert_frame_equal(observed, pd.read_csv(published), check_exact=False, rtol=1e-9, atol=1e-12)
            fresh = json.loads((observed_folder / "summary.json").read_text())
            published = json.loads((ROOT / "data/resampling" / slug / "summary.json").read_text())
            assert fresh.keys() == published.keys()
            for key in fresh:
                assert np.isclose(fresh[key], published[key], rtol=1e-9, atol=1e-12), (slug, key)
        results[slug] = result

    cv = results["cv-methods"]
    for degree in range(1, 6):
        estimator = make_pipeline(PolynomialFeatures(degree=degree, include_bias=False), LinearRegression())
        prediction = cross_val_predict(estimator, cv["X"].reshape(-1, 1), cv["y"], cv=LeaveOneOut())
        np.testing.assert_allclose(cv["y"] - prediction, cv["loo_shortcut"][degree], rtol=1e-8, atol=1e-9)
        assert np.isclose(cv["leverages"][degree].sum(), degree + 1)
    classification = cross_val_predict(cv["classifier"], cv["class_X"], cv["class_y"], cv=cv["class_folds"])
    np.testing.assert_array_equal(classification, cv["class_prediction"])
    assert cv["class_table"].mistakes.sum() == np.count_nonzero(classification != cv["class_y"])
    assert np.isclose(cv["weighted_error"], np.mean(classification != cv["class_y"]))

    boot = results["bootstrap-methods"]
    # Vectorized centered second moments independently reconstruct all paired
    # allocation bootstrap statistics produced by the np.cov-based loop.
    paired = boot["portfolio"][boot["portfolio_indices"]]
    centered = paired - paired.mean(axis=1, keepdims=True)
    va = np.sum(centered[:, :, 0]**2, axis=1)
    vb = np.sum(centered[:, :, 1]**2, axis=1)
    cab = np.sum(centered[:, :, 0] * centered[:, :, 1], axis=1)
    independent_alpha = (vb - cab) / (va + vb - 2 * cab)
    np.testing.assert_allclose(independent_alpha, boot["bootstrap_alpha"], rtol=1e-12, atol=1e-12)
    independent_se = np.sqrt(np.sum((independent_alpha - independent_alpha.mean())**2) / (len(independent_alpha) - 1))
    assert np.isclose(independent_se, boot["bootstrap_se"])
    ordered = np.sort(independent_alpha)
    percentiles = []
    for q in (0.05, 0.95):
        position = q * (len(ordered) - 1)
        low = int(np.floor(position))
        percentiles.append(ordered[low] + (position - low) * (ordered[low + 1] - ordered[low]))
    np.testing.assert_allclose(percentiles, boot["alpha_interval"], rtol=1e-12)
    ix = boot["regression_indices"]
    xb, yb = boot["reg_x"][ix], boot["reg_y"][ix]
    xc, yc = xb - xb.mean(axis=1, keepdims=True), yb - yb.mean(axis=1, keepdims=True)
    slope = np.sum(xc * yc, axis=1) / np.sum(xc**2, axis=1)
    intercept = yb.mean(axis=1) - slope * xb.mean(axis=1)
    np.testing.assert_allclose(np.column_stack([intercept, slope]), boot["bootstrap_beta"], rtol=1e-11, atol=1e-12)
    classical = linregress(boot["reg_x"], boot["reg_y"])
    np.testing.assert_allclose([classical.intercept_stderr, classical.stderr], boot["classical_se"], rtol=1e-11)
    for b in range(20):
        omitted = np.setdiff1d(np.arange(len(boot["reg_y"])), ix[b])
        assert len(omitted) == boot["overlap_table"].iloc[b].omitted_rows
        assert not set(omitted) & set(ix[b])
        predicted = intercept[b] + slope[b] * boot["reg_x"][omitted]
        assert np.isclose(np.mean((boot["reg_y"][omitted] - predicted)**2), boot["overlap_table"].iloc[b].oob_mse)

    perm = results["prevalidation-permutation"]
    assert selection_sizes.count(65) == 6 * (perm["B_PIPELINE"] + 1)
    assert selection_sizes.count(78) == 1  # One deliberately reused-data comparison.
    np.testing.assert_allclose(cross_val_predict(perm["score_pipeline"], perm["score_X"], perm["score_y"], cv=perm["score_folds"]), perm["oof_score"], rtol=1e-10)
    # Change a row's response: its own omitted-fold score must not change.
    changed = perm["score_y"].copy()
    changed[0] += 1000
    changed_scores = perm["prevalidated_scores"](perm["score_X"], changed, perm["score_folds"])
    assert np.isclose(changed_scores[0], perm["oof_score"][0], rtol=1e-12)
    for observed, values, key in [(perm["observed_difference"], perm["group_null"], "group_pvalue"),
                                  (perm["observed_association"], perm["pipeline_null"], "pipeline_pvalue")]:
        count = sum(float(value) >= observed - 1e-12 for value in values)
        assert np.isclose((count + 1) / (len(values) + 1), perm[key])
    assert perm["monte_carlo_pvalue"](5, [1, 2, 3, 4]) == (0, 0.2)

    # Check the absolute-statistic upper-tail convention against SciPy's exact
    # enumeration on a tiny example (no doubled tail or Monte Carlo adjustment).
    tiny = np.array([0., 1., 3., 5.])
    observed = perm["absolute_mean_difference"](tiny[:2], tiny[2:])
    exact_statistics = []
    for a in combinations(range(4), 2):
        a = np.array(a)
        b = np.setdiff1d(np.arange(4), a)
        exact_statistics.append(perm["absolute_mean_difference"](tiny[a], tiny[b]))
    exact_p = np.mean(np.array(exact_statistics) >= observed - 1e-12)
    scipy_result = permutation_test((tiny[:2], tiny[2:]), perm["absolute_mean_difference"],
                                   alternative="greater", n_resamples=np.inf, vectorized=False)
    assert np.isclose(exact_p, scipy_result.pvalue)
    report = {"activities": len(ACTIVITIES), "notebooks_match_and_execute": True,
        "fresh_outputs_match": True, "independent_loo": True, "classification_weighting": True,
        "independent_bootstrap_statistics": True, "out_of_bag_disjoint": True,
        "selection_fits_in_folds": len(selection_sizes), "own_label_omitted": True,
        "exact_permutation_convention": True}
    (ROOT / "instructor/resampling-checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print("PASS: all 3 notebooks match their sources; fresh scripts reproduce published tables and summaries.")
    print("PASS: independent LOOCV, classification weighting, bootstrap statistics/SE/intervals, and OOB checks.")
    print("PASS: 1,200 training-fold feature selections plus one explicit reused fit; each row's own label is omitted.")
    print("PASS: permutation counts, nonzero Monte Carlo convention, and independent exact enumeration.")


if __name__ == "__main__":
    main()

