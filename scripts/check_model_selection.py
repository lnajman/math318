"""Independent calculations and information-use checks for Chapter 6."""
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
from scipy.linalg import lstsq
from scipy.stats import norm
from sklearn.linear_model import Lasso, Ridge, LinearRegression
from sklearn.preprocessing import StandardScaler
from build_materials import ROOT, source_cells
from build_model_selection import ACTIVITIES

def main():
    runs, scaler_sizes = {}, {}
    old_cwd = Path.cwd()
    for stem, slug in ACTIVITIES:
        source = ROOT / "code" / f"{stem}.py"
        nb = nbformat.read(ROOT / "notebooks" / f"{slug}.ipynb", as_version=4)
        nbformat.validate(nb)
        assert [(c.cell_type, c.source) for c in nb.cells] == [(c.cell_type, c.source) for c in source_cells(source)]
        assert all(c.execution_count is not None for c in nb.cells if c.cell_type == "code")
        assert not [o for c in nb.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"]
        assert not any(x in json.dumps(nb) for x in ["/Users/", "/var/folders/", "FutureWarning", "ConvergenceWarning"])
        sizes, original_fit = [], StandardScaler.fit
        def recording_fit(self, X, y=None, **kwargs):
            sizes.append(len(X))
            return original_fit(self, X, y, **kwargs)
        with tempfile.TemporaryDirectory(prefix="math318-ch6-check-") as folder:
            try:
                os.chdir(folder)
                with contextlib.redirect_stdout(io.StringIO()), patch.object(StandardScaler, "fit", recording_fit):
                    runs[slug] = runpy.run_path(str(source))
            finally:
                os.chdir(old_cwd)
            generated = Path(folder) / "outputs" / slug
            for published in (ROOT / "data/model-selection" / slug).glob("*.csv"):
                pd.testing.assert_frame_equal(pd.read_csv(generated / published.name), pd.read_csv(published),
                                               check_exact=False, rtol=1e-9, atol=1e-12)
            assert json.loads((generated / "summary.json").read_text()) == json.loads(
                (ROOT / "data/model-selection" / slug / "summary.json").read_text())
        scaler_sizes[slug] = sizes

    s = runs["subset-selection"]
    X, y, paths = s["X_dev"], s["y_dev"], s["paths"]
    assert len(s["all_fits"]) == 2**X.shape[1] == 128
    # LAPACK's independent least-squares driver verifies every exact candidate.
    independent = {}
    for columns, fit in s["all_fits"].items():
        A = np.column_stack([np.ones(len(y)), X[:, columns]])
        beta = lstsq(A, y, lapack_driver="gelsy")[0]
        independent[columns] = np.sum((y - A @ beta)**2)
        assert np.isclose(independent[columns], fit["rss"])
    for k in range(8):
        assert np.isclose(paths["best"][k]["rss"], min(v for c, v in independent.items() if len(c) == k))
    for k in range(7):
        current = set(paths["forward"][k]["columns"])
        assert current < set(paths["forward"][k+1]["columns"])
        assert np.isclose(paths["forward"][k+1]["rss"], min(v for c,v in independent.items() if len(c)==k+1 and current.issubset(c)))
        larger = set(paths["backward"][k+1]["columns"])
        assert set(paths["backward"][k]["columns"]) < larger
        assert np.isclose(paths["backward"][k]["rss"], min(v for c,v in independent.items() if len(c)==k and set(c).issubset(larger)))
    assert any(not set(paths["best"][k]["columns"]).issubset(paths["best"][k+1]["columns"]) for k in range(7))
    n, sigma2, tss = len(y), s["sigma2"], np.sum((y-y.mean())**2)
    for row in s["criteria_table"].itertuples():
        fitted = s["predict_subset"](paths["best"][row.k], X)
        ll_common = norm.logpdf(y, fitted, np.sqrt(sigma2)).sum()
        ll_profile = norm.logpdf(y, fitted, np.sqrt(row.rss/n)).sum()
        assert np.isclose(-2*ll_common+2*row.d-n*np.log(2*np.pi*sigma2), row.aic_common_variance)
        assert np.isclose(-2*ll_profile+2*(row.d+1)-n*(1+np.log(2*np.pi)), row.aic_profiled)
        assert np.isclose(row.cp, row.aic_common_variance*sigma2/n)
        assert np.isclose(row.adjusted_r2, 1-(row.rss/(n-row.k-1))/(tss/(n-1)))
    # Rebuild every path independently inside folds, then perturb one omitted
    # response: its own predictor choice and prediction must stay unchanged.
    for fold, (train, valid) in enumerate(s["folds"], 1):
        local, _ = s["subset_paths"](X[train], y[train])
        changed = y.copy(); changed[valid[0]] += 10000
        alternate, _ = s["subset_paths"](X[train], changed[train])
        for method in paths:
            for k in range(8):
                pred = s["predict_subset"](local[method][k], X[valid])
                np.testing.assert_allclose(pred, s["oof"][method][valid,k])
                np.testing.assert_allclose(pred, s["predict_subset"](alternate[method][k], X[valid]))
    for method in paths:
        table = s["cv_table"].query("method == @method")
        best = table.sort_values(["cv_mse", "k"]).iloc[0]
        expected = int(table[table.cv_mse <= best.cv_mse+best.heuristic_se].k.min())
        assert expected == int(s["one_se_table"].query("method == @method").one_se_k.iloc[0])

    r = runs["regularization-methods"]
    X, y = r["X_dev"], r["y_dev"]
    Z = StandardScaler().fit_transform(X); yc = y-y.mean()
    for method in ["Ridge", "Lasso"]:
        for lam in [.01, 2., 100., 10000.]:
            fitted = r["fit_penalty"](method, lam, X, y)
            b = fitted[-1].coef_
            gradient = 2*Z.T@(yc-Z@b)
            if method == "Ridge":
                expected = np.linalg.solve(Z.T@Z+lam*np.eye(X.shape[1]), Z.T@yc)
                np.testing.assert_allclose(b, expected, atol=1e-9)
                np.testing.assert_allclose(gradient, 2*lam*b, atol=1e-8)
            else:
                active = np.abs(b)>1e-8
                np.testing.assert_allclose(gradient[active], lam*np.sign(b[active]), atol=5e-5)
                assert np.all(np.abs(gradient[~active]) <= lam+5e-5)
                # An independent small coordinate-descent solution for this objective.
                separate = np.zeros(X.shape[1])
                for iteration in range(30000):
                    before = separate.copy()
                    for j in range(X.shape[1]):
                        partial = yc-Z@separate+Z[:,j]*separate[j]
                        rho = Z[:,j]@partial
                        separate[j] = np.sign(rho)*max(abs(rho)-lam/2,0)/(Z[:,j]@Z[:,j])
                    if np.max(abs(separate-before)) < 1e-11: break
                np.testing.assert_allclose(b, separate, atol=1e-7)
                assert fitted[-1].alpha == lam/(2*len(y))
        for lam in r["lambdas"][[0, 21, -1]]:
            independent_oof = np.empty(len(y))
            for train, valid in r["folds"]:
                means, scales = X[train].mean(axis=0), X[train].std(axis=0)
                train_z, valid_z = (X[train]-means)/scales, (X[valid]-means)/scales
                if method == "Ridge":
                    beta = np.linalg.solve(train_z.T@train_z+lam*np.eye(X.shape[1]),
                                           train_z.T@(y[train]-y[train].mean()))
                    prediction = y[train].mean()+valid_z@beta
                else:
                    model = Lasso(alpha=lam/(2*len(train)),tol=1e-10,max_iter=100000).fit(train_z,y[train])
                    prediction = model.predict(valid_z)
                independent_oof[valid] = prediction
            row = r["cv_table"].query("method==@method and lambda_math==@lam").iloc[0]
            assert np.isclose(np.mean((y-independent_oof)**2),row.cv_mse,rtol=1e-7,atol=1e-8)
        table = r["cv_table"].query("method == @method").sort_values("lambda_math")
        assert np.all(np.diff(table.l2_norm if method=="Ridge" else table.l1_norm) <= 1e-7)
    np.testing.assert_allclose(r["final_model"].predict(X), r["original_intercept"]+X@r["original_coef"])
    A, center = r["geometry_a"], r["geometry_ols"]
    assert np.isclose(np.linalg.norm(r["geometry_ridge_point"]),1)
    np.testing.assert_allclose(A@(center-r["geometry_ridge_point"]), r["geometry_lambda"]*r["geometry_ridge_point"])
    contact = r["geometry_lasso_point"]
    gradient = 2*A@(center-contact)
    assert np.isclose(np.linalg.norm(contact,1),1) and abs(gradient[1]) <= gradient[0]
    for scenario in ["dense", "sparse"]:
        row_table = r["risk_table"].query("scenario==@scenario")
        assert row_table.mean_relative_norm.between(0,1+1e-8).all()
        targets = r["response_draws"][scenario]
        ols_slopes = LinearRegression().fit(r["Z"], targets).coef_
        for lam in r["risk_lambdas"]:
            slopes = Ridge(alpha=lam,solver="svd").fit(r["Z"],targets).coef_
            expected_ratio = np.mean(np.linalg.norm(slopes,axis=1)/np.linalg.norm(ols_slopes,axis=1))
            actual_ratio = row_table.query('method=="Ridge" and lambda_math==@lam').mean_relative_norm.iloc[0]
            assert np.isclose(expected_ratio,actual_ratio)
        for method, pred in r["risk_predictions"][scenario].items():
            for j in range(len(r["risk_lambdas"])):
                error = np.mean((pred[:,j]-r["risk_truth"][scenario])**2)
                row = r["risk_table"].query("scenario==@scenario and method==@method").iloc[j]
                assert np.isclose(error, row.squared_bias+row.variance)
                assert np.isclose(row.simulation_mse, error+1)
        # Fast warm lasso path versus individually fitted models; PCR full M
        # versus least squares on the same response draws and fixed designs.
        for j in [0,6,12]:
            target = r["response_draws"][scenario][:,0]
            model = Lasso(alpha=r["risk_lambdas"][j]/100, tol=1e-10,max_iter=100000).fit(r["Z"], target)
            np.testing.assert_allclose(model.predict(r["Z0"]), r["risk_predictions"][scenario]["Lasso"][0,j], atol=2e-5)
        target = r["response_draws"][scenario]
        ols_prediction = LinearRegression().fit(r["risk_X"], target).predict(r["risk_new_X"]).T
        expected = np.mean((ols_prediction-r["risk_truth"][scenario])**2)+1
        actual = r["pcr_risk_table"].query("scenario==@scenario and components==45").simulation_mse.iloc[0]
        assert np.isclose(expected, actual)

    c = runs["component-regression"]
    X, y = c["X_dev"], c["y_dev"]
    Z = StandardScaler().fit_transform(X); yc = y-y.mean()
    # Covariance eigenvectors independently reproduce each PCR projection.
    values, vectors = np.linalg.eigh(Z.T@Z)
    vectors = vectors[:,::-1]
    for m in range(1,7):
        scores = Z@vectors[:,:m]
        theta = np.linalg.solve(scores.T@scores, scores.T@yc)
        pcr = c["fit_components"]("PCR",m,X,y)
        np.testing.assert_allclose(pcr.predict(X), y.mean()+scores@theta, atol=1e-8)
        beta, intercept, W, P = c["manual_pls"](Z,y,m)
        pls = c["fit_components"]("PLS",m,X,y)
        np.testing.assert_allclose(pls.predict(X).ravel(),intercept+Z@beta,atol=1e-8)
        assert np.isclose(abs(W[:,0]@(Z.T@yc/np.linalg.norm(Z.T@yc))),1)
    for method in ["PCR", "PLS"]:
        # Independently recompute all CV scores and verify omitted-label isolation.
        for m in range(1,7):
            oof = np.empty(len(y))
            for train, valid in c["folds"]:
                fitted = c["fit_components"](method,m,X[train],y[train])
                oof[valid] = fitted.predict(X[valid]).ravel()
                altered = y.copy(); altered[valid[0]] += 1000
                alternate = c["fit_components"](method,m,X[train],altered[train])
                np.testing.assert_allclose(fitted.predict(X[valid]), alternate.predict(X[valid]))
            row = c["cv_table"].query("method==@method and components==@m").iloc[0]
            assert np.isclose(np.mean((y-oof)**2),row.cv_mse)
    assert c["summary"]["example_pc1_x_variance"]>.9
    assert c["summary"]["example_pc2_response_r2"]>.9
    # Row-count instrumentation covers actual activity execution, including
    # fold-specific transforms. No scaler is fitted on the reserved 40 rows.
    assert set(scaler_sizes["regularization-methods"]) == {50,96,120}
    assert set(scaler_sizes["component-regression"]) == {96,120}
    for run in runs.values():
        assert len(set(run["dev_id"]) & set(run["test_id"])) == 0
    evidence = {"activities":3,"executed_notebooks_match":True,"fresh_csv_and_summary_match":True,
        "all_128_subsets_independently_verified":True,"gaussian_criteria_verified":True,
        "fold_search_and_one_se_verified":True,"ridge_closed_form_and_lasso_kkt":True,
        "independent_lasso_coordinate_descent":True,"geometry_contacts_verified":True,
        "bias_variance_decomposition_and_pcr_ols":True,"fast_path_matches_separate_fits":True,
        "pcr_eigenprojection_and_pls_deflation":True,"fold_scaling_and_omitted_labels":True,
        "scaler_fit_counts":{slug:{str(n):sizes.count(n) for n in sorted(set(sizes))} for slug,sizes in scaler_sizes.items()}}
    (ROOT/"instructor/model-selection-checks.json").write_text(json.dumps(evidence,indent=2)+"\n")
    print("PASS: three fresh scripts and executed notebooks match all public outputs.")
    print("PASS: exact/greedy search, Gaussian criteria, fold rebuilding, and one-SE rule.")
    print("PASS: ridge closed form; lasso KKT/independent solver; geometry; fast paths; bias–variance; full PCR=OLS.")
    print("PASS: eigenvector PCR and manual PLS; fold-specific scaling and omitted-label isolation.")

if __name__ == "__main__": main()
