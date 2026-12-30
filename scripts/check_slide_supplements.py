"""Verify the small calculations and provenance added from question-response decks."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import lstsq
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    # Original instructor RSS example; solve independently using LAPACK.
    design = np.column_stack([np.ones(3), [1, 2, 3]])
    response = np.array([1., 2., 2.5])
    coefficients = lstsq(design, response, lapack_driver="gelsy")[0]
    assert_allclose(coefficients, [1 / 3, 3 / 4])
    assert_allclose(np.square(response - design @ coefficients).sum(), 1 / 24)
    assert_allclose(design.T @ (response - design @ coefficients), 0, atol=1e-14)

    # Distinct units change the PCA geometry. Normalization alone does not.
    rng = np.random.default_rng(318061)
    data = rng.normal(size=(80, 3)) @ np.array([[1., .7, 0], [0, 1, .4], [0, 0, 1]])
    data *= [1., 10., 100.]
    centered = data - data.mean(axis=0)
    covariance = centered.T @ centered / 79
    population_normalization = centered.T @ centered / 80
    values, vectors = np.linalg.eigh(covariance)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    assert_allclose(values[::-1], singular ** 2 / 79)
    assert_allclose(abs(vectors[:, ::-1].T @ vt.T), np.eye(3), atol=1e-13)
    assert_allclose(covariance, 80 / 79 * population_normalization)
    standardized = centered / np.sqrt(np.diag(covariance))
    correlation = standardized.T @ standardized / 79
    assert_allclose(correlation, np.corrcoef(data, rowvar=False))
    assert_allclose(np.diag(correlation), 1)
    assert_allclose(np.var(centered @ vectors, axis=0, ddof=1), values)

    # Outcome-only sampling shifts logits by one constant. Verify prevalence
    # and sampling-rate versions of the correction against Bayes' rule.
    linear_predictor = -.8 + 1.2 * np.linspace(-2, 2, 101)
    risk = expit(linear_predictor)
    c0, c1 = .1, .8
    sampled_risk = c1 * risk / (c1 * risk + c0 * (1 - risk))
    shift = np.log(c1 / c0)
    assert_allclose(logit(sampled_risk), linear_predictor + shift)
    prevalence = risk.mean()
    sampled_prevalence = c1 * prevalence / (c1 * prevalence + c0 * (1 - prevalence))
    assert_allclose(logit(sampled_prevalence) - logit(prevalence), shift)
    corrected = expit(logit(sampled_risk) + logit(prevalence) - logit(sampled_prevalence))
    assert_allclose(corrected, risk)
    assert np.array_equal(np.argsort(risk), np.argsort(sampled_risk))

    manifest = json.loads((ROOT / "slides/coverage.json").read_text())
    sources = {source["id"] for deck in manifest for slide in deck["slides"] for source in slide["supplements"]}
    assert sources == {"rss", "pca", "prevalidation", "case-control", "concepts7-9", "discussion", "kernels"}
    svm = next(deck for deck in manifest if deck["chapter"] == 9)
    supplement_pages = {
        source_id: {page for slide in svm["slides"] for source in slide["supplements"]
                    if source["id"] == source_id for page in source["source_pdf_pages"]}
        for source_id in ("kernels", "concepts7-9")
    }
    assert supplement_pages["kernels"] == set(range(1, 12))
    assert supplement_pages["concepts7-9"] == set(range(19, 29))
    unsupervised = next(deck for deck in manifest if deck["chapter"] == 12)
    pca_pages = {page for slide in unsupervised["slides"] for source in slide["supplements"]
                 if source["id"] == "pca" for page in source["source_pdf_pages"]}
    assert pca_pages == set(range(2, 29))
    report = {"original_rss_example": True, "pca_eigen_svd_and_scaling": True,
              "case_control_bayes_and_correction": True, "supplement_sources": sorted(sources),
              "slides_with_supplement_sources": sum(bool(slide["supplements"]) for deck in manifest for slide in deck["slides"])}
    (ROOT / "instructor/slide-supplement-checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print("PASS: original RSS example, PCA eigensystem/scaling, case–control correction, and seven-source provenance.")


if __name__ == "__main__":
    main()
