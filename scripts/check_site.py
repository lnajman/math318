"""Check local references, closed reveals, and the student-site boundary."""
from __future__ import annotations

from pathlib import Path
import re
import hashlib
import json
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "_site"
EXPECTED = {"index.html", "resources.html", "pilot/index.html", "pilot/companion.html",
            "pilot/lab.html", "pilot/practice.html", "pilot/ai-review.html",
            "resampling/index.html", "resampling/cross-validation.html", "resampling/bootstrap.html",
            "resampling/pre-validation.html", "resampling/permutation.html",
            "resampling/labs.html", "resampling/practice.html",
            "model-selection/index.html", "model-selection/subset-selection.html", "model-selection/criteria.html", "model-selection/ridge.html", "model-selection/lasso.html", "model-selection/dimension-reduction.html", "model-selection/labs.html", "model-selection/practice.html",
            "nonlinearity/index.html", "nonlinearity/polynomials.html", "nonlinearity/steps-bases.html", "nonlinearity/splines.html", "nonlinearity/smoothing-splines.html", "nonlinearity/local-regression.html", "nonlinearity/additive-models.html", "nonlinearity/labs.html", "nonlinearity/practice.html", "lecture-slides.html", "slides/chapter5.html", "slides/chapter6.html", "slides/chapter7.html"}


# The configured render list is the explicit content-page allowlist.
import yaml
EXPECTED={str(Path(p).with_suffix('.html')) for p in yaml.safe_load((ROOT/'_quarto.yml').read_text())['project']['render']}

def main():
    assert SITE.is_dir(), "Run quarto render first."
    slide_manifest = json.loads((ROOT / "slides/coverage.json").read_text())
    approved_pdfs = {f"downloads/chapter{deck['chapter']}-slides.pdf" for deck in slide_manifest}
    syllabus = json.loads((ROOT / "content/official-syllabus.json").read_text())
    approved_pdfs.update({syllabus["public_file"], syllabus["current_file"]})
    # Quarto ships Reveal's presenter console as a runtime HTML asset.
    # Keep the content-page allowlist strict without counting that asset as a lesson.
    runtime_html = {"site_libs/revealjs/plugin/notes/speaker-view.html"}
    html_files = {str(p.relative_to(SITE)): p for p in SITE.rglob("*.html")}
    pages = {name: path for name, path in html_files.items() if name not in runtime_html}
    assert set(pages) == EXPECTED, f"Unexpected/missing pages: {set(pages) ^ EXPECTED}"
    failures, references, reveals = [], 0, 0
    for relative, path in pages.items():
        text = path.read_text()
        soup = BeautifulSoup(text, "html.parser")
        assert soup.title and (soup.select_one("main") or (relative.startswith("slides/chapter") and soup.select_one(".reveal .slides"))), relative
        assert not re.search(r"/Users/|/var/folders/|CourseEvaluationSubmission|instructor-guide", text), relative
        assert not re.search(r"\{\{<|TODO|FIXME", text), relative
        assert len([tag for tag in soup.find_all(id=True) if tag["id"] == "degree-slider"]) <= 1
        for details in soup.find_all("details"):
            reveals += 1
            assert not details.has_attr("open"), f"Reveal open by default: {relative}"
        for tag in soup.find_all(["a", "img", "script", "link"]):
            href = tag.get("href") if tag.name in ("a", "link") else tag.get("src")
            if not href:
                continue
            parts = urlsplit(href)
            if parts.scheme or parts.netloc:
                continue
            local = unquote(parts.path)
            target = path if not local else (SITE / local.lstrip("/")) if local.startswith("/") else (path.parent / local)
            target = target.resolve()
            if not target.is_relative_to(SITE.resolve()):
                failures.append(f"Escapes site: {relative} -> {href}")
                continue
            if target.is_dir():
                target = target / "index.html"
            references += 1
            if not target.exists():
                failures.append(f"Missing: {relative} -> {href}")
            elif parts.fragment and target.suffix == ".html":
                target_soup = soup if target == path.resolve() else BeautifulSoup(target.read_text(), "html.parser")
                fragment=unquote(parts.fragment)
                if target.parent.name == "slides" and target.name.startswith("chapter") and fragment.startswith("/"):
                    fragment=fragment.lstrip("/")
                    if fragment.isdigit():
                        continue
                if not target_soup.find(id=fragment):
                    failures.append(f"Missing anchor: {relative} -> {href}")
        for image in soup.select("main img"):
            assert image.has_attr("alt"), f"Missing alt text: {relative}"

    blocked_suffixes = {".docx", ".xlsx", ".pdf", ".qmd", ".md", ".zip", ".pyc"}
    for path in SITE.rglob("*"):
        if not path.is_file():
            continue
        relative = str(path.relative_to(SITE))
        assert not set(path.relative_to(SITE).parts) & {"instructor", "scripts", ".venv", ".git"}, relative
        approved_pdf = relative in approved_pdfs
        assert path.suffix not in blocked_suffixes or approved_pdf, f"Unexpected source/private file: {relative}"
        if path.suffix in {".html", ".js", ".json", ".csv", ".ipynb", ".py"}:
            text = path.read_text(errors="replace")
            assert not re.search(r"CourseEvaluationSubmission|/Users/[^/\s]+/|/var/folders/[^/\s]+/", text), relative
    # The tracked source manifest makes this check reproducible without local
    # instructor notes or keys in a fresh checkout.
    coverage = json.loads((ROOT / "scripts/resampling-coverage.json").read_text())
    assert [row["id"] for row in coverage] == [f"R{i:02}" for i in range(1, 14)]
    for row in coverage:
        assert row["destinations"], row["id"]
        for url in row["destinations"]:
            parts = urlsplit(url)
            destination = SITE / parts.path
            assert destination.exists(), (row["id"], url)
            if parts.fragment:
                assert BeautifulSoup(destination.read_text(), "html.parser").find(id=parts.fragment), (row["id"], url)
    model_coverage = json.loads((ROOT / "scripts/model-selection-coverage.json").read_text())
    assert [row["id"] for row in model_coverage] == [f"M{i:02}" for i in range(1, 13)]
    assert set(page for row in model_coverage for page in row["source_pdf_physical_pages"]) == set(range(1,60))
    for row in model_coverage:
        assert row["math_items"] and row["destinations"], row["id"]
        for url in row["destinations"]:
            parts = urlsplit(url)
            destination = SITE / parts.path
            assert destination.exists(), (row["id"], url)
            assert BeautifulSoup(destination.read_text(), "html.parser").find(id=parts.fragment), (row["id"], url)
    nonlinear_coverage=json.loads((ROOT/"scripts/nonlinearity-coverage.json").read_text())
    assert [row["id"] for row in nonlinear_coverage]==[f"N{i:02}" for i in range(1,14)]
    assert set(page for row in nonlinear_coverage for page in row["source_pdf_physical_pages"])==set(range(1,49))
    for row in nonlinear_coverage:
        assert row["destinations"] and row["math_items"] and row["source_lab_sections"]
        for url in row["destinations"]:
            parts=urlsplit(url);destination=SITE/parts.path
            assert destination.exists(),(row["id"],url)
            assert BeautifulSoup(destination.read_text(),"html.parser").find(id=parts.fragment),(row["id"],url)
    for deck in slide_manifest:
        soup=BeautifulSoup((SITE/f"slides/chapter{deck['chapter']}.html").read_text(),"html.parser")
        assert len(soup.select('.reveal .slides > section'))==deck['slide_count']
        assert set(page for slide in deck['slides'] for page in slide['source_pdf_pages'])==set(range(1,deck['source_pdf_physical_pages']+1))
        for slide in deck['slides']:
            assert soup.find(id=slide['id']),(deck['chapter'],slide['id'])
        pdf=ROOT/f"downloads/chapter{deck['chapter']}-slides.pdf"
        assert pdf.is_file() and (SITE/pdf.relative_to(ROOT)).is_file()
        assert pdf.read_bytes()==(SITE/pdf.relative_to(ROOT)).read_bytes()
    # Downloads must match the just-built sources, including all executed notebooks.
    for folder, pattern in [("notebooks", "*.ipynb"), ("code", "*.py")]:
        for source in (ROOT / folder).glob(pattern):
            published = SITE / folder / source.name
            assert published.exists(), published
            assert hashlib.sha256(source.read_bytes()).digest() == hashlib.sha256(published.read_bytes()).digest(), source
    assert not failures, "\n".join(failures)
    assert reveals > 0
    print(f"PASS: {len(pages)} student pages; {references} local references and anchors; {reveals} closed reveals.")
    print("PASS: student build excludes instructor files, source archives, formal assessments, and host paths.")
    print("PASS: all R01–R13, M01–M12, and N01–N13 destinations exist; downloadable code and notebooks match the current source artifacts.")


if __name__ == "__main__":
    main()

