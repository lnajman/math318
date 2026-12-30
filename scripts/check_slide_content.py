"""Check rendered math, source maps, and the prepared lecture PDFs.

Requires a completed Quarto render and check_slides.cjs --export-pdf.
Poppler's pdfinfo/pdftotext must be available on PATH.
"""
from __future__ import annotations

import json
import re
import subprocess
import unicodedata
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]


def normalized(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text).lower() if c.isalnum())


def main() -> None:
    manifest = json.loads((ROOT / "slides/coverage.json").read_text())
    results = []
    for deck in manifest:
        chapter = deck["chapter"]
        source = (ROOT / f"slides/chapter{chapter}.qmd").read_text()
        soup = BeautifulSoup((ROOT / f"_site/slides/chapter{chapter}.html").read_text(), "html.parser")
        assert "\\(" not in source and "\\)" not in source, chapter
        expected_inline = len(re.findall(r"(?<!\$)\$(?!\$)[^\n$]+(?<!\$)\$(?!\$)", source))
        assert len(soup.select(".math.inline")) == expected_inline, (chapter, "inline math")
        assert len(soup.select(".math.display")) == source.count("$$") // 2, (chapter, "display math")
        for slide in deck["slides"]:
            section = soup.find("section", id=slide["id"])
            assert section and section.select_one(".source-line") and section.select_one("aside.notes"), slide["id"]
        pdf = ROOT / f"downloads/chapter{chapter}-slides.pdf"
        info = subprocess.check_output(["pdfinfo", str(pdf)], text=True)
        count = int(re.search(r"^Pages:\s*(\d+)", info, re.M).group(1))
        assert count == deck["slide_count"], (chapter, "PDF count", count)
        text = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], text=True)
        pages = [p for p in text.split("\f") if p.strip()]
        assert len(pages) == count, (chapter, "empty PDF page")
        title = re.search(r"^title: (.+)$", source, re.M).group(1)
        titles = [title] + [slide["title"] for slide in deck["slides"]]
        for index, (expected, page) in enumerate(zip(titles, pages), 1):
            assert normalized(expected) in normalized(page), (chapter, index, expected)
        assert "/Users/" not in text and "CourseEvaluationSubmission" not in text
        assert text.count(f"Original Chapter {chapter}, PDF pp.") == count - 1, (chapter, "PDF source footers")
        assert pdf.read_bytes() == (ROOT / "_site" / pdf.relative_to(ROOT)).read_bytes()
        results.append({"chapter": chapter, "pdf_pages": count, "all_titles_present": True,
                        "nonempty_pages": len(pages), "inline_equations": expected_inline,
                        "display_equations": source.count("$$") // 2})
        print(f"PASS: Chapter {chapter}: {count} PDF pages, all titles/source notes, {expected_inline} inline equations.")
    (ROOT / "instructor").mkdir(exist_ok=True)
    (ROOT / "instructor/slide-pdf-checks.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
