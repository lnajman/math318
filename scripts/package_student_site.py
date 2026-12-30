"""Package only the rendered, checked student site and a short opening note."""
from pathlib import Path
import hashlib,json,zipfile
ROOT=Path(__file__).resolve().parents[1]
def main():
 site=ROOT/'_site';files=sorted(p for p in site.rglob('*') if p.is_file())
 coverage=json.loads((site/'slides/coverage.json').read_text())
 pdfs=[f"downloads/chapter{deck['chapter']}-slides.pdf" for deck in coverage]
 assert {p.relative_to(site).as_posix() for p in site.glob('downloads/chapter*-slides.pdf')}==set(pdfs)
 assert not any(set(p.relative_to(site).parts)&{'instructor','scripts','.venv','.git'} for p in files)
 counts=', '.join(str(deck['slide_count']) for deck in coverage)
 notebooks=len(list(site.glob('notebooks/*.ipynb')))
 chapters=', '.join(str(deck['chapter']) for deck in coverage)
 note=f'''MATH 318

Included chapters: {chapters}.

The math318 folder contains the student website, {len(pdfs)} redesigned lecture PDFs,
and the official syllabus as a webpage and an unchanged PDF download.
Chapter slide counts, including covers: {counts}.
The introduction is Chapter 1. The learning map supplies flexible teaching blocks,
objectives, activities, discussion prompts, and stopping/resumption links.

For search and presentation features, serve the math318 folder over HTTP.
Example: python -m http.server 8765 --directory math318 --bind 127.0.0.1
Then open http://127.0.0.1:8765/lecture-slides.html
Or start with http://127.0.0.1:8765/teaching-map.html
The official syllabus is at http://127.0.0.1:8765/syllabus.html
The 15-week teaching plan is at http://127.0.0.1:8765/weekly-plan.html

PDFs are in math318/downloads/. The {notebooks} executed notebooks, matching scripts,
and synthetic activity data are also linked from the site.
Instructor guides, answer keys, original lecture PDFs, and source archives are excluded.
'''
 destination=ROOT/'output/math318-student-site-with-slides.zip'
 with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
  z.writestr('START-HERE.txt',note)
  for p in files:z.write(p,'math318/'+p.relative_to(site).as_posix())
 with zipfile.ZipFile(destination) as z:
  assert z.testzip() is None
  assert set(z.namelist())=={'START-HERE.txt'}|{'math318/'+p.relative_to(site).as_posix() for p in files}
  for p in files:assert z.read('math318/'+p.relative_to(site).as_posix())==p.read_bytes()
 report={'file':str(destination.relative_to(ROOT)),'files':len(files)+1,'bytes':destination.stat().st_size,
         'sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),'contents_match_build':True,
         'instructor_keys_excluded':True,'redesigned_pdfs':pdfs,
         'official_syllabus':'downloads/math318-official-syllabus-ucc-oct-2026.pdf'}
 (ROOT/'instructor/student-site-archive.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
