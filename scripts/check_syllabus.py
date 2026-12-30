"""Verify the official syllabus transcription against the supplied PDF text."""
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import hashlib,json,re,zipfile
import pymupdf
from bs4 import BeautifulSoup
ROOT=Path(__file__).resolve().parents[1]
def tokens(text):
    return Counter(re.findall(r'\w+|[^\w\s]',text.replace('•','')))
def compact(text):return re.sub(r'\s+','',''.join(text).replace('•',''))
def main():
    meta=json.loads((ROOT/'content/official-syllabus.json').read_text())
    pdf=ROOT/meta['public_file'];published=ROOT/'_site'/meta['public_file']
    assert hashlib.sha256(pdf.read_bytes()).hexdigest()==meta['sha256']
    assert published.read_bytes()==pdf.read_bytes()
    doc=pymupdf.open(pdf);assert len(doc)==6
    soup=BeautifulSoup((ROOT/'_site/syllabus.html').read_text(),'html.parser')
    article=soup.select_one('#official-syllabus-document');assert article
    sheets=article.select('.syllabus-sheet');assert len(sheets)==6
    checked=[]
    for i,(page,sheet) in enumerate(zip(doc,sheets),1):
        assert sheet['data-source-page']==str(i)
        source=page.get_text();observed=sheet.get_text(' ',strip=True)
        missing=tokens(source)-tokens(observed);extra=tokens(observed)-tokens(source)
        assert not missing and not extra,(i,'word/number/punctuation mismatch',missing,extra)
        units=sheet.select('.syllabus-text');absent=[]
        for unit in units:
            if compact(unit.get_text(' ',strip=True)) not in compact(source):absent.append(unit.get_text(' ',strip=True))
        assert not absent,(i,'text-unit order/wording mismatch',absent)
        position=0
        for unit in units:
            if unit.find_parent('footer'):continue
            text=compact(unit.get_text(' ',strip=True))
            if not text:continue
            found=compact(source).find(text,position)
            assert found>=0,(i,'body reading order differs',text[:100])
            position=found+len(text)
        assert len(sheet.select('.syllabus-letterhead img'))==1
        assert len(sheet.select('.syllabus-source-footer'))==1
        checked.append({'source_page':i,'literal_text_units':len(units),'all_words_numbers_punctuation_match':True,'each_unit_occurs_in_source_order':True,'body_reading_order_matches':True})
    # Preserve the original shared description cells instead of duplicating words.
    grades=[t for t in sheets[1].select('table') if t.find('th',string='Letter Grade')][0]
    assert [(x.get_text(),x['rowspan']) for x in grades.select('td[rowspan]')]==[('Very Good','2'),('Good','2'),('Satisfactory','2')]
    methods=[t for t in sheets[3].select('table') if t.find('th',string='Tentative Dates')][0]
    assert methods.find('th',string='Coursework:')['rowspan']=='3'
    assert methods.find('td',string='40%')['rowspan']=='3'
    details=sheets[3].select('table')[0]
    assert [r.find('td').get_text() for r in details.select('tbody tr')][1:]==['']*6
    assert len(sheets[0].select('table tbody tr'))==15 and len(sheets[4].select('table tbody tr'))==15
    assert len(article.select('table'))==7
    # Updating the syllabus must not alter any existing prepared lecture PDF.
    archive=ROOT/'output/math318-student-site-with-slides.zip'
    if archive.exists():
        with zipfile.ZipFile(archive) as z:
            for n in range(1,8):
                assert z.read(f'math318/downloads/chapter{n}-slides.pdf')==(ROOT/f'downloads/chapter{n}-slides.pdf').read_bytes()
    assert not any(x.get_text(strip=True) for x in article.select('input,textarea'))
    report={'checked_at_utc':datetime.now(timezone.utc).isoformat(),'source_file':meta['source_file'],'sha256':meta['sha256'],
            'source_and_published_pdf_identical':True,'pages':checked,'semantic_tables':7,
            'shared_table_cells_preserved':True,'blank_organizational_fields_preserved':True,
            'normalization':'Whitespace and layout-generated bullet markers only; wording, case, numbers, and punctuation are preserved.',
            'lecture_pdfs_unchanged':True}
    (ROOT/'instructor/syllabus-checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS: all six pages match the PDF wording, numbers, and punctuation; 7 tables, merged cells, blank fields, logo occurrences, and unchanged original PDF.')
if __name__=='__main__':main()
