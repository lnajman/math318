"""Verify the original syllabus and the current course supplement."""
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

def restore_source_fields(sheet, source, page_number):
    """Restore only the declared updates for comparison with the original PDF."""
    originals = {}
    if page_number == 5:
        originals = {
            'week-15': 'Wrap up Unsupervised Learning | Group project presentation',
            'footer': 'UCC - Oct 2026',
        }
    elif page_number == 6:
        project = re.search(r'^Project[ \t]*\n(.+?)^Calculator Policy[ \t]*$', source, re.MULTILINE | re.DOTALL)
        assert project, 'Missing project paragraph in the original PDF'
        originals = {
            'project': project.group(1).strip(),
            'footer': 'UCC - Oct 2026',
        }
        updated = sheet.select_one('#syllabus-project + [data-supplement-update="project"]')
        assert updated
        for phrase in (
            'Up to five groups.',
            '25-minute oral presentation',
            'Six or more groups.',
            '35-minute individual written defense',
            '80% of the project mark',
            '20%, equivalent to 5% of the course grade',
        ):
            assert phrase in updated.get_text(' ', strip=True), phrase
    fields = sheet.select('[data-supplement-update]')
    labels = [field['data-supplement-update'] for field in fields]
    assert sorted(labels) == sorted(originals), (page_number, labels)
    for field in fields:
        field.string = originals[field['data-supplement-update']]
    return labels

def main():
    meta=json.loads((ROOT/'content/official-syllabus.json').read_text())
    for file_key, checksum_key in [('public_file', 'sha256'), ('current_file', 'current_sha256')]:
        pdf = ROOT / meta[file_key]
        published = ROOT / '_site' / meta[file_key]
        assert hashlib.sha256(pdf.read_bytes()).hexdigest() == meta[checksum_key]
        assert published.read_bytes() == pdf.read_bytes()
    doc = pymupdf.open(ROOT / meta['public_file'])
    current = pymupdf.open(ROOT / meta['current_file'])
    assert len(doc) == len(current) == 6
    soup=BeautifulSoup((ROOT/'_site/syllabus.html').read_text(),'html.parser')
    assert soup.select_one(f'a[href="{meta["current_file"]}"][download]')
    article=soup.select_one('#official-syllabus-document');assert article
    sheets=article.select('.syllabus-sheet');assert len(sheets)==6
    checked=[]
    for i,(page,sheet) in enumerate(zip(doc,sheets),1):
        assert sheet['data-source-page']==str(i)
        current_page = current[i - 1]
        assert tokens(current_page.get_text()) == tokens(sheet.get_text(' ', strip=True)), i
        if i <= 4:
            assert current_page.get_pixmap().samples == page.get_pixmap().samples, i
        source = page.get_text()
        updates = restore_source_fields(sheet, source, i)
        observed = sheet.get_text(' ', strip=True)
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
        checked.append({'source_page':i,'literal_text_units':len(units),'supplement_updates':updates,'all_other_words_numbers_punctuation_match':True,'each_original_unit_occurs_in_source_order':True,'body_reading_order_matches':True})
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
            'source_and_published_pdf_identical':True,'current_pdf_matches_website':True,'first_four_pdf_pages_visually_identical':True,'pages':checked,'semantic_tables':7,
            'shared_table_cells_preserved':True,'blank_organizational_fields_preserved':True,
            'normalization':'Whitespace and layout-generated bullet markers, with the declared course supplement updates on pages 5 and 6.',
            'lecture_pdfs_unchanged':True}
    report_path = ROOT / 'instructor/syllabus-checks.json'
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(json.dumps(report,indent=2)+'\n')
    print('PASS: the current PDF matches the website and the original PDF download is byte-identical.')
    print('PASS: pages 1–4 of the current PDF are visually intact; source wording is preserved outside the declared supplement updates.')
if __name__=='__main__':main()
