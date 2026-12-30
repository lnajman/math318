"""Extract intact exhibits from the instructor-supplied chapter PDFs.

Run with --source-dir pointing to the original Slides folder, or use the private
instructor/figure-source-paths.json configuration. No PDF is copied to the site.
"""
from __future__ import annotations
import argparse
from base64 import b64encode
import hashlib
import json
from pathlib import Path
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
# Initial rectangles in the 1440 x 1080 review coordinate system. White margins
# are trimmed within these rectangles; axes, legends, and uncertainty survive.
EXHIBITS = [
    (5, 9, 'auto-validation', [165, 530, 1255, 965]),
    (5, 18, 'auto-cv', [75, 200, 1390, 990]),
    (5, 19, 'cv-known-target', [70, 210, 1390, 990]),
    (6, 19, 'credit-criteria', [60, 200, 1400, 990]),
    (6, 25, 'credit-validation', [60, 200, 1400, 990]),
    (6, 30, 'credit-ridge-paths', [100, 250, 1320, 880]),
    (6, 36, 'credit-lasso-paths', [70, 230, 1370, 880]),
    (6, 44, 'credit-ridge-tuning', [80, 235, 1320, 710]),
    (6, 55, 'credit-pcr', [65, 190, 1380, 795]),
    (7, 5, 'wage-polynomial', [110, 385, 1325, 1030]),
    (7, 13, 'wage-steps', [90, 370, 1350, 1020]),
    (7, 26, 'wage-natural', [65, 250, 1380, 1010]),
    (7, 28, 'wage-equal-df', [140, 525, 885, 1070]),
    (7, 40, 'wage-smoothing', [50, 180, 1390, 1010]),
    (7, 42, 'wage-gam', [115, 450, 1330, 990]),
    (7, 48, 'wage-logistic-gam', [110, 360, 1330, 905]),
]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir',type=Path)
    parser.add_argument('--chapters',type=int,nargs='+',help='Regenerate only these chapters, preserving other manifest entries')
    args=parser.parse_args()
    if args.source_dir:
        names={1:'Intro-statisticalLearning.pdf',2:'Ch2_Statistical_Learning.pdf',3:'Ch3_Linear_Regression.pdf',4:'Ch4_Classification.pdf',5:'Ch5_Resampling_Methods.pdf',6:'Ch6_Model_Selection.pdf',7:'Ch7_Moving_Beyond_Linearity.pdf',8:'Ch8_Tree_Based_Methods.pdf',9:'Ch9_Support_Vector_Machines.pdf',12:'Ch12_Unsupervised_Learning.pdf',13:'Ch13_Multiple_Testing.pdf'}
        sources={ch:args.source_dir/name for ch,name in names.items()}
    else:
        config=json.loads((ROOT/'instructor/figure-source-paths.json').read_text())
        sources={int(ch):Path(p) for ch,p in config.items()}
    out=ROOT/'assets/slides/source';out.mkdir(parents=True,exist_ok=True)
    review=ROOT/'tmp/figure-revision/source-crops';review.mkdir(parents=True,exist_ok=True)
    if args.chapters:sources={ch:p for ch,p in sources.items() if ch in args.chapters}
    docs={ch:pymupdf.open(p) for ch,p in sources.items()}
    hashes={ch:hashlib.sha256(p.read_bytes()).hexdigest() for ch,p in sources.items()}
    jobs=EXHIBITS.copy()
    raster_exhibits=set()
    for extra in sorted((ROOT/'scripts').glob('*-source-figures.json')):
        for record in json.loads(extra.read_text()):
            jobs.append((record['chapter'],record['page'],record['id'],record['box']))
            if record.get('raster'):
                raster_exhibits.add(record['id'])
    jobs=[job for job in jobs if job[0] in sources]
    existing=json.loads((out/'manifest.json').read_text()) if (out/'manifest.json').exists() else []
    replacing={job[2] for job in jobs};manifest=[r for r in existing if r['id'] not in replacing]
    for chapter,number,name,box in jobs:
        page=docs[chapter][number-1];sx=page.rect.width/1440;sy=page.rect.height/1080
        clip=pymupdf.Rect(box[0]*sx,box[1]*sy,box[2]*sx,box[3]*sy)
        pix=page.get_pixmap(matrix=pymupdf.Matrix(5,5),clip=clip,alpha=False)
        pixels=np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,3)
        rows,cols=np.where(np.min(pixels,axis=2)<251)
        assert len(rows)>100,(chapter,number,'empty crop')
        # Conservative padding protects strokes and characters at every edge.
        pad=4.0
        tight=pymupdf.Rect(clip.x0+cols.min()/5-pad,clip.y0+rows.min()/5-pad,
                           clip.x0+(cols.max()+1)/5+pad,clip.y0+(rows.max()+1)/5+pad)
        if chapter<=4 or chapter>=8: tight &= clip
        tight &= page.rect
        target=pymupdf.open();frame=target.new_page(width=tight.width,height=tight.height)
        frame.show_pdf_page(frame.rect,docs[chapter],number-1,clip=tight)
        review_image=frame.get_pixmap(matrix=pymupdf.Matrix(1800/frame.rect.width,1800/frame.rect.width),alpha=False)
        if name in raster_exhibits:
            # Flatten color-space conversions from the original embedded bitmaps.
            # Keep the same SVG container and physical crop as the other exhibits.
            encoded=b64encode(review_image.tobytes('png')).decode('ascii')
            width,height=frame.rect.width,frame.rect.height
            svg=(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                 f'viewBox="0 0 {width} {height}"><image width="{width}" height="{height}" '
                 f'href="data:image/png;base64,{encoded}"/></svg>')
            method='Original raster exhibit rendered in RGB; no data or curves regenerated'
        else:
            svg=frame.get_svg_image(text_as_path=True)
            method='Vector excerpt of supplied exhibit; no data or curves regenerated'
        assert '/Users/' not in svg and 'CourseEvaluationSubmission' not in svg
        destination=out/(name+'.svg');destination.write_text(svg)
        review_image.save(review/(name+'.png'))
        manifest.append({'id':name,'chapter':chapter,'physical_pdf_page':number,
                         'source_file':sources[chapter].name,'source_sha256':hashes[chapter],
                         'crop_points':list(tight),'svg':f'assets/slides/source/{name}.svg',
                         'svg_sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),
                         'method':method})
        target.close()
    manifest.sort(key=lambda r:(r['chapter'],r['physical_pdf_page'],r['id']))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Extracted {len(jobs)} original exhibits; {len(manifest)} total. Original PDFs unchanged.')

if __name__=='__main__':main()
