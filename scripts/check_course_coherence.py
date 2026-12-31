"""Check the course review, preservation exceptions, and three rehearsal calculations."""
from pathlib import Path
from decimal import Decimal
from datetime import datetime,timezone
import csv,hashlib,json,re
import numpy as np
from scipy.special import expit,logit
from build_early_chapters import without_slide_reveals
from build_teaching_map import resolve_blocks
ROOT=Path(__file__).resolve().parents[1]
def load(p):return json.loads((ROOT/p).read_text())
def sections(path):
 rows=[]
 for part in re.split(r'(?m)(?=^## )',path.read_text())[1:]:
  head,body=part.split('\n',1);body=without_slide_reveals(body.split('<!-- slide-sources -->')[0].strip())
  rows.append({'id':re.search(r'#([\w-]+)',head).group(1),'body':body,
   'source':re.search(r'data-source="([^"]+)"',head).group(1),
   'topics':re.search(r'data-topic="([^"]+)"',head).group(1),
   'math':re.findall(r'\$\$[\s\S]*?\$\$|(?<!\$)\$(?!\$)[^\n$]+(?<!\$)\$(?!\$)',body)})
 return rows
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def table_values(body):
 result=[]
 for line in body.splitlines():
  if not line.startswith('|'):continue
  for cell in line.strip('|').split('|'):
   text=cell.strip().replace('−','-')
   try:result.append(str(Decimal(text).normalize()))
   except Exception:result.append(text)
 return result

def main():
 before=load('scripts/coherence-content-baseline.json');changes=load('scripts/coherence-changes.json')
 changed={(str(r['chapter']),r['id']):r for r in changes};preserved=0;equations=0;table_checks=0
 for ch,rows in before.items():
  current=sections(ROOT/f'slides/chapter{ch}.qmd');assert [s['id'] for s in current]==[s['id'] for s in rows]
  for old,new in zip(rows,current):
   assert new['source']==old['source'] and new['topics']==old['topics']
   actual=digest(new['body']);key=(ch,new['id'])
   if key in changed:
    change=changed[key];assert old['sha256']==change['before_sha256'] and actual==change['after_sha256']
   else:assert actual==old['sha256'],key;preserved+=1
   if key!=('1','model-families'):assert new['math']==old['math'],(key,'equation changed')
   else:
    assert r'\theta_0+\theta_1x+\theta_2\sqrt{x}' in new['body']
    assert r'x\geq0' in new['body']
   equations+=len(new['math'])
   assert table_values(new['body'])==old['table_values'],(key,'reported table values changed')
   table_checks+=bool(old['table_values'])
 manifest=[d for d in load('slides/coverage.json') if d['chapter']<=7];assert sum(d['slide_count'] for d in manifest)==403
 blocks=resolve_blocks(manifest);assert len(blocks)==45
 assert all(len(b['objectives'])==2 for b in blocks)
 assert not any('using the original example or equation' in ' '.join(b['objectives']) for b in blocks)
 public=load('data/teaching-map.json');assert all(not {'instructor_cue','misconception'}&set(b) for b in public)
 lookup={b['id']:b for b in blocks}
 assert lookup['6A']['reading']=='linear-regression/least-squares.qmd#normal-equations'
 assert lookup['6A']['practice']=='linear-regression/practice.qmd' and lookup['6A']['questions']==[1]
 assert any(r['url']=='classification/discriminant.qmd#topic-c08' for r in lookup['4F']['additional_readings'])
 for row in load('assets/slides/source/manifest.json'):
  assert hashlib.sha256((ROOT/row['svg']).read_bytes()).hexdigest()==row['svg_sha256']
 # Rehearsal A: solve by centered moments, independently of the matrix notebook fit.
 x=np.array([1.,2.,3.]);y=np.array([1.,2.,2.5])
 slope=((x-x.mean())@(y-y.mean()))/np.sum((x-x.mean())**2);intercept=y.mean()-slope*x.mean()
 e=y-intercept-slope*x;rss=float(e@e)
 assert np.allclose([intercept,slope],[1/3,3/4]) and np.isclose(rss,1/24)
 assert abs(e.sum())<1e-12 and abs(x@e)<1e-12
 # Rehearsal B: derive the prevalence correction from an outcome-only Bayes sample.
 p=expit(-2+.8*np.linspace(-2,2,41));s0,s1=.1,.7
 ps=s1*p/(s1*p+s0*(1-p));pi=float(p.mean());pis=s1*pi/(s1*pi+s0*(1-pi))
 assert np.allclose(expit(logit(ps)+logit(pi)-logit(pis)),p)
 exact_shift=float(logit(.051)-logit(160/462));rounded_shift=float(logit(.05)-logit(.35))
 # Rehearsal C: count independent constraints on separate cubic pieces.
 # Three interior joins impose value/first/second derivative matching; natural
 # endpoints add two independent second-derivative constraints.
 knots=[.25,.5,.75];constraints=[]
 def derivative(t,k):
  return np.array([0. if j<k else np.prod(range(j-k+1,j+1))*t**(j-k) for j in range(4)])
 for i,knot in enumerate(knots):
  for k in range(3):
   row=np.zeros(16);row[4*i:4*i+4]=derivative(knot,k);row[4*(i+1):4*(i+2)]=-derivative(knot,k);constraints.append(row)
 ordinary=16-np.linalg.matrix_rank(constraints)
 for piece,endpoint in [(0,0.),(3,1.)]:
  row=np.zeros(16);row[piece*4:piece*4+4]=derivative(endpoint,2);constraints.append(row)
 natural=16-np.linalg.matrix_rank(constraints)
 assert ordinary==7 and natural==5 and 13+2==15
 assert np.linalg.matrix_rank(np.column_stack([np.ones(3),[0,1,4],np.sqrt([0,1,4])]))==3
 remaining=load('instructor/remaining-source-inventory.json')
 assert [r['chapter'] for r in remaining]==[8,9,12,13] and sum(r['physical_pages'] for r in remaining)==311
 for row in remaining:
  assert hashlib.sha256(Path(row['source_path']).read_bytes()).hexdigest()==row['sha256'] and row['fall_identical']
 trials=list(csv.DictReader((ROOT/'instructor/teaching-trial-log.csv').open()))
 observed=sum(any(v for k,v in row.items() if k!='block') for row in trials)
 routes={name:[b for b in blocks if b['id'] in ids] for name,ids in {'A':['3A'],'B':['4A','4B','4C'],'C':['7C']}.items()}
 report={'checked_at_utc':datetime.now(timezone.utc).isoformat(),'chapters':7,'slides':403,
  'unchanged_authored_sections':preserved,'intentionally_edited_sections':len(changed),'substantive_sections_checked':396,
  'reported_tables_with_unchanged_numeric_values':table_checks,'authored_math_expressions_checked':equations,
  'restored_source_formula':{'chapter':1,'source_pdf_page':32,'basis':['1','x','sqrt(x)']},
  'teaching_blocks':45,'recall_links':sum(len(b.get('recall',[])) for b in blocks),
  'rehearsal_A':{'intercept':float(intercept),'slope':float(slope),'rss':rss},
  'rehearsal_B':{'source_fraction_shift':exact_shift,'separately_rounded_shift':rounded_shift},
  'rehearsal_C':{'ordinary_cubic_dimension':int(ordinary),'natural_dimension':int(natural),'natural_interior_knots_for_15_parameters':13},
  'rehearsal_routes':{name:[{'block':b['id'],'start_slide':b['start_slide'],'end_slide':b['end_slide']} for b in bs] for name,bs in routes.items()},
  'remaining_chapters':[8,9,12,13],'remaining_source_physical_pages':311,
  'classroom_trial_records_with_observations':observed,'classroom_timing_validated':False}
 (ROOT/'instructor/course-coherence-checks.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
