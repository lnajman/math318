"""Execute the four synthetic foundations activities and their downloadable notebooks."""
from pathlib import Path
import contextlib,io,json,os,runpy,shutil,tempfile
from build_resampling import execute_notebook
ROOT=Path(__file__).resolve().parents[1]
ACTIVITIES=[('basics',1,'Observations, Python, and model choice','learning-procedure.svg','Distinguish fitting, validation choice, and final assessment. Inspect Python arrays, Boolean indexing, pandas labels/positions, CSV import, summaries, and subplots.'),
('learning',2,'Conditional means, bias/variance, and KNN','bias-knn.svg','Check the bias–variance identity at a known synthetic truth, then choose K using stratified CV with scaling fitted inside each fold.'),
('regression',3,'Least squares, uncertainty, and design matrices','regression-diagnostics.svg','Inspect simple and multiple fits, contrasts, an interaction, a quadratic feature, exact-model t/F references, leverage, and residual plots.'),
('classification',4,'Probabilities, decisions, and count models','classification-counts.svg','Compare logistic/LDA/QDA/Gaussian-NB/KNN procedures, inspect rare-class errors, use a chronological split, and fit multinomial and Poisson models.')]
def main():
 lines=['---','title: Foundations activities','subtitle: Python experiments for Chapters 1–4','---','','Every new calculation on this page uses **synthetic data**. Original empirical figures and reported tables remain in the chapter readings and slides. The activities preserve the original lab skills without presenting simulated results as replications of the original cases.','','Use [Google Colab](../resources.qmd#colab) or install the [tested packages](../requirements.txt) in a [local Python environment](../resources.qmd#local-python). Run each notebook from top to bottom. Scripts write results in an `outputs/` folder in the working directory.','']
 summaries={};previous=Path.cwd()
 for stem,ch,title,figure,checkpoint in ACTIVITIES:
  slug='foundations-'+stem;source=ROOT/f'code/foundations_{stem}.py'
  with tempfile.TemporaryDirectory(prefix='math318-foundations-') as folder:
   try:
    os.chdir(folder)
    with contextlib.redirect_stdout(io.StringIO()):runpy.run_path(str(source))
   finally:os.chdir(previous)
   result=Path(folder)/'outputs'/slug
   summary=json.loads((result/'summary.json').read_text());summaries[slug]=summary
   data=ROOT/'data/foundations'/slug;data.mkdir(parents=True,exist_ok=True)
   assets=ROOT/'assets/foundations';assets.mkdir(parents=True,exist_ok=True)
   for p in result.iterdir():
    if p.suffix=='.svg':shutil.copyfile(p,assets/p.name)
    else:shutil.copyfile(p,data/p.name)
  execute_notebook(source,slug,summary)
  colab_url = f'https://colab.research.google.com/github/lnajman/math318/blob/main/notebooks/{slug}.ipynb'
  notebook_link = f'[Executed notebook](../notebooks/{slug}.ipynb) · [Open in Colab]({colab_url})'
  if ch == 1:
   notebook_link = f'[Open in Google Colab]({colab_url}) · [Download notebook](../notebooks/{slug}.ipynb)'
  lines += [f'## Chapter {ch}: {title} {{#chapter-{ch}}}','',checkpoint,'',
            f'{notebook_link} · [Matching Python script](../code/foundations_{stem}.py) · [Recorded results](../data/foundations/{slug}/summary.json)','',
            f'![Synthetic activity results: {title}.](../assets/foundations/{figure}){{fig-alt="Synthetic activity results: {title}."}}','',
            '**Pause and explain:** '+checkpoint,'',
            'The notebook contains the calculation, its assumptions, and discussion checkpoints. Its saved results are reproducible outputs rather than conclusions about the original lecture datasets.','']
 (ROOT/'foundations').mkdir(exist_ok=True)
 (ROOT/'foundations/labs.qmd').write_text('\n'.join(lines)+'\n')
 (ROOT/'instructor/foundations-checks.json').write_text(json.dumps({'data':'synthetic','summaries':summaries,'fresh_script_and_notebook_agree':True},indent=2)+'\n')
 print(json.dumps(summaries,indent=2))
if __name__=='__main__':main()
