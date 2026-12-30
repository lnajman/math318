"""Add reproducible source notes and check the three lecture-deck source maps."""
from __future__ import annotations
import json,re
from pathlib import Path
from build_teaching_map import load_blocks

ROOT=Path(__file__).resolve().parents[1]
CHAPTERS={5:("Resampling Methods",66,"R",13),6:("Linear Model Selection and Regularization",59,"M",12),7:("Moving Beyond Linearity",48,"N",13)}
early_metadata=ROOT/'slides/early-metadata.json'
if early_metadata.exists():
    CHAPTERS.update({int(k):(v['title'],v['pages'],v['prefix'],v['topics']) for k,v in json.loads(early_metadata.read_text()).items()})
for metadata_path in sorted((ROOT/'slides').glob('chapter*-metadata.json')):
    CHAPTERS.update({int(k):(v['title'],v['pages'],v['prefix'],v['topics']) for k,v in json.loads(metadata_path.read_text()).items()})
CHAPTERS=dict(sorted(CHAPTERS.items()))
SUPPLEMENTS={
    "prevalidation":("Pre-Validation in High-Dimensional Statistical Learning",10,"Pre-validation"),
    "rss":("Optimal Linear Regression via RSS",16,"RSS derivation"),
    "pca":("PCA: Covariance vs Correlation — Relation with eigenvectors",28,"PCA and eigenvectors"),
    "case-control":("Case–Control Sampling and Logistic Regression: Why Only the Intercept is Biased",28,"Case–control sampling"),
    "concepts7-9":("Conceptual Questions — Statistical Learning, ISLR2 Chapters 7–9",29,"Conceptual questions"),
    "kernels":("Kernels, the Kernel Trick, and SVMs",11,"Kernels"),
    "discussion":("Concept Questions: Statistical Learning — In-class discussion",13,"In-class discussion"),
}
CUES={
    "loo-proof":"Ask which part of the learning procedure must remain fixed for this deletion identity.",
    "classification":"Ask why stratifying class proportions does not make overlapping training fits independent.",
    "clinical-reuse":"Keep the table's reported p-values distinct from newly calibrated inference. The historical table uses its reported tail conventions and rounding.",
    "clinical-prevalidated":"Ask whether omission of each case's own outcome is sufficient to justify an ordinary second-stage null distribution.",
    "prevalidation-steps":"Compare the full-data top-70 rule with the fold-specific absolute-correlation threshold in the original construction.",
    "prevalidation-qualification":"Separate prediction of a complete two-stage procedure from a conditional clinical added-value hypothesis.",
    "aic-proof":"Keep one common variance across candidates for this exact Cp–AIC ranking argument.",
    "profiled-aic":"Ask why estimating variance separately changes the likelihood expression even though its extra parameter adds a common penalty.",
    "credit-paths":"Point to the disappearing rating variable in the exact four-column model.",
    "ridge-scaling":"Ask students to back-transform a standardized slope and explain the corresponding intercept adjustment.",
    "soft-threshold":"The factor one-half follows from the RSS-scale objective. Check the normalization before transferring this threshold to software.",
    "pca-reconstruction":"Explain perpendicular projection in the chosen centered/scaled geometry before rotating axes.",
    "pls-deflation":"Distinguish score weights from reconstruction loadings. Sign changes preserve predictions when the corresponding factors change together.",
    "f-t":"Compare statistics using the same residual-variance denominator. A multi-model ANOVA can use the largest model's scale.",
    "natural-df":"Draw the two boundaries separately from the interior knots before counting the constraints.",
    "smoothing-implementations":"The classical integrated-curvature problem and finite-basis coefficient-difference penalties can give different numeric fits.",
    "gam-uncertainty":"Represent the displayed centered function as a coefficient contrast before propagating covariance.",
    "separation":"Ask which population the restricted analysis describes after excluding the education category.",
    "prevalidation-vector":"The supplemental LOO construction includes tuning inside the omitted-case boundary. The original chapter's 13-fold nearest-centroid example and this logistic variant are distinct pipelines.",
    "prevalidation-purpose":"The supplement's automatic-validity claim needs qualification: no own-outcome use alone does not calibrate second-stage p-values. Retain that distinction in discussion.",
    "pca-scaling-matrices":"The supplement uses 1/n covariance normalization. The n−1 convention scales eigenvalues, not directions. Different covariance and correlation matrices can still share eigenvectors.",
    "pca-eigen-reminder":"For a nonzero eigenvalue the vector retains its direction up to scale and sign. A zero eigenvalue maps the eigenvector to the zero vector, whose direction is undefined.",
    "case-control-shift":"The intercept-shift statement concerns the correctly specified population model under sampling independent of X within each outcome group. It is not a finite-sample unbiasedness guarantee, especially after smoothing selection or penalization.",
}

def expand(spec):
    result=set()
    for item in spec.split():
        if "-" in item:
            a,b=map(int,item.split("-"));result.update(range(a,b+1))
        else:result.add(int(item))
    return sorted(result)

def main():
    manifests=[]
    figure_manifest=ROOT/'assets/slides/source/manifest.json'
    source_figures={r['id']:r for r in json.loads(figure_manifest.read_text())} if figure_manifest.exists() else {}
    for chapter,(title,pages,prefix,n_topics) in CHAPTERS.items():
        path=ROOT/"slides"/f"chapter{chapter}.qmd";source=path.read_text()
        assert "\\(" not in source and "\\)" not in source, f"Use dollar-delimited inline math in {path.name}."
        sections=re.split(r"(?=^## )",source,flags=re.M)
        positions={re.search(r'#([\w-]+)',part.splitlines()[0]).group(1):i for i,part in enumerate(sections[1:],2)}
        blocks=[b for b in load_blocks() if b['chapter']==chapter]
        for b in blocks:
            b['first']=positions[b['start']];b['last']=positions[b['end']]
        output=[sections[0]];slides=[];covered=set();topics=set()
        for index,section in enumerate(sections[1:],2):
            heading=section.splitlines()[0]
            anchor=re.search(r"#([\w-]+)",heading).group(1)
            page_spec=re.search(r'data-source="([^"]+)"',heading).group(1)
            source_pages=expand(page_spec)
            slide_topics=re.search(r'data-topic="([^"]+)"',heading).group(1).split()
            teaching_block=next((b for b in blocks if b['first']<=index<=b['last']),None)
            assert all(1<=n<=pages for n in source_pages),(chapter,anchor)
            covered.update(source_pages);topics.update(slide_topics)
            evidence=re.search(r'data-evidence="([^"]+)"',heading)
            if evidence:assert (ROOT/evidence.group(1)).is_file(),(chapter,anchor)
            original_figure=re.search(r'data-original-figure="([^"]+)"',heading)
            retained=source_figures[original_figure.group(1)] if original_figure else None
            if retained:
                assert retained['chapter']==chapter and retained['physical_pdf_page'] in source_pages,anchor
            figures=[]
            for asset in re.findall(r'!\[[^\]]*\]\(([^)]+)\)',section):
                assert (path.parent/asset).is_file(),(chapter,anchor,asset)
                figures.append({'asset':asset,'kind':'retained_source' if retained else 'new_illustration',
                                'source_figure':retained['id'] if retained else None})
            supplements=[]
            supplement_spec=re.search(r'data-supplements="([^"]+)"',heading)
            if supplement_spec:
                for item in supplement_spec.group(1).split(";"):
                    key,spec=item.strip().split(":",1)
                    assert key in SUPPLEMENTS,(chapter,anchor,key)
                    supplement_pages=expand(spec)
                    assert all(1<=n<=SUPPLEMENTS[key][1] for n in supplement_pages),(anchor,key)
                    supplements.append({"id":key,"title":SUPPLEMENTS[key][0],"source_pdf_pages":supplement_pages,"locator":spec.replace(" ","; ").replace("-","–")})
            # Managed note/footer block is regenerated, leaving authored content intact.
            section=section.split("<!-- slide-sources -->")[0].rstrip()
            locator=page_spec.replace(" ","; ").replace("-","–")
            footer=f"Original Chapter {chapter}, PDF pp. {locator}"
            for supplement in supplements:
                footer+=f" · Najman, {SUPPLEMENTS[supplement['id']][2]}, pp. {supplement['locator']}"
            section+=f'\n\n<!-- slide-sources -->\n<p class="source-line">{footer}</p>\n\n::: {{.notes}}\n'
            cues=[CUES[anchor]] if anchor in CUES else []
            if teaching_block and index==teaching_block['first']:
                cues += [f"Teaching block {teaching_block['id']}: {teaching_block['title']}.",
                         'Objectives: '+' '.join(teaching_block['objectives']),
                         'Discussion: '+teaching_block['question']]
                if teaching_block.get('recall'):
                    cues += ['Recall: '+', '.join(f"[{bid}](../teaching-map.qmd#block-{bid.lower()})" for bid in teaching_block['recall'])+'.']
                if teaching_block.get('return_note'):cues += [teaching_block['return_note']]
                if index==2:cues += ['[Notation and conventions](../notation.qmd) reconcile symbols, parameter counts, data roles, and uncertainty targets across chapters.']
            if teaching_block and index==teaching_block['last']:
                i=blocks.index(teaching_block)
                resume=f"Resume at #{blocks[i+1]['start']}." if i+1<len(blocks) else 'Continue with the next chapter or review.'
                cues += [f"Suggested stopping point after block {teaching_block['id']}. {resume} Block boundaries can span or share class meetings; use the learning map for activities and practice."]
            if cues:section+='**Notes**\n\n'+''.join('- '+cue+'\n' for cue in cues)+'\n'
            section+=f"**Sources**\n\n- Instructor-supplied Chapter {chapter}, {title}, physical PDF pages {locator}.\n"
            for supplement in supplements:
                section+=f"- Laurent Najman, {supplement['title']}, physical PDF pages {supplement['locator']}.\n"
            lab=re.search(r'data-lab="([^"]+)"',heading)
            if lab:section+=f"- Original Chapter {chapter} Python lab, section {lab.group(1)}.\n"
            if evidence:section+=f"- New synthetic calculation: [{evidence.group(1)}](../{evidence.group(1)}).\n"
            if retained:
                description='The RGB excerpt retains the original raster artwork.' if retained['method'].startswith('Original raster') else 'Vector excerpt preserves the original curves, axes, legends, and uncertainty; no new data were substituted.'
                section+=f"- Original exhibit retained from {retained['source_file']}, physical PDF page {retained['physical_pdf_page']}. {description}\n"
            if anchor=='known-test-error-source':
                section+='- Curve-color key verified against ISLR, Figure 5.6: https://www.statlearning.com/s/ISLRSeventhPrinting.pdf. The exhibit itself comes from the supplied chapter PDF.\n'
            if anchor in ["prevalidation-qualification","clinical-prevalidated","prevalidation-vector","prevalidation-purpose"]:
                section+="- Höfling and Tibshirani, A study of pre-validation (2008): https://arxiv.org/abs/0807.4105.\n"
            if anchor in ["choosing-k","classification"]:
                section+="- Bengio and Grandvalet, No unbiased estimator of the variance of K-fold cross-validation (2004): https://www.jmlr.org/papers/v5/grandvalet04a.html.\n"
            section+=":::\n\n"
            output.append(section)
            slides.append({"slide":index,"id":anchor,"title":re.sub(r"\s*\{.*","",heading[3:]),"source_pdf_pages":source_pages,"topics":slide_topics,"evidence":evidence.group(1) if evidence else None,"supplements":supplements,"figures":figures,"teaching_block":teaching_block['id'] if teaching_block else None})
        assert covered==set(range(1,pages+1)),(chapter,"missing source pages",set(range(1,pages+1))-covered)
        assert topics=={f"{prefix}{i:02}" for i in range(1,n_topics+1)},(chapter,topics)
        path.write_text("".join(output))
        manifests.append({"chapter":chapter,"title":title,"source_pdf_physical_pages":pages,"slide_count":len(slides)+1,"slides":slides})
        print(f"Chapter {chapter}: {len(slides)+1} slides, all {pages} original PDF pages, {n_topics} topics.")
    (ROOT/"slides/coverage.json").write_text(json.dumps(manifests,indent=2)+"\n")
    lines=["# Redesigned lecture-deck coverage","","Original-source page locators refer to physical PDF pages, including overlays. Every topic remains on visible lecture slides. Source notes distinguish original cases/reported results from new synthetic evidence.",""]
    for deck in manifests:
        lines += [f"## Chapter {deck['chapter']} · {deck['slide_count']} slides","","| Slide | Title | Source pages | Topics | Supplemental explanation |","|---:|---|---|---|---|"]
        for slide in deck["slides"]:
            sources="; ".join(f"{SUPPLEMENTS[s['id']][2]}, pp. {s['locator']}" for s in slide["supplements"])
            lines.append(f"| {slide['slide']} | [{slide['title']}](../slides/chapter{deck['chapter']}.qmd#{slide['id']}) | {', '.join(map(str,slide['source_pdf_pages']))} | {', '.join(slide['topics'])} | {sources} |")
        lines.append("")
    coverage_path=ROOT/"instructor/slide-coverage.md"
    coverage_path.parent.mkdir(exist_ok=True)
    coverage_path.write_text("\n".join(lines)+"\n")

if __name__=="__main__":main()
