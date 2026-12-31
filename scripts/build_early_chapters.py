"""Build Chapters 1–4 from authored content, keeping the existing Reveal style.

The content JSON is the authored source for these new units. Existing Chapters
5–7 are never rewritten here. Run prepare_slides.py afterwards for source notes.
"""
from pathlib import Path
import json,re

ROOT=Path(__file__).resolve().parents[1]
def without_slide_reveals(body):
    return re.sub(r'(?ms)^::: \{\.fragment\}\n(.*?)\n:::[ \t]*$', r'\1', body)

def reading_body(body):
    body = without_slide_reveals(body)
    # Let standalone figures follow the reading column width. Keep fixed
    # exhibit heights in the lecture deck.
    body = re.sub(r'(?m)(^!\[[^\n]*\]\([^\n]*?\)\{)height=\d+px ', r'\1', body)
    return re.sub(r'(?m)(^\|.*(?:\n\|.*)+)',
        lambda m:'::: {.table-scroll tabindex="0" role="region" aria-label="Chapter reference table"}\n\n'+m.group(1)+'\n\n:::',body)

def main():
    chapters=json.loads((ROOT/'content/early-chapters.json').read_text())
    build_chapters(chapters, ROOT/'slides/early-metadata.json')

def build_chapters(chapters, metadata_path):
    metadata={}
    for chapter in chapters:
        ch=chapter['chapter'];prefix=chapter['prefix'];slides=chapter['slides'];slug=chapter['slug']
        pdf_separate_fragments = any(without_slide_reveals(slide['body']) != slide['body'] for slide in slides)
        front=f'''---
title: {chapter['title']}
subtitle: Chapter {ch}
author: Laurent Najman
include-after-body: navigation.html
format:
  revealjs:
    theme: [default, theme.scss]
    width: 1280
    height: 720
    margin: 0.08
    center: false
    slide-number: c/t
    transition: none
    auto-stretch: false
    pdf-max-pages-per-slide: 1
    pdf-separate-fragments: {str(pdf_separate_fragments).lower()}
    show-notes: false
    html-math-method:
      method: katex
      url: ../assets/vendor/katex/
---

'''
        qmd=[front];ids=set();covered=set();topics=set()
        for s in slides:
            assert s['id'] not in ids;s['chapter']=ch;ids.add(s['id'])
            page_spec=s['pages']
            for part in page_spec.split():
                if '-' in part:
                    a,b=map(int,part.split('-'));covered.update(range(a,b+1))
                else:covered.add(int(part))
            spec=' '.join(f'{prefix}{int(n):02}' for n in str(s['topic']).split());topics.update(spec.split())
            classes=s.get('classes','');attrs=f'{classes} #{s["id"]} data-source="{page_spec}" data-topic="{spec}"'.strip()
            for name,key in [('original_figure','data-original-figure'),('supplements','data-supplements'),('evidence','data-evidence'),('lab','data-lab')]:
                if s.get(name):attrs+=f' {key}="{s[name]}"'
            qmd += [f'## {s["title"]} {{{attrs}}}\n\n{s["body"].strip()}\n\n']
        assert covered==set(range(1,chapter['pages']+1)),(ch,sorted(set(range(1,chapter['pages']+1))-covered))
        assert topics=={f'{prefix}{n:02}' for n in range(1,len(chapter['topics'])+1)},(ch,topics)
        (ROOT/f'slides/chapter{ch}.qmd').write_text(''.join(qmd))
        metadata[str(ch)]={'title':chapter['title'],'pages':chapter['pages'],'prefix':prefix,'topics':len(chapter['topics']),'source_file':chapter['source_file'],'slug':slug,'slide_count':len(slides)+1}
        folder=ROOT/slug;folder.mkdir(exist_ok=True)
        intro=['---',f'title: "Chapter {ch}: {chapter["title"]}"','---','',chapter['introduction'],'',
               f'[Lecture slides](../slides/chapter{ch}.qmd) · [PDF](../downloads/chapter{ch}-slides.pdf) · [Learning map](../teaching-map.qmd#chapter-{ch}) · [Notation](../notation.qmd)','',
               '## Reading blocks','']
        for page in chapter['reading_pages']:
            intro.append(f'- [{page["title"]}]({page["file"]}.qmd)')
        intro += ['', '## Learning objectives','']+['- '+x for x in chapter['objectives']]
        intro += ['',f'[Practice](practice.qmd) · [Activities]({chapter.get("lab_link", f"../foundations/labs.qmd#chapter-{ch}")})','',
                  'The retained source figures show the original cases. New activity calculations are labeled synthetic. Source-page notes identify the original development, including overlays.','']
        (folder/'index.qmd').write_text('\n'.join(intro))
        for page in chapter['reading_pages']:
            lines=['---',f'title: {page["title"]}','---','',page['introduction'],'']
            for topic in page['topics']:
                lines += [f'## {chapter["topics"][topic-1]} {{#topic-{prefix.lower()}{topic:02}}}','']
                for s in slides:
                    if topic not in map(int,str(s['topic']).split()):continue
                    lines += [f'### {s["title"]} {{#{s["id"]}}}','',reading_body(s['body']),'']
                    if s.get('original_figure'):
                        lines += [f'[Open the retained figure at full size](../assets/slides/source/{s["original_figure"]}.svg)','']
                    lines += [f'Original teaching deck, physical PDF pages {s["pages"]}.','']
            lines += [f'[Chapter route](index.qmd) · [Practice](practice.qmd) · [Slides](../slides/chapter{ch}.qmd)','']
            (folder/(page['file']+'.qmd')).write_text('\n'.join(lines))
        practice=['---',f'title: "Chapter {ch} practice"','---','',
                  'Use these questions to explain the method and its assumptions. They are practice prompts, with no new grading or submission requirement.','']
        for n,q in enumerate(chapter['practice'],1):practice += [f'## {n}. {q["title"]} {{#question-{n}}}','',q['prompt'],'']
        practice += ['[Chapter route](index.qmd) · [Learning map](../teaching-map.qmd)','']
        (folder/'practice.qmd').write_text('\n'.join(practice))
        print(f'Chapter {ch}: {len(slides)+1} slides, {chapter["pages"]} source pages, {len(chapter["topics"])} topics.')
    metadata_path.write_text(json.dumps(metadata,indent=2)+'\n')

if __name__=='__main__':main()
