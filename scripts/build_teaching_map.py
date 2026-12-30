"""Build student routes and a separate instructor facilitation guide."""
from pathlib import Path
import csv,json

ROOT=Path(__file__).resolve().parents[1]
def load_blocks():return json.loads((ROOT/'scripts/teaching-blocks.json').read_text())

def resolve_blocks(manifest):
    chapters={d['chapter']:d for d in manifest};resolved=[]
    for ch in sorted({b['chapter'] for b in load_blocks()}):
        if ch not in chapters:continue
        deck=chapters[ch];lookup={s['id']:s for s in deck['slides']}
        rows=[b.copy() for b in load_blocks() if b['chapter']==ch]
        for b in rows:
            b['start_slide']=lookup[b['start']]['slide'];b['end_slide']=lookup[b['end']]['slide']
            b['start_title']=lookup[b['start']]['title'];b['end_title']=lookup[b['end']]['title']
            assert b['start_slide']<=b['end_slide'],b['id']
        assert rows[0]['start_slide']==2 and rows[-1]['end_slide']==deck['slide_count'],ch
        for a,b in zip(rows,rows[1:]):assert a['end_slide']+1==b['start_slide'],(a['id'],b['id'])
        for i,b in enumerate(rows):
            b['resume']=rows[i+1]['start'] if i+1<len(rows) else None
            resolved.append(b)
    order={b['id']:i for i,b in enumerate(resolved)}
    for b in resolved:
        for previous in b.get('recall',[]):
            assert previous in order and order[previous]<order[b['id']],(b['id'],previous,'prerequisite order')
    return resolved

def main():
    manifest=json.loads((ROOT/'slides/coverage.json').read_text());decks={d['chapter']:d for d in manifest}
    blocks=resolve_blocks(manifest)
    notes_path=ROOT/'instructor/teaching-block-notes.json'
    block_notes=json.loads(notes_path.read_text()) if notes_path.exists() else {}
    public=['---','title: Learning and teaching map','subtitle: Objectives, activities, and suggested stopping points','toc: true','toc-depth: 2','---','',
        'Use these blocks to move between the lecture slides, companion explanations, and activities. A block may span several classes, and shorter blocks may share a class. The stopping points preserve the complete chapter sequence.','',
        'Begin with the linked slide, work toward the objectives, and use the discussion question to check understanding. The practice links provide follow-up. Use saved notebook outputs when a full calculation would interrupt the discussion.','',
        '[Open all lecture decks and PDF downloads](lecture-slides.qmd) · [Notation and conventions](notation.qmd) · [15-week teaching plan](weekly-plan.qmd)','',
        'The recall links point to earlier explanations you can revisit. They describe the learning sequence and do not add formal course prerequisites. Activity checkpoints select parts of the existing notebooks; a link does not assign the entire notebook again for every block.','']
    private=['# Instructor teaching map','',
        'These are proposed conceptual blocks, not scheduled class meetings. No classroom trial or learner timing is claimed. The public learning map contains objectives and prompts; facilitation cues and trial records remain here.','',
        'See `teaching-rehearsal.md` for the three prepared walkthroughs and `course-coherence-review.md` for the source and notation audit. The existing trial log remains the place for actual teaching observations.','']
    for ch in sorted({b['chapter'] for b in blocks}):
        rows=[b for b in blocks if b['chapter']==ch];title=decks[ch]['title']
        public += [f'## Chapter {ch}: {title} {{#chapter-{ch}}}','',
                   '| Block | Slides | Stop after | Resume |','|---|---|---|---|']
        private += [f'## Chapter {ch}: {title}','']
        for b in rows:
            resume=f"[Next block](slides/chapter{ch}.qmd#/{b['resume']})" if b['resume'] else 'Chapter review completed'
            public.append(f"| [{b['id']}: {b['title']}](slides/chapter{ch}.qmd#/{b['start']}) | {b['start_slide']}–{b['end_slide']} | {b['end_title']} | {resume} |")
        public.append('')
        for b in rows:
            public += [f"### {b['id']}: {b['title']} {{#block-{b['id'].lower()}}}",'',
                       f"[Start at slide {b['start_slide']}](slides/chapter{ch}.qmd#/{b['start']}) · Stop after slide {b['end_slide']}, “{b['end_title']}.”",'',
                       '**After this block, you should be able to:**','']
            public += ['- '+goal for goal in b['objectives']]
            if b.get('recall'):
                public += ['','**Recall:** '+', '.join(f"[{bid}](#block-{bid.lower()})" for bid in b['recall'])+'.']
            if b.get('return_note'):public += ['',b['return_note']]
            public += ['',f"**Discuss:** {b['question']}",'',
                       f"**Read:** [{b['reading_label']}]({b['reading']})",'',
                       f"**Activity:** [{b['activity_label']}]({b['activity']}). {b['checkpoint']}",'',
                       '**Practice:** '+', '.join(f"[Question {n}]({b['practice']}#question-{n})" for n in b['questions'])+'.','']
            if b.get('additional_readings'):
                public += ['**Also read:** '+', '.join(f"[{r['label']}]({r['url']})" for r in b['additional_readings'])+'.','']
            if b.get('additional_practice'):
                public += ['**Related practice:** '+', '.join(f"[{r['label']}]({r['url']})" for r in b['additional_practice'])+'.','']
            private += [f"### {b['id']}: {b['title']}",'',
                        f"Slides {b['start_slide']}–{b['end_slide']}; start `#{b['start']}`, stop after `#{b['end']}`.",'',
                        f"Opening / discussion: {b['question']}",'']
            if b['id'] in block_notes:
                notes=block_notes[b['id']]
                private += [f"Explanation to collect: {notes['instructor_cue']}",'',
                            f"Misconception to listen for: {notes['misconception']}",'']
            private += [f"Suggested demonstration: {b['checkpoint']}",'',
                        'Resume: '+(f"`#{b['resume']}`" if b['resume'] else 'next chapter or review')+'.','']
    private += ['## First classroom trial','',
        'Try one block before settling the timetable. Record preparation/setup time separately from explanation, student work, and discussion. Ask students for one explanation before proceeding. Log unexpected questions, hard-to-read figures, and which objective remains uncertain. Keep the full content available and adjust the sequence or next stopping point from that evidence.','',
        'The accompanying `teaching-trial-log.csv` is an unfilled recording template, not a record of completed teaching.','']
    (ROOT/'teaching-map.qmd').write_text('\n'.join(public)+'\n')
    notes_path.parent.mkdir(exist_ok=True)
    (ROOT/'instructor/teaching-map.md').write_text('\n'.join(private)+'\n')
    # Preserve any real trial observations when regenerating the map.
    log=ROOT/'instructor/teaching-trial-log.csv'
    if log.exists():
        with log.open(newline='') as stream:
            rows=list(csv.reader(stream))
        existing={row[0] for row in rows[1:]}
        rows += [[b['id']]+['']*9 for b in blocks if b['id'] not in existing]
        with log.open('w',newline='') as stream:csv.writer(stream).writerows(rows)
    else:
        with log.open('w',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(['block','class_date','setup_minutes','explanation_minutes','student_work_minutes','discussion_minutes','objective_evidence','student_questions','figure_or_access_issue','next_adjustment'])
            for b in blocks:writer.writerow([b['id']]+['']*9)
    safe=[{k:b[k] for k in ['id','chapter','title','start','end','start_slide','end_slide','resume','objectives','question','recall','return_note','additional_readings','additional_practice'] if k in b} for b in blocks]
    (ROOT/'data/teaching-map.json').write_text(json.dumps(safe,indent=2)+'\n')
    print(f'Built teaching map: {len(blocks)} blocks, complete contiguous chapter coverage.')

if __name__=='__main__':main()
