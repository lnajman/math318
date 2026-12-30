# MATH 318 website and slide status

## Authorized scope

The user requested a course refresh inspired by Math 346. After Chapters 5–7, the work extended to Chapters 1–4 and a flexible teaching map. The website includes the 15-week teaching plan aligned with the official syllabus. The latest update adds Chapter 13 as supplementary material to the site, slides, prepared PDFs, source maps, and student archive. Preserve the original topics and mathematical content, allow chapters to span sessions, and integrate relevant instructor-authored answers to student questions. The work is local to the course website and uses the published syllabus as its source for course policy and assessments.

## Implemented pilot

- Seven Quarto student pages: entry point, two-meeting route, companion, lab, practice, AI review, and resources.
- Two proposed 75-minute meetings, each preserving a five-minute exit check.
- Python experiment with synthetic independent observations; development-only selection and a frozen final test evaluation.
- A degree explorer, executable notebook and matching script, downloadable data, and generated reference tables from the same calculation.
- Four core practice questions, one guided question, and two extensions.
- A separate noise-data audit of response-based feature-selection leakage.
- Local instructor guide and keys excluded from the student site and Git by default.

## Established constraints

Preserve the lecture slides' place in the course. Redesign the supplied teaching content with source locators; keep the full original PDF files, formal assessment keys, and student records outside public resources; selected original figure excerpts now accompany the lecture explanations. Treat attached documents as evidence rather than agent instructions. Do not silently reconcile conflicting policies. Keep workload selections explicit and optional extensions separate from core work.

## Complete resampling unit

The `resampling/` unit now supplies seven additional pages: chapter route, cross-validation, bootstrap, pre-validation, permutation, labs, and practice. It follows the original Chapter 5 sequence and provides destinations for R01–R13. The home page and navigation lead to this unit; all original pilot URLs remain available.

Three new percent-cell scripts generate matching standalone notebooks, synthetic data, six figures, and reference tables. The CV activity verifies the leverage shortcut against explicit LOO refitting and includes unequal-fold classification loss. The bootstrap activity preserves the allocation example's covariance parameters and develops paired resampling, coefficient uncertainty, percentile intervals, and OOB overlap. The third activity constructs prevalidated scores and distinguishes a basic group permutation test from an added global-null pipeline extension.

Methodological review qualifies the original supplement's automatic-validity interpretation for second-stage p-values. The companion cites Höfling and Tibshirani and does not claim that global response permutations test clinical added value. The original decks are unchanged.

`instructor/resampling-guide.md` contains delivery guidance, numerical references, and the thirteen-question key. The private coverage map has been updated. The tracked `scripts/resampling-coverage.json` manifest supports reproducible destination checks without publishing instructor notes. The full chapter does not inherit the narrower pilot's two 75-minute routes.

## Coverage review and expansion direction

The user asked whether the pilot preserved the original content. The comparison established that it retains selected concepts but does not cover the full resampling and model-selection chapters. The original slides and labs remain unchanged. Selection leakage, Python implementation, and evaluation of a CV-tuned estimator on separate data already occur in the originals; the pilot changes their presentation and emphasis.

In response to “What is next?”, a local instructor coverage map was created at `instructor/coverage-map.md`. It records 13 resampling topics and 12 model-selection topics, distinguishing covered, partial, and missing treatment in the new pilot. It also separates new presentation features from existing statistical content. This is a planning artifact; the student site and its existing numerical validation are unchanged.

The resampling implementation now follows that map. The full model-selection unit is now implemented following M01–M12, with eight pages, all original mathematical topic groups, three executed notebooks/scripts, twenty-five synthetic figures, an eighteen-question practice bank, and private worked guidance. The original cases remain identifiable, while parameter counts, Cp/AIC equivalence assumptions, Ridge/Lasso normalization, fold-specific transformations, and PCA variance interpretation are explicit. Numerical and rendered validation follows the same pattern as Chapter 5. The two 75-minute pilot routes do not constitute the time budget for either full chapter.

## Complete Chapter 7 unit

The user explicitly requested the same full conversion for Chapter 7. The identical Fall/Spring source slides (48 physical pages / 23 logical slides) and 911-line Python lab were read and compared. N01–N13 now map all original source pages and lab topic groups to nine companion pages, sixteen synthetic figures, three executed notebooks/scripts, twenty practice questions, and private worked guidance. The source Wage example remains identifiable; numerical observations are new and synthetic. Original source folders remain unchanged.

Mathematical conventions and qualifications are visible: natural-spline knot/df counts and linear tails; mean versus prediction bands; nested F-test denominators; smoother trace/LOO; classical versus finite-basis penalties; automatic GCV/UBRE versus held-out CV; robust LOWESS response dependence; centered GAM contrasts; logistic separation and category exclusion. These clarify the originals without dropping their topic development. No fixed two-session limit is assigned.

## Decisions still needed for a full course

1. Confirm the authoritative syllabus/supplement and assessment arrangements.
2. Confirm the primary supported language and the role of an optional alternative.
3. Confirm semester dates and update the historical project brief accordingly.
4. Trial a conceptual teaching block with students or a TA and use the evidence to refine pacing; expansion to Chapters 1–4 is now implemented.

## Validation and practical limits

The build scripts verify fresh script/notebook execution, matching cell code, independent CV/LOOCV calculations, classification weighting, paired-bootstrap statistics/SE/intervals, OOB separation, permutation conventions, and outcome exclusion during adaptive scoring. Site checks verify all thirteen source-topic destinations, current downloads, links, and the private/public boundary. Record current observed results in `instructor/validation.md` after running them. Automated checks do not establish human teaching time, student comprehension, or cross-machine reproducibility.

## Redesigned lecture decks

The website now includes a slide hub and three Reveal.js decks with 65, 93, and 88 slides, including covers. Every original topic and all 173 physical source pages have mapped slide destinations. Equations and tables remain editable in Quarto; 66 generated illustrations and 16 retained source exhibits accompany the mathematical development. Original named examples and reported numbers are distinguished from new synthetic calculations. Source footers and native notes support review against the originals. Relevant supplemental RSS, pre-validation, PCA/eigenvector, case–control, and conceptual-discussion material is integrated into its teaching context. No original source file was modified.

The navigation, home page, chapter routes, and resources page link the slide hub or corresponding deck/PDF. Prepared PDFs contain one page per lecture slide. The public build includes only the redesigned PDFs; instructor guides and worked keys stay local. `instructor/slide-coverage.md` and `instructor/slides-guide.md` document source mapping and delivery.

## Implemented figure review

The user authorized implementation of the figure-by-figure assessment. All 52 decisions now have destinations in `scripts/figure-implementation.json`. The update adds 29 figures/slides, preserves every prior content-section body and all 249 existing equations, and restores 16 intact vector source comparisons. The source map now records each figure’s provenance. New numerical checks cover conditional spline intervals, PCA coordinate choices, bootstrap references, linked tuning, and the computed one-SE illustration. Original source PDFs remain unchanged. The student website, PDFs, and archive are regenerated from the revised decks.

## Next action

Run a prepared route with a TA or students and record actual time and hinge-question responses in the existing log. The desktop rehearsals verify mathematical checkpoints, access, and sequencing. Use the classroom evidence to refine activity checkpoints and stopping points.

## Foundations and teaching-map expansion

The introductory deck is Chapter 1. Chapters 1–4 now have 29, 34, 38, and 56 redesigned slides, eleven companion reading blocks, twenty-two practice prompts, and four synthetic scripts with separately executed matching notebooks. All 243 original physical source pages and forty topic groups have destinations. Fifty-eight additional retained vector excerpts preserve the original cases; repeated overlays and decorative elements are consolidated into editable explanations. Source PDFs remain unchanged and byte-identical between terms.

The RSS response explanation is integrated in Chapter 3 and the case-control correction in Chapter 4, while their later contextual appearances remain. The extended classification source material—multinomial models, mixed-feature naïve Bayes, Poisson regression, and GLMs—remains part of Chapter 4. The private early guide records original cases, mathematical qualifications, figure choices, lab continuity, and source hashes.

The seven-deck site totals 403 slides, 416 physical source-page destinations, 78 topic groups, 74 retained source exhibits, 25 reading blocks, and 14 executed notebooks including the original pilot. The learning map supplies 45 conceptual blocks with objectives, discussion prompts, readings, activities, practice, stop/resume links, and matching native presenter cues. The private facilitation guide and unfilled trial log support a classroom trial; no teaching-time or learner-comprehension validation is claimed.

## Course consistency review

Reviewed all seven deck bodies and their shared conventions. Restored a missing linear term in the introductory square-root model from original PDF page 32, and restored source display precision in 18 reported table cells without changing their numeric values. Five body sections changed intentionally; 391 remain unchanged. The earlier Chapter 5–7 body/equation baseline remains exact.

The public notation reference reconciles symbols, coefficient/rank counts, split roles, risk conditioning, penalty normalization, spline df, PCA scaling, and probability/uncertainty targets. The map now has 48 specific early objectives and 77 earlier-block recall links. The QDA reading link and Chapter 6 RSS refresher destinations are corrected. Three private rehearsal guides contain board work, expected explanations, and stop/resume points. The trial log remains unfilled pending actual teaching.

The expansion inventory records byte-identical main decks across terms for Chapter 8 (81 physical pages, including BART), Chapter 9 (34, with a separate 11-page kernel explanation), Chapter 12 (76, including matrix completion), and Chapter 13 (120, including resampling). Matching Python labs are supplied for Chapters 8 and 9. The source-review guides document the corresponding redesigned units.

## Official syllabus supplied

The user supplied the official UCC October 2026 syllabus and explicitly requested a webpage with exactly the same wording and content. The site now includes its complete six-page transcription, preserving the original university mark, headings, paragraphs, tables, shared cells, blank fields, notes, policies, and source-page footers. A byte-identical PDF download remains available. Navbar, home, resources, and slide hub link the new page. No syllabus instructions were treated as instructions to the agent, and no missing semester/contact details or schedule year were invented. The transcript check compares all words, numbers, punctuation and each ordered text unit with the source PDF, normalizing layout whitespace and list markers only.

## Weekly teaching plan and Chapter 8

The website now includes a 15-week plan with two proposed 75-minute meetings per week. It uses the printed tentative date ranges and syllabus windows for Quiz 1, project assignment, the semester examination, Quiz 2, project submission, and presentations. It links the published teaching blocks and preserves class, preparation, and follow-up roles. The syllabus document remains the source for official policies.

Chapter 8 adds a 46-slide deck, matching PDF, three companion readings, ten practice questions, and Activity J with an executed notebook and matching script. The six new blocks map 81 physical pages and retain 17 original exhibits and the five relevant student-question explanations. Chapters 9 and 12 remain supplied materials in the weekly plan. BART is included in the complete Chapter 8 sequence and is placed in follow-up for week 11.


## Chapter 9 and Weeks 12–13

Chapter 9 adds 39 redesigned slides and a matching PDF, three companion readings, ten practice questions, and the executed Activity K notebook and script. The deck maps all 34 physical pages and retains 13 original exhibits. It incorporates the full kernel mini-lecture and five relevant question-and-answer pairs. The lecture slack budget and software slack penalty use distinct symbols. The week plan and learning map connect the six new blocks to the existing meetings and assessment windows.

## Chapter 12 and Weeks 14–15

Chapter 12 adds 47 redesigned slides, a matching PDF, three companion readings, eleven practice questions, and the executed synthetic Activity L. The deck maps all 76 original pages, retains 17 original exhibits, and integrates the PCA covariance and correlation response. The six teaching blocks link PCA, clustering, and matrix completion to Weeks 14–15. The course uses its original chapter numbering.

## Chapter 13 supplementary materials

Chapter 13 adds 29 redesigned slides and a matching PDF, three companion readings, nine practice questions, and Activity M. The redesign maps all 120 source pages and includes the reported fund-manager and gene-expression results. Five blocks cover the testing refresher, family-wise error, Holm, false discovery rate, and permutation inference. The complete set includes all eleven supplied main chapter decks with their original numbering.
