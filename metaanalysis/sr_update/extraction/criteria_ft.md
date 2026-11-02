# Full-text stage: eligibility decision and data extraction

This file is given, unchanged, to every Claude run that reads a full text
and proposes a decision and an extraction. It restates the eligibility
criteria registered on OSF (https://osf.io/e5w47/) and fixes the output
format so that every report is read the same way.

Claude only **proposes**. The reviewer (ET) makes the final decision and
confirms every value. 20% of the full texts are re-read after at least
seven days, as registered.

Version: 5 (2026-11-02). Any change gets a new version number and date.

Version 5 adds two rulings of 2026-11-02 to "ET's rulings": a single
session is not online learning wherever it is taken, and Eysenck
extraversion and neuroticism count as Big-Five-aligned scales.

Version 4 adds ET's rulings of 2026-10-29 (section "ET's rulings" below)
and a fifth way the minus sign is lost.
- v2 to v3, after the second pilot on the same 25 studies:
  - the order of outcomes said nothing about **which achievement measure**
    to take when a study reports more than one. One study's five
    correlations all differed from v4's because a quiz average was taken
    where v4 took the grade for the whole course.
  - nothing said what to do when the **full text never names the
    delivery mode**. Two reports were excluded E2 on that ground, which
    is right, but the rule was not written down.
  - two PDFs lost **every minus sign** in their text layer, as
    `(cid:0)` in one and as a NUL byte in the other. An unchecked read of
    those tables reverses the sign of every negative correlation.
- v1 to v2, after the pilot on the 25 studies of manuscript v4:
  - `pool` was not tied to the outcome. v4's pool is achievement only, so
    every satisfaction or engagement study came out of the pilot with
    `pool` = `yes` against v4's `no` (9 of 25). The rule is now explicit.
  - the controlled vocabulary for `education_level`, `outcome_type` and
    `design` was coarser than v4's, which produced disagreements that
    were only wording (8, 6 and 3 of 25).
  - nothing said what to do when the outcome scale runs the other way,
    such as a German GPA where 1 is best. One study's signs came out
    reversed. `outcome_direction` is new.
  - `n_total` was ambiguous between approached, responded and analysed.

## What you are given

- `pdf/<record_id>.pdf`: the full text. Nothing else about the study.
- The record's bibliographic row: title, authors, year, journal, DOI.

Read the PDF. Do not use any knowledge of the study from outside it.
Where the PDF and the bibliographic row disagree, the PDF wins, and say
so in `notes`.

## If the text cannot be read

Do not stop at "the PDF is an image". Work down this ladder and say in
`notes` which step produced the text.

1. **Is there a text layer?** Extract with pypdf (`/usr/local/bin/python3`
   has pypdf, pdfplumber and PyMuPDF; the Homebrew python3 has none of
   them). More than about 2,000 characters over the first three pages
   means there is one. When pypdf returns nothing, try PyMuPDF and
   pdfplumber before concluding there is no text layer: they disagree on
   some files.
2. **There is a text layer:** extract it. Tables often lose their
   structure, so read the numbers in reading order and check them against
   the surrounding sentences.
3. **No text layer:** render those pages as images and read them.
   `/usr/local/bin/python3` has **pypdf, pdfplumber and PyMuPDF**, so
   `fitz.open(path)[n].get_pixmap(dpi=400).save(out)` renders a page
   without any other tool; there is no need for poppler, tesseract or
   `qlmanage`. Read the numbers off the rendered page. OCR the pages that
   hold the method, the sample and the correlation table. Say that the numbers came from OCR, because a
   misread digit changes an effect size.
4. **Check the signs before trusting a table.** Some text layers drop
   every minus sign. Five patterns have turned up so far: `(cid:0)`, a
   NUL byte, the literal string `/C0`, a font with no ToUnicode map,
   where the whole text comes back as glyph numbers (`/g36/g81/g3…`) and
   the minus is one more glyph among them, and a minus printed as the
   digit 2 (`2.202` for -.202), `¡` or `)` in place of the minus
   (`)0.51` for -0.51). Some tables also carry no minus at all
   in the text layer while the rendered page shows it. So `-0.13` reads as `0.13`. Before recording a
   correlation table, find one value the running text calls negative and
   check that your extracted copy of that cell is negative too. If it is
   not, re-read the table with a layout-aware extractor (`pdfplumber`)
   or from the characters' positions, and say so in `notes`.
5. **Still unreadable:** take what the abstract and any readable part
   give, fill only the fields you can support, and leave the rest empty.
6. **Never** report "could not read it" as the whole answer. Say which
   fields you could not fill and why.

## Eligibility, decided at full text

The criteria are those of the title/abstract stage (`screening/criteria.md`),
now judged against the whole report rather than the abstract.

`ft_decision` is exactly one of:

- `include`: every criterion is met and the report gives, or allows the
  conversion of, an association between at least one trait and at least
  one eligible outcome.
- `include_with_caveat`: eligible, but something limits its use. Say what
  in `caveat`. The registered cases are below.
- `exclude`: at least one criterion fails. Give the first failure as
  `ft_reason`, using the codes E1 to E7 of `screening/criteria.md`.
- `unclear`: the full text does not settle it, for example because the
  method section is missing from the file. Say what is missing in `notes`.
  Do not guess.

**The delivery mode is never named.** At the title/abstract stage a
record whose abstract does not say how teaching was delivered is kept as
`maybe`, because abstracts leave it out. At full text that reasoning
ends: a complete report that never uses *online*, *distance*, *remote*,
*blended*, *e-learning*, *MOOC* or the name of a platform, and whose
sample sits in timetabled classes on a campus, is not a study of online
learning. That is `exclude` with `E2`, and `notes` says which terms were
searched for and found nowhere. Use `unclear` only when the file is
incomplete, not when the report is complete and silent.

### ET's rulings (2026-10-29)

The review asks whether personality matters differently when the learner
is not in the room: online, recorded or distance teaching puts weaker
situational control on the learner than a timetabled class does. The
rulings below follow from that question.

- **A campus course that uses an LMS is face-to-face teaching.** Canvas,
  Moodle or Blackboard alongside timetabled classes does not make a
  course online. `exclude`, `E2`.
- **A single laboratory session with an educational tool** (desktop VR,
  a video watched in a lab) is not online learning. `exclude`, `E2`.
- **Student-chosen or hybrid delivery is in scope** (attend in person or
  watch the recording). It goes to the evidence map under A5; it enters
  the pool only with an achievement statistic for the online students.
- **The personality instrument must be named or sourced.** An unnamed
  "personality questionnaire" cannot be shown to be validated: `exclude`,
  `E1`.
- **A single session is not online learning wherever it is taken**
  (2026-11-02): one e-learning module done once at home, like one lab
  session, is `exclude`, `E2`.
- **Eysenck extraversion and neuroticism are Big-Five-aligned scales**
  (2026-11-02). EPI, EPQ, EPQ-R and the junior forms (JEPI, JEPQ) are
  eligible for E and N; record extraversion as E and neuroticism as N,
  higher score = more of the trait. Psychoticism and the Lie scale are
  not used. Ad-hoc items merely attributed to Eysenck remain `E1`.
- **Inventories that are not Big Five or HEXACO** (Freiburg Personality
  Inventory, MBTI, Keirsey) are `E1`, even where one of their scales
  shares a name with a Big Five domain.
- **A single Big Five domain is an eligible exposure** when it is measured
  with a validated scale (a conscientiousness scale on its own, say).
  Single constructs outside the Big Five (grit, proactive personality,
  core self-evaluation) remain `E1`.
- **Attitudes and motivation towards online learning** are not a
  registered outcome. Keep proposing `exclude` `E4` for a report whose
  only outcome is one of these, with every coefficient in `notes`, so
  that the reports can be gathered as an exploratory secondary outcome if
  there are enough of them. ET decides that, not the reader.

### Caveats that are registered decisions

- **Mixed delivery (amendment A5):** the study pools students taught face
  to face with students taught online, for example cohorts before, during
  and after the pandemic, and reports no statistic for the online
  students alone. Then `ft_decision` is `include_with_caveat`, `pool` is
  `no`, and `caveat` says "mixed delivery; no online-only statistic".
  Such a study is in the evidence map and out of the quantitative pool.
  This is the rule applied to Zheng and Zheng (2023) in manuscript v4.
- **No usable statistic (amendment A8):** the association exists but no
  number is reported that can be converted under the rules below. Then
  `pool` is `no` and `caveat` says which statistic is missing. **Authors
  are not contacted.**
- **Overlapping samples:** the report shares its sample with another
  report in this review. Then the larger or more complete report is
  `include` and the other is `include_with_caveat` with `pool` = `no` and
  a caveat naming the other record_id.

## Effect sizes: what to record, and what not to compute

Record what the report says. **Do not convert anything yourself.** The
pooling script applies Peterson and Brown's imputation
(`analysis/pool.py`, `peterson_brown_r`), and a second conversion done
here would be applied twice.

| What the report gives | Where it goes | `effect_size_type` |
|---|---|---|
| A Pearson correlation between a trait and an outcome | `r_O_outcome` … `r_N_outcome` | `r` |
| A Spearman correlation | the same `r_*` fields | `rho` |
| Only a **standardised** regression coefficient | `beta_O` … `beta_N` | `beta` |
| Only an **unstandardised** coefficient (points of grade per point of trait, a logistic b, a Bayesian direct effect) | **leave `beta_*` empty**; put the coefficients, their SEs and the outcome's scale in `notes` | `unstandardised` |
| Only group means and SDs | leave `r_*` and `beta_*` empty, put the means, SDs and group sizes in `notes` | `group_means` |
| A **standardised** path coefficient from a structural model | `beta_*`, and say in `notes` that it is a path coefficient and which other predictors are in the model | `beta` |
| Nothing usable | leave both empty | `none` |

Rules:

- **Sign:** record the sign as printed, for the pole the study measured,
  and set `outcome_direction`. Where a higher outcome score means worse
  performance, as in a German GPA, the printed sign is the opposite of
  the association with achievement; **do not flip it**, set
  `outcome_direction` to `lower_is_better` and the analysis flips it.
  Where the study measured **Emotional Stability** rather than
  Neuroticism, put the value in `r_N_outcome` with the sign **as
  printed** and write `emotional stability (not reversed)` in `notes`.
  Do not flip the sign. The analysis handles the pole.
- **Which outcome:** when a study reports several eligible outcomes,
  take the one highest in the registered order: achievement (GPA, course
  grade, exam or test score, learning performance) first, then
  satisfaction, engagement, LMS behaviour, dropout or persistence. Name
  the chosen one in `outcome_type` and list the others in `notes`.
- **Which achievement measure:** when a study reports more than one,
  take the one that covers the **whole course or programme** (final
  course grade, semester or cumulative GPA, final exam) over one that
  covers a part of it (a quiz average, one assignment, one unit test).
  Where two measures cover the whole course equally, take the one the
  authors call the primary outcome, and otherwise the one reported
  first. Put the other measures' values in `notes` so the choice can be
  changed without re-reading.
- **Which n:** `n_for_correlations` is the n the correlation table is
  based on, which is often smaller than `n_analyzed`. If the table does
  not say, leave it empty and say so in `notes`.
- **Facets:** when only facet-level correlations are reported and no
  domain score, leave `r_*` empty, set `facet_level_reported` to `Y`, and
  put the facet values in `notes`.
- **Several time points:** take the first measurement of the trait and
  the last of the outcome, and say so in `notes`.
- **Several subsamples:** when the report gives no total, record the
  largest subsample and name it in `notes`.
- Round correlations to three decimals, as printed. Never invent a digit
  that the report does not give.
- **`beta_*` holds standardised coefficients only.** A value outside
  roughly -1 to 1 is a sign that the coefficient is unstandardised and
  belongs in `notes` instead. The pooling script would otherwise feed it
  to a conversion built for standardised betas. Manuscript v4's own file
  shows how easily these columns go wrong: its `beta_N` holds the string
  `r` in 25 of 31 rows.

## Fields

`analysis/data_extraction_populated.csv` has 59 columns and one row per
study. Fill these; leave anything the report does not give empty rather
than guessing.

**Required whenever the report gives them**

| Field | Form |
|---|---|
| `first_author` | surname only |
| `year` | four digits, the publication year on the report |
| `country` | where the students were, not where the authors work |
| `journal`, `volume`, `issue`, `pages`, `doi` | as printed |
| `n_total` | **approached or invited**, before any response. When the report gives only responders, leave it empty and put the responder count in `notes` |
| `n_analyzed` | in the analysis the effect sizes come from, after exclusions |
| `age_mean`, `age_sd`, `age_range` | years |
| `pct_female` | 0 to 100 |
| `education_level` | `K-12`, `Undergraduate`, `Graduate`, `Adult`, `Mixed_UG_Grad`, `Mixed_secondary_postsecondary`. Use a `Mixed_*` value, never a bare `Mixed` |
| `sampling_method` | `convenience`, `random`, `stratified`, `purposive`, `snowball`, `whole_course`, `whole_institution` |
| `design` | `cross-sectional`, `longitudinal_2wave`, `longitudinal_3wave` (and so on by the number of waves), `experimental`, `quasi-experimental`. Say the number of waves; a bare `longitudinal` loses it |
| `modality` | `fully_online`, `blended`, `MOOC`, `emergency_remote`, `mixed_delivery`, `not_stated` |
| `modality_subtype` | `synchronous`, `asynchronous`, `mixed`, empty |
| `duration` | weeks, or the term as printed |
| `subject_domain` | the field the students studied |
| `platform_name` | the LMS or platform, as printed |
| `personality_instrument` | the inventory as named, for example `BFI-44`, `NEO-FFI`, `TIPI`, `IPIP-50`, `HEXACO-60` |
| `personality_item_count` | number of items |
| `alpha_O` … `alpha_N` | Cronbach's alpha per trait |
| `outcome_type` | `GPA`, `course_grade`, `exam_score`, `test_score`, `learning_performance`, `performance_self_rated`, `achievement_self_report`, `satisfaction`, `perception`, `engagement`, `engagement_performance`, `navigational_behavior`, `lms_behavior`, `dropout`, `persistence`, `procrastination`. `perception` is for beliefs or attitudes about the course rather than satisfaction with it; `navigational_behavior` for click and page sequences |
| `outcome_instrument` | how the outcome was measured |
| `outcome_reliability` | alpha or equivalent, when the outcome is a scale |
| `era` | `pre-COVID`, `COVID`, `post-COVID`, `mixed` |
| `primary_achievement` | `yes` when the outcome is achievement in the registered sense, `no` otherwise |
| `region` | continent or region |

**Written by this stage, not by v4's form**

| Field | Form |
|---|---|
| `ft_decision` | `include`, `include_with_caveat`, `exclude`, `unclear` |
| `ft_reason` | `E1` to `E7` for `exclude`, empty otherwise |
| `pool` | `yes` only when **all** of: the outcome is academic achievement (`primary_achievement` is `yes` or `partial`), a trait-outcome statistic is reported or convertible, and no caveat keeps it out. `no` otherwise. A study whose only eligible outcome is satisfaction, engagement, LMS behaviour, dropout or persistence is `include` with `pool` = `no`: it belongs to the evidence map, not the primary pool. |
| `outcome_direction` | `higher_is_better` (a grade out of 100, a test score) or `lower_is_better` (a German or Dutch GPA where 1 is best, a rank). Required whenever an `r_*` or `beta_*` is recorded. |
| `caveat` | one short sentence, required when `ft_decision` is `include_with_caveat` |
| `notes` | everything a reader needs to check your numbers |
| `pages_read` | which pages the numbers came from, for example `5-6, Table 3` |
| `text_route` | `text_layer`, `ocr`, or `partial` (ladder step 4) |

**Left empty at this stage**

`study_id` (ET assigns it), `risk_of_bias_score` (a separate step),
`author_email_sent` (always `no`: authors are not contacted),
`inclusion_status`, `author_correction`.

## Output format

One JSON object per record, one per line (JSON Lines), in the same order
as the input, with exactly these keys:

```
{"record_id": "R00034", "ft_decision": "include", "ft_reason": "",
 "pool": "yes", "caveat": "", "text_route": "text_layer",
 "pages_read": "4-6, Table 2", "fields": { ... }, "notes": "..."}
```

`fields` holds the column names above with their values, and leaves out
any column you could not fill. Use JSON numbers for numeric columns and
strings for the rest.

## What the pilot measured (2026-10-28)

The 25 studies of manuscript v4 whose PDF is in hand were read under
version 1 and compared with v4's own extraction.

| | |
|---|---|
| Fields where both have a value | 218 of 257 agree (85%) |
| Kept at full text | 21 of 25; the 4 excluded are the 4 v4 also kept out of its pool |
| In the evidence map | 19 of 24 agree |
| In the quantitative pool, version 1 | 15 of 24 agree |
| In the quantitative pool, version 2's rule | 23 of 24 agree |
| Reports needing OCR | 0 of 25 |

The same 25 were then read again under version 2.

| | version 1 | version 2 |
|---|---|---|
| In the evidence map | 19 of 24 | 20 of 24 |
| In the quantitative pool | 15 of 24 | 23 of 24 |
| `education_level` | 65% | 95% |
| `design` | 88% | 96% |
| Correlation cells agreeing exactly | | 24 of 32 |
| Correlation cells differing by sign only | | 3 |
| Correlation cells differing in value | | 5, all in one study |

The 3 sign-only differences are deliberate: v4 flipped the sign of a
reversed grading scale and of Emotional Stability in its own file, while
this stage records the printed sign and sets `outcome_direction`, leaving
the flip to the analysis. The 5 value differences are all A-01, where a
quiz average was taken and v4 took the grade for the whole course;
version 3's rule on which achievement measure to take settles it.

The one pool disagreement left is A-26 (Wang 2023), which v4 flags as
eligible but for which v4 records no correlation and no beta, so it
contributes nothing to v4's pool either.

`n_total` fell from 78% to 50% agreement because version 2 defines it as
the number approached, while v4's rows hold the number who responded.
Nothing pools on `n_total`, so the divergence is left as it is.

**A data error found in v4's own file:** `beta_N` holds the string `r` in
25 of 31 rows, where a coefficient belongs. `analysis/pool.py` reads it
with `float()` inside a `try`, so the value is silently ignored and the
published numbers are unaffected. The column is wrong all the same.

## Known inconsistency in v4's rows

The 31 rows already in `data_extraction_populated.csv` use a looser
vocabulary than the one above (`face-to-face` and `e_learning` in
`modality`, `Cross-sectional` next to `cross-sectional`, publication eras
in `effect_size_type`). Those rows are **not rewritten**: the conference
reproduction scripts and the published numbers depend on them. New rows
use the vocabulary above, and the analysis normalises both.
