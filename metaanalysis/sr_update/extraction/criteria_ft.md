# Full-text stage: eligibility decision and data extraction

This file is given, unchanged, to every Claude run that reads a full text
and proposes a decision and an extraction. It restates the eligibility
criteria registered on OSF (https://osf.io/e5w47/) and fixes the output
format so that every report is read the same way.

Claude only **proposes**. The reviewer (ET) makes the final decision and
confirms every value. 20% of the full texts are re-read after at least
seven days, as registered.

Version: 1 (2026-10-28). Any change gets a new version number and date.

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
   has it). More than about 2,000 characters over the first three pages
   means there is one.
2. **There is a text layer:** extract it. Tables often lose their
   structure, so read the numbers in reading order and check them against
   the surrounding sentences.
3. **No text layer:** OCR the pages that hold the method, the sample and
   the correlation table. Say that the numbers came from OCR, because a
   misread digit changes an effect size.
4. **Still unreadable:** take what the abstract and any readable part
   give, fill only the fields you can support, and leave the rest empty.
5. **Never** report "could not read it" as the whole answer. Say which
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
| Only a standardised regression coefficient | `beta_O` … `beta_N` | `beta` |
| Only group means and SDs | leave `r_*` and `beta_*` empty, put the means, SDs and group sizes in `notes` | `group_means` |
| Only a path coefficient from a structural model | `beta_*`, and say in `notes` that it is a path coefficient and which other predictors are in the model | `beta` |
| Nothing usable | leave both empty | `none` |

Rules:

- **Sign:** record the sign as printed, for the pole the study measured.
  Where the study measured **Emotional Stability** rather than
  Neuroticism, put the value in `r_N_outcome` with the sign **as
  printed** and write `emotional stability (not reversed)` in `notes`.
  Do not flip the sign. The analysis handles the pole.
- **Which outcome:** when a study reports several eligible outcomes,
  take the one highest in the registered order: achievement (GPA, course
  grade, exam or test score, learning performance) first, then
  satisfaction, engagement, LMS behaviour, dropout or persistence. Name
  the chosen one in `outcome_type` and list the others in `notes`.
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
| `n_total` | enrolled or approached |
| `n_analyzed` | in the analysis the effect sizes come from |
| `age_mean`, `age_sd`, `age_range` | years |
| `pct_female` | 0 to 100 |
| `education_level` | `K-12`, `Undergraduate`, `Graduate`, `Adult`, `Mixed` |
| `sampling_method` | `convenience`, `random`, `stratified`, `purposive`, `snowball`, `whole_course`, `whole_institution` |
| `design` | `cross-sectional`, `longitudinal`, `experimental`, `quasi-experimental` |
| `modality` | `fully_online`, `blended`, `MOOC`, `emergency_remote`, `mixed_delivery`, `not_stated` |
| `modality_subtype` | `synchronous`, `asynchronous`, `mixed`, empty |
| `duration` | weeks, or the term as printed |
| `subject_domain` | the field the students studied |
| `platform_name` | the LMS or platform, as printed |
| `personality_instrument` | the inventory as named, for example `BFI-44`, `NEO-FFI`, `TIPI`, `IPIP-50`, `HEXACO-60` |
| `personality_item_count` | number of items |
| `alpha_O` … `alpha_N` | Cronbach's alpha per trait |
| `outcome_type` | `GPA`, `course_grade`, `exam_score`, `test_score`, `learning_performance`, `performance_self_rated`, `satisfaction`, `engagement`, `lms_behavior`, `dropout`, `persistence` |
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
| `pool` | `yes` when the study can enter the quantitative pool, `no` otherwise |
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

## Known inconsistency in v4's rows

The 31 rows already in `data_extraction_populated.csv` use a looser
vocabulary than the one above (`face-to-face` and `e_learning` in
`modality`, `Cross-sectional` next to `cross-sectional`, publication eras
in `effect_size_type`). Those rows are **not rewritten**: the conference
reproduction scripts and the published numbers depend on them. New rows
use the vocabulary above, and the analysis normalises both.
