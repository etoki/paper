# Decisions that are the author's, not Claude's

Written 2026-10-28, after reading 163 full texts under criteria_ft.md version 3.
Claude proposes; the judgement is ET's. Each record's `notes` column in
`extraction_ft.csv` holds the figures needed to change a call without
re-reading the PDF.

## 1. Does a validated measure of fewer than all five traits meet the exposure criterion?

`screening/criteria.md` excludes "single-trait measures" while listing the five
domains as eligible exposures, so it can be read either way. **Evidence from v4's
own extraction**: study A-11 in `analysis/data_extraction_populated.csv` has
`personality_instrument` = `BFI_C_only` and `r_C_outcome` = -0.39, and it is in the
pool. On that reading the exclusion means single constructs outside the Big Five
(grit, proactive personality), and a Big Five domain on its own is eligible.
Claude's proposals follow that reading.

Records in the proposed pool carrying fewer than five traits (11):

| record_id | traits with a value | n | first author |
|---|---|---|---|
| R00019 | C | 226 | COVID-19's impact on learning processes in Aus |
| R00052 | OC | 542 | Assessing the Utility of an Online Adaptive Le |
| R00065 | C | 84 | The Impact of Learner Characteristics on Learn |
| R00105 | C | 96 | The Effect of Individual Motivation and Cognit |
| R00663 | O | 93 | A Study on the Effect of Online Course Adaptab |
| R01144 | EN | 142 | Impact of satisfaction, personality and learni |
| R01284 | CN | 644 | The role of adaptability on students’ response |
| R02051 | C | 438 | Deadlines don't prevent cramming: Course instr |
| R05874 | O | 76 | The Impact of Personality Characteristics on O |
| R06275 | C | 83 | IT TAKES A VILLAGE DURING THE PANDEMIC: PREDIC |
| R08643 | C | 139 | A model of personal factors promoting the succ |

Some of these measured only that domain; others measured all five and printed a
coefficient only for the significant ones. The `notes` column says which.

If ET reads the criterion the other way, the records that measured a single domain
leave the pool and become exclude E1, and several currently excluded E1 records
(single-domain measures) stay excluded, so the change is one-directional.

## 2. Is an attitude towards the delivery mode an eligible outcome?

This is an inconsistency inside Claude's own rules, not in the registration:
`criteria_ft.md`'s `outcome_type` vocabulary includes `perception`, while
`criteria.md`'s E4 lists only achievement, satisfaction, engagement, LMS
behaviour, dropout and persistence. Reports whose only outcome is an attitude
towards online learning were proposed `exclude` E4, with every coefficient kept
in `notes`: R06412 (Randler 2014, n=769, distance-learning willingness and
anxiety, all five traits), R06467 (Rimasiute-Knabikiene 2026, e-learning
motivation), R06004 and R06871 (Novikova, attitudes to digital educational
technologies), R06865 (Kashirsky 2024, attitudes to digitalization), R06806
(Alshareef 2026, intrinsic motivation, proposed include_with_caveat).

Records already coded `outcome_type` = perception (8): R00077, R00130, R05761, R06243, R06291, R06412, R06806, R08568

## 3. Duplicate records and conflicts

`extraction/check_overlap.py` lists these; run it after any new batch.

- **R00019 / R00175** (Eckley 2023), **R00060 / R08560** (Blau 2017),
  **R05899 / R08568** (Bhagat 2019): the same paper under two record_ids,
  because `dedup()` missed the pair and the same PDF was filed under both.
  The twin is marked `include_with_caveat` with `pool` = no so the study counts
  once. R00019 and R00175 were both read as include/pool=yes independently.
- **R00126 / R06243** (Baker 2019): the two readings disagree,
  include_with_caveat against exclude E1, on exactly the question in section 1.
- **R02253 / R02504** (Matcha 2020), **R02248 / R07063** (Nakayama 2017),
  **R06024 / R06152** (Baruth 2023): same author and year, different record_ids,
  none of them in the pool, so no double counting; ET may still want one row each.

## 4. PDFs that are not the report

Two files were the wrong paper, both found by reading the full text:

- `P05.pdf` was filed as R02570 but is Aretoulis et al., INTED2024, which is in no
  record. Moved to `fulltext/wrong_paper/`; R02570 is unread and back on the list.
- The Research Square preprint filed as R05708 is R00042 (Code, Zap & Ralph).
  Moved to `pdf/R00042.pdf` and read as R00042; R05708 is unread.

Four PDFs hold only part of the report, listed in `fulltext/incomplete.csv`:
R02564 (front matter), R00707 (Springer landing page), R03636 (ProQuest preview),
R07289 (working-paper cover). All four are proposed `unclear`.


## 5. Added 2026-10-29 (49 more full texts, ft_037-043)

- **Pool**: one more study, R08191 (Petska 2006, hybrid PSI introductory
  psychology, NEO-FFI, course grade; C .145 and E .055 only). R06279 (a BA
  thesis) was proposed pool = yes by its reader and set to no by Claude:
  its setting is a one-off 6-minute video or text task, which is the same
  reason R00060 and R01434 are out of the pool. The r values are in place.
- **Outcome question (section 2)** now also covers R08245 (Fink 2015, MUSIC
  motivation only), R08579 (Koay & Poon 2022, cyberslacking only) and
  R08564 (transactional distance only), all proposed exclude E4 with the
  values in `notes`.
- **Wrong paper, third case**: the file placed as R08605 is Yuning Hao
  Suresh et al. 2022 (Journal of Education 5(5)), not Suresh, Vishnu Priya
  & Gayathri 2018. Same surname, similar title, different paper, and in no
  record. Moved to `fulltext/wrong_paper/`; R08605 is unread.
- **Same experiment, four records**: Blau, Weiser & Eshet-Alkalai's n = 76
  experiment appears as R00060, R01434, R08560 (a duplicate record of
  R00060) and Study 1 of R08588. None is in the pool, so nothing is
  counted twice, but the map should show it once.
- **Incomplete files**: eight more, now twelve in `fulltext/incomplete.csv`.
  Two of the new ones look eligible and are worth fetching first: R06436
  (Santo 2001, online writing course, NEO-FFI and final grade, correlation
  tables on pp. 127-130) and R07354 (Lara 2013, Second Life game, BFI).
- **A sixth way to lose minus signs**: R08579's and R08636's tables carry no
  minus character at all in the text layer, and the rendered page shows
  them. Both readers caught it by checking a value the text calls negative
  (step 4 of the ladder), which is the step that exists for this.

## 6. Added 2026-10-29, second round (62 more full texts, ft_044-051)

66 PDFs placed; 62 read (the other four are proposed exclude at the
title/abstract stage). Two new proposals for the pool, so 36 in all:

- **R03790** (Ayalon 2023): Israeli grades 7-12 on Zoom during the 2021
  closure, BFI-44 Hebrew, n = 251. The outcome is a single self-rated item
  for 2020 achievement (1-3). The n is inferred from F(1, 247); Table 5
  gives none. The N value, -.19, was confirmed on the rendered page because
  the right-to-left layout splits the sign from the number.
- **R01616** (Idrizi 2018): no whole-sample correlation, only four tables
  of 35 students each (the same 70 students in two courses). Table 4 (course
  1, group A) is recorded; the other three are in `notes`. The instrument
  is never named, and the fifth trait is labelled only "Emotional", so the
  sign of r_N needs your reading. Pooled only if you accept an unnamed
  instrument.

Borderline calls worth a look:

- R02009 (Ong 2026): BFI, NUS first-years in on-campus courses that all
  use Canvas. Proposed E2; if LMS-supported campus courses count, it is
  include_with_caveat with pool = no (group means only).
- R03625 (Bassili 2006): mixed sections; the outcome is the share of
  lectures watched online. include_with_caveat, pool = no; E4 if that is
  not an eligible behaviour.
- R04747 (FPI, Freiburg inventory), R02742 and R03668 (Karahoca, the same
  n = 116 sample in 2009 and 2013, an unnamed four-factor survey): E1.
- R05757 (Liang 2025, BFI-2, online language course, n = 1015) and R05881
  (Ku 2022): proposed E4 because the outcomes are strategies, motivation
  and attitudes. These join section 2's outcome question; values in
  `notes`.
- R05721 (desktop VR in a lab): E2 unless desktop VR counts as online.
- Many classics now downloaded (Komarraju 2011, Noftle 2007, Paunonen 2001,
  Lounsbury 2003, Chamorro-Premuzic 2003, and others) are campus studies
  that never name a delivery mode: E2 under criteria v3.

Files:

- R03617 is IGI Global's two-page preview, now in `fulltext/incomplete.csv`
  (13 rows).
- Six files matched no record and were moved to `fulltext/not_in_records/`:
  Huang 2023 (peer feedback and burnout), Fernando 2024 (MJSSH), Tshering &
  Wangchuk 2026, Lewohl 2023, Ratnapala (data mining), Weber (Kansas
  transfer students).
- A seventh way to lose minus signs: R05821's text layer prints the minus
  as the digit 2 (`2.202` for -.202). It was an exclude, so no value is
  affected, but criteria_ft.md should list it.

## 7. ET's answers (2026-10-29)

The theme, in ET's words: online learning (recorded or distance) puts the
learner outside the room, where the environment controls behaviour less
than a timetabled class does. The review asks whether personality shows
different effects there than in ordinary learning settings.

| Question | Answer | Effect |
|---|---|---|
| R01616, instrument never named | exclude E1 | pool 36 -> 35 |
| R02009, campus course with an LMS | face-to-face, exclude E2 | none |
| R05721, desktop VR in a lab | exclude E2 | none |
| R03625, chosen or hybrid delivery | in scope; no achievement statistic, so map only | none |
| R04747, Freiburg Personality Inventory | not Big Five, exclude E1 | none |
| (a) a single Big Five domain | eligible | the 11 records of section 1 stay; R00126 / R06243 (Baker 2019) should be read the same way |
| (b) attitude / motivation outcomes | allowed if there are enough studies to say something | see below |

The per-record answers are in `et_decisions.csv`, which
`merge_extractions.py` reads, so they survive a rebuild of the sheet. The
rules are in `criteria_ft.md` version 4.

**(b) How many studies there are.** Online or distance setting, Big Five
measured, and the only outcome an attitude or motivation:

- Attitude to online learning or to digital technology (7): R05899
  (Bhagat 2019), R06412 (Randler 2014), R05757 (Liang 2025), R06004 and
  R06871 (Novikova), R06865 (Kashirsky 2024), R07432 (Austria 2020).
- Motivation (3): R06467, R05881, R08245. R06806 is hybrid (A5).
- One study each: burnout (R06276), need satisfaction (R07229), e-learning
  autonomy (R08563), cyberslacking (R08579), test anxiety (R00076 and
  R01797, one sample), TPACK (R06127), knowledge sharing (R06295), stress
  (R07179).

The registration analyses a secondary outcome only if k >= 10 per
outcome x trait and reports it narratively otherwise. Attitude is the one
group worth adding; with seven studies now it would be reported
narratively. The draft amendment is `../osf_amendment2_fields.md`
(Amendment 2), which ET registers on OSF.

The registration already allows (a): Measured variables says each study
must report "at least one of the following traits". It also still says
ambiguous eligibility is settled by contacting the author; Amendment 2
replaces that, since Amendment 1 stopped author contact only for missing
statistics.

## 8. Records ET has accepted (2026-10-29)

ET: a record checked in the hand-download sheet is ET's judgement, and a
proposal to include it is accepted. 77 such proposals (include or
include_with_caveat) were added to `et_decisions.csv`, with the five
decisions of section 7: 82 in all. Of the 35 in the pool, 28 are now ET's.

Accepted later the same day (ET: "7本も採用"), so all 35 are ET's:
and never passed through the sheet (7): R00019, R05720, R06854, R06897,
R07273, R08635, and R08191 (placed by hand but not checked). Proposed
excludes are not covered by this acceptance.

## 9. Third round, 2026-10-29 (84 full texts, ft_052-062; R02564 re-read)

New in the pool, all checked in the sheet and so accepted: R06217
(Schniederjans & Kim 2005, fully web-based, n = 260), R07081 (Nakayama
2019, fully online, n = 79), R06069 (Orvis 2011, a 55-minute e-learning
module taken at home within a face-to-face course; borderline under B2,
worth a look). 38 in the new pool, all ET's.

Worth a look:
- R06217 / R06218 (Schniederjans & Kim 2005 and Kim & Schniederjans 2004):
  same authors, course and inventory; R06218 is out of the pool, so no
  double counting.
- R07081 / R07040 / R00073 (Nakayama): R07040 is very likely R07081's
  first-term sample; both R07040 and R00073 are out of the pool.
- R05991 (Rodrigues, Rose & Hewig 2022) is a PsyArXiv preprint, E7.
  Eligible otherwise (r_C = -.228, n = 260); a published version would
  enter the pool.
- R02564, now complete (184 pp.): MBTI only, a lab session; E1.

Files:
- R07066: the file was Nakayama et al., EJEL 14(1) 2016, not the 2021
  chapter. Moved to `fulltext/wrong_paper/`; R07066 is unread.
- R06363: two pages of twenty; added to `fulltext/incomplete.csv`.
- lievens2002.pdf was first placed as R07970 (an encyclopedia entry with a
  short title) and moved to R06188.
- Not in any record, moved to `fulltext/not_in_records/`: an encyclopedia
  volume (nakayama2012 (1)), an IEEE magnetics paper (nakayama2019 (1)),
  and a zip of five Clinical Simulation in Nursing 2025 articles.
- Two more ways to lose the minus sign: `¡` (R07146) and `)` (R06823).

## 10. Priority-1 round, 2026-10-29 (33 full texts, ft_063-067)

New in the pool, checked and so accepted: R07555 (Bourrouk 2021,
emergency-remote English course, conscientiousness only, FFM 8 items,
beta_C = .140 from a model with SRL, self-reported final mark). Its first
term began face to face before the March 2020 switch; worth a look. 39 in
the new pool, all ET's.

Map only: R07599 (Alderson 2022 thesis, BFI-2 and cumulative GPA, a 2019
cohort taught partly remote; mixed delivery, A5).

Worth a look: R07993 (Rivers 2022, fully online, IPIP; outcome is the
rating of online-education affordances, proposed E4 as an attitude; if
read as satisfaction it is map only). R07370 is a one-page repository
cover; added to `fulltext/incomplete.csv`.

## 11. Priority 1 and 2 round, 2026-10-30 (8 full texts, ft_068)

All 8 proposed exclude; the pool is unchanged at 39 (all ET's).
- E2 (no online instruction): R07186 Wu 2025 (Fall 2021 return to campus;
  BFI-10 N as a control, engagement only), R07712 Tabak 2009 (no delivery
  mode named), R07978 Azeem 2025 (GenAI use on campus degrees), R08456
  Naqshbandi 2017 (Facebook use), R08486 Cao 2020 (campus English course;
  published 2020, the record says 2019).
- E1: R07851 Tang 2025 (no personality measure), R08550 Soto 2022 (the GPA
  study measured BESSI skills only).
- E4: R08041 Zheng 2018 (two-page data-set paper).

Worth a look: R07186, if the Fall 2021 return term is read as hybrid it
would be engagement only and map only.

Not in any record, moved to `fulltext/not_in_records/`: Bakar et al. 2023
(IJARBSS, Malaysia), which is not R07999 (Isha 2024, AIP).

## 12. Mostly priority-3 round, 2026-10-31 (73 full texts, ft_069-078)

All 73 proposed exclude (E2 66, E1 7); the pool
is unchanged at 39 (all ET's). Almost all are face-to-face personality and
achievement studies from 1932-2008 (school or campus), none mentioning any
online delivery. Priority 3 had 73 read and 0 eligible, as before (now 0 of
159 read in that tier).

E1 calls that apply the 2026-10-29 rulings (non-Big Five inventories):
R07660 (self-made EPTSLOQ), R07902 (Hogan HPI, three scales), R08104
(Colgate Schedule), R08116 (ABLE), R08221 (JEPI), R08272 (PRF-derived
factors), R08316 (EPQ and CPI). Each would also be E2. R07178 (Nursupiamin
2025, OCR) is E2 with an unnamed 20-item instrument.

Worth a look:
- R08316 Steel 2001: an 11-week computerised self-paced PSI course, worked in
  campus labs with proctored quizzes; E1 (EPQ) settles it either way.
- R08091 Bartone 2002: NEO analog indicators built from background items,
  military leader ratings; E2, and also E1/E4.

File fixes: defruyt1996.pdf was placed as R07970 (encyclopedia entry, short
title, like lievens2002) and moved to R08132. Six files with no DOI in the
text layer were placed by hand (`place_pdfs.py`). Second copies of hirsh2008
and lievens2002 went to `fulltext/already_placed/`. Several bibliographic
years differ from the PDFs (print vs online); the PDF year is in the notes.
Minus signs lost in R08095, R08100, R08124, R08147, R08149, R08172, R08272,
R08316 (only notes values, none pooled).

## 13. Priority-3 round, 2026-11-02 (50 full texts, ft_079-085)

All 50 proposed exclude (E2 49, E1 1); the pool is unchanged at 39 (all
ET's). All are face-to-face school or campus studies; "online" appears only
as the way a questionnaire was given or in publisher lines. Priority 3 has
now had 209 read and 0 eligible.

E1: R08390 Edwards 2004 (Hogan HPI School Success scale only).

Placed by hand: hair2003.pdf (R08398, non-ASCII hyphen in the title) and
reddock2011.pdf (R08362, title broken in the text layer). R08374 and
R08378 (same authors, Gymnasium grades 11-12, identical age statistics) may
share a sample; both excluded. Minus signs lost in R08363 (digit 2), R08374
and R08430 (`/C0`).

## 14. Last round, 2026-11-02 (42 full texts, ft_086-091)

All 42 proposed exclude (all E2); the pool is unchanged at 39 (all ET's).
All are school or campus studies; "online" appears only as the way a
questionnaire was given, in publisher lines or in references. With this
round every record on the hand-download list is either read, unavailable
or a duplicate: priority 3 has had 251 read and 0 eligible.

Duplicate missed by dedup: R08439 is R08368 (Čuljak & Mlačić 2014; R08439's
title carries the Croatian subtitle). The PDF was copied to R08439 as with
earlier twins; both read, both E2.

Placed by hand: 2397.pdf (R08478, "&" for "and" in the title). Maltsev2021-1.doc
was dropped again; it is R08643, already read (ft_015), so the PDF was
rebuilt from the same .doc with no change. A_Personality-Aware_Agentic_AI
(Andalusia et al., a systematic review) matches no record and went to
not_in_records/.

Points for ET to check (none changes a decision):
- R08451: method says 235 students, the gender split and abstract give 253;
  253 recorded.
- R08487: personality is a set of items from a national well-being survey
  (A 2, C 3, ES 3 items) checked against the BFI in an appendix; E1 is also
  arguable, E2 comes first.
- R08433: "Neuroticism" correlates .709 with core self-evaluation, so it is
  probably scored as emotional stability.
- Text-layer damage: minus as `/C0` (R08431, R08433), "=" as "00" (R08524)
  and "¼" (R08557).

Given up after the author tried every route (Check = 1, no PDF):
R08462, R08495, R08497, R08523, R08555, added to fulltext/unavailable.csv.

## 15. ET's answers (2026-11-02)

| Question | Answer | Effect |
|---|---|---|
| R06069 Orvis 2011, one 55-minute e-learning module at home within a face-to-face course | a single online session is not online learning; exclude E2 | pool 39 -> 38 |
| R07555 Bourrouk 2021, emergency remote term that began face to face | in scope, kept | none |

Amendment 2 (B2) names only "a single laboratory session"; the R06069
ruling reads it as covering a single session wherever it is taken. Recorded
in `et_decisions.csv`.

ET (2026-11-02): every record with Check = 1 in the hand-download sheet has
been checked. Where no complete copy was obtained, ET confirmed only that it
cannot be obtained; the report itself was not reviewed. Recorded in
`et_decisions.csv`: 414 proposals accepted (exclude 409, include 1,
include_with_caveat 4) and 15 `unclear` records whose PDF is incomplete or
another paper, as not assessable (B3). 531 of 668 are now ET's; the pool is
38.

Not covered (not in the hand-download sheet, fetched automatically): 137
proposals (exclude 100, include 11, include_with_caveat 23, unclear 3), all
pool = no.

Left as accepted but in conflict with section 7 (a): R06243 (Baker 2019) is
E1 as a single-trait measure, while R00126, the same study, is
include_with_caveat. Neither has an achievement outcome, so the pool is
unaffected.

## 16. The rest (2026-11-02): every proposal is now ET's

The 137 reports fetched automatically (never on the hand-download sheet)
were listed for ET in the sheet's `auto_fetched_check` tab, with what to
check per proposal type. ET accepted the recommendations:
- the proposals as they stand, except
- five attitude studies proposed E4 (R06004, R06865, R06871, R07432,
  R06412) and, among the sheet records, R05757: attitude towards online
  learning or digital technology is the secondary outcome added in
  Amendment 2 (B1), so they are `include`, pool = no (evidence map,
  attitude, reported narratively), like R05899. That makes the seven
  attitude studies of section 7.
- R06243 (Baker 2019): `include_with_caveat`, pool = no, under section 7
  (a); R00126 is the retained record of the same study.
- R05761 stays E1 (instrument never named); R06467 stays E4 (motivation
  only, not added by Amendment 2).
- the three `unclear` (R00707, R01507, R07289) are not assessable (B3).

ET's decisions now cover all 668 reports: include 63, include_with_caveat
80, unclear 18, exclude 507 (E2 286, E1 179, E4 25, E5 8, E6 5, E7 4).
Pool = yes: 38 new.

## 17. Single-domain records read before the 2026-10-29 ruling (2026-11-02)

ET asked whether any E1 used a five-factor instrument under another name.
Three records had been excluded as single-trait measures, under the rule
in force before section 7 (a), and then accepted as proposed. Corrected:
- R00852 (Daud 2025): IPIP-based conscientiousness, fully online master's
  programme, GPA, r = .157, n = 505. `include`, pool = yes. Pool 38 -> 39.
- R08600: N scale only of a five-factor inventory, emergency remote; no
  statistic for achievement. `include_with_caveat`, pool = no.
- R03379: conscientiousness scale after MacCann; outcome is perceived
  usefulness of ICT. Stays excluded, reason E4 instead of E1.

Left as they are (E1, and each also fails E2, so the pool is unaffected):
Hogan HPI (R07902, R08390), PRF scales summed into Costa & McCrae factors
(R08272), BFI-2 not linked to an eligible outcome (R08550).

Open, ET's call: Eysenck (EPI/EPQ) extraversion or neuroticism is E1 as a
non-Big-Five inventory. In online settings this affects R01721 (NOUN
distance learning, EPI extraversion, r = .32 with achievement in the text),
R03043 (group means only) and R00713 (no trait statistic).

## 18. Eysenck extraversion and neuroticism (2026-11-02)

ET: Eysenck E and N count as Big-Five-aligned scales. Written into
`criteria_ft.md` version 5, with the single-session ruling of section 15.
R01144 (JEPQR-S) was already in the pool, so this also makes the earlier
decisions consistent.

| Record | Before | Now |
|---|---|---|
| R01721 Ogidan 2012, NOUN distance learning, EPI E, GPA | E1 | include, pool yes (r_E = .32, n = 500, Table 1 read from the rendered page) |
| R03043 Zoom vs Google Classroom, EPI E groups | E1 | include_with_caveat, map (group results only) |
| R00713 blended, EPI E used to balance arms | E1 | include_with_caveat, map (no trait statistic) |
| R08316 computerised PSI course in campus labs, EPQ | E1 | E2 |
| R08221 1966 primary schools, JEPI | E1 | E2 |
| R05912 Persian, R02623 Russian | E1 | E6 |

R00022 and R06900 stay E1 (ad-hoc items, not an Eysenck inventory).
Pool: 40 new.

**Registration.** Amendment 2 (B2) says inventories that are not Big Five
or HEXACO are excluded even when a scale shares a name with a Big Five
domain. This ruling departs from that wording, so it has to be reported:
either as a further amendment on OSF before the synthesis, or as a
deviation in the paper. The original registration's wording ("Big-Five-
aligned scale with published psychometric properties") is the basis.

## 19. Consistency check against the rulings (2026-11-02)

Every decision was checked against the 2026-10-29 rulings, Amendment 2 and
criteria_ft.md v5, since many reports were read before them. Changed (ET
accepted the recommendations):

| Record | Before | Now | Why |
|---|---|---|---|
| R05936, R06979 | E4 | include, map | intention to adopt online learning = willingness (Amendment 2, B1) |
| R07993 | E4 | include, map | rating of online-education affordances = attitude |
| R06026 Patitsa 2021 | include, map | E1 | instrument neither named nor sourced (as R06037, same sample) |
| R00060, R01434, R08560, R08588 (Blau) | map | E2 | single lab session of videoconferenced teaching |
| R01075 | map | E2 | one lecture video watched in a lab |
| R03949 | include, map | E2 | campus module that uses Blackboard |
| R01116 | map | E2 | lecture-based campus courses; e-learning only alongside |
| R06428 | map | E2 | campus courses with iMoodle, never called online |

R07550 (virtual TA within one course, delivery not stated) stays in the map.

Attitude studies are now ten: R05899, R05757, R06004, R06865, R06871,
R07432, R06412, R05936, R06979, R07993. No trait reaches k = 10 (R07432
gives no trait statistic; R05936 reports N and O only), so attitude is
reported narratively, as registered.

Checked and unchanged: all 40 pool records name or source a Big Five,
HEXACO or Eysenck instrument and are online, blended, emergency remote or
MOOC; R02051 (mixed cohorts) reports an online-only value; no overlap pair
has both records in the pool; no hybrid or student-chosen course was
excluded as E2.

ET's decisions now: include 66, include_with_caveat 76, unclear 18,
exclude 508 (E2 296, E1 170, E4 23, E5 8, E6 7, E7 4). Pool = yes: 40 new.

## 20. Manuscript v4's 25 known studies (2026-11-02)

Amendment 1 (A3) registers that the 37 reports assessed at full text for
manuscript v4 keep their recorded decisions. The 25 of them that the new
search found (ft_pilot batches) are now in `et_decisions.csv` with ET's v4
decision carried over, so every report in the review sits in one table.
A-15 (Elvers 2003) was not found by the new search; it keeps its v4 pool
decision and is reported as identified through other methods (prior
review). A-27, recorded `PDF_unavailable` in v4, was never assessed there;
its PDF is now in hand and it is treated as new (include, map:
engagement only).

Consistency check: the same 25 were re-read under criteria_ft.md v5
(ft_092-095). The v5 proposals reproduce the v4 pool exactly (8 of 8
pooled, 17 of 17 not pooled). Differences are in map categories only:
R06776 (A-13) and R05900 (A-20) would be E2 and E1 under v5; R05899
(A-18) was proposed E4 but is an attitude study (Amendment 2, include,
map); R05745 (A-05) include rather than overlap. v4 decisions stand.
Readers' flags for ET, none changing a decision: R00007 (ET's own study,
recorded-lecture app used at home by school pupils; COI sensitivity as
registered), R00025 (composite platform score), R00067 (procrastination
only, map), R06231 (b = 0.27 of unknown standardisation).

Pool: 40 new + 8 v4 in this table + A-15 = 49.

## 21. Citation round 2, first full texts (2026-11-02, ft_096-097)

The 8 records proposed include at title/abstract in round 2 (ET: Check=1
in the r2_candidates tab) plus R08696, a maybe whose PDF ET downloaded
with them. 9 PDFs placed by place_pdfs.py (R14021 from the author's
.docx via textutil + PyMuPDF). All read from the text layer.

Proposals: include 2 (R14643 pool yes; R13239 pool no, satisfaction
only), include_with_caveat 3 (R12619 A5, R14642 A5, R14021 A8: the
reported beta, SE, CI and R2 contradict each other), exclude 4 (E2:
R10253, R10321, R12686, R08696).

For ET:
- R10253 / R10321 (Altanopoulou, wiki tasks): proposed E2 because the
  wiki assignment is a two-week part of a campus course. The journal is
  International Journal of Distance Education Technologies and the
  discussion calls it an online learning environment. If ET overturns,
  R10253 is the main report (four studies, N = 368 pooled r in notes)
  and R10321 is the same 85 students as its study 2 (overlap caveat).
- R12619 (Raemy 2025): lecture given face to face and also as a
  recording; treated as student-chosen delivery (A5). E2 if read as a
  campus course with an LMS.
- R13239 (Yanez 2023): flipped classroom treated as blended, as for
  R05720 and R06430; the authors say the face-to-face class was not
  replaced.
- R14643 (Burton 2010): modality fully_online as for R00665, from
  "distance education mode" only. Same author, university, course and
  IPIP-50 as R00665 (2006, n = 97) and R01189 (2008, n = 177); R14642
  (no year in the PDF, n = 198 mixed) too. Overlap between these
  samples cannot be ruled out from the PDFs; the reader could not check
  it. ET to decide whether R14643 and R00665 both stay in the pool.
- R14642: abstract says neuroticism predicts GPA negatively, table gives
  ES-GPA r = .06 n.s.; pool no anyway (mixed sample).

ET accepted all 9 as proposed (2026-11-02). Pool: 49 in this table (40 new + R14643 + 8 v4) + A-15 = 50. R14643 enters the JBI list.
