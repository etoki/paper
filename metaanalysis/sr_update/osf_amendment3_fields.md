# OSF に入れる文面（Amendment 3、案）

2026-11-02 の常盤の判定（C1〜C3）と、2026-12-30 に足すと決めた分析（C4、C5）を、登録に反映するための修正。英語のブロックを OSF の該当欄の**先頭**に足す。Amendment 1・2 のブロックと元の文面はそのまま残す。

## 日本語の要約（登録するのは下の英語部分だけ）

- **変えること（1）**：アイゼンクの外向性と神経症傾向（EPI、EPQ、EPQ-R と子ども版）を、Big Five に揃った尺度として認める。
  - Amendment 2 の B2 は「Big Five / HEXACO でない目録は、尺度名が同じでも除外」としていた。今回の判断はこの文言と食い違うので、届け出る。
  - 根拠は、元の登録の「心理測定的な性質が公表されている、Big Five に揃った尺度」という文言。
  - 精神病傾向と虚偽尺度は使わない。アイゼンクの項目を借りただけの自作尺度は、これまでどおり除外。
  - 感度分析として、アイゼンクの尺度の研究を除いた結果も外向性と神経症傾向で報告する。
- **変えること（2）**：「実験室での1回だけの使用はオンライン学習ではない」を、場所を問わず「1回だけのセッション」に広げる。自宅で1回受ける e-learning 教材も対象外にする。
- **はっきりさせること**：Amendment 2 の態度の定義にある「意欲」には、オンライン学習を採り入れる意思も含める。定義の当てはめであって、変更ではない。
- **足すこと（1）**：成績の測り方による感度分析（C4）。主分析は登録どおり、自己申告の成績も含める。
  - 成績の出どころを3つに分ける：記録された成績、自己申告の点数・GPA、自己評価（「よくできた」「学べた」など）。
  - 感度分析1は自己評価を除く。感度分析2は自己申告の点数・GPA も除く。
- **足すこと（2）**：対面との比較の方法（C5）。RQ2 で「既存のメタ分析と比べる」と登録したが、検定の方法が決まっていなかった。
  - 主な基準は Chen ほか (2025)。大学生だけが対象で、補正前の r を報告し、伝統的な高等教育の場に限っている。成績は点数・試験・GPA で測ったものに限っているので、こちらも自己評価を除いた値で比べる。
  - 副次の基準は Mammadov (2022) の補正前の r。
  - 差の検定に加えて同等性の検定（幅 ±.10）を行う。「有意差がない」だけでは「同じ」とは言えないため。
- **正直に書くこと**：C1〜C3 は、668本の全文を読み、判定を終えたあとに決めた。C4 と C5 は、同じテーマのメタ分析 Chai ほか (2026) を読んだあとに決めた。統合はまだ走らせていない。
  - 影響した記録と係数は、決めた時点で見えていた。統合に入ったのは R01721 の1本（外向性、r = .32、n = 500）、外れたのは R06069 の1本。
  - 態度の研究は10本になったが、どの特性も k ≥ 10 に届かないので、登録どおり記述で報告する。

**OSF での入れ方**：Amendment 1・2 と同じく、Update から新しい版を作る。

| OSF の欄 | 足す内容 |
|---|---|
| Analysis Plan → Data inclusion and exclusion | C1、C2、C3 |
| Analysis Plan → Other planned analysis | C4、C5 |

**登録前に常盤さんが決めること**:
- [ ] 日付。下の文面は 2026-12-30 にしてある。登録する日に合わせて直す（3か所）。
- [x] 同等性の幅は ±.10（C5）。2026-12-30 に常盤が決定。結果を見てからは変えない。
- [x] 成績の出どころの分類（下の表）。2026-12-30 に常盤が承認。1本ごとの一覧は `extraction/achievement_source.csv`。
- [ ] A-15（Elvers 2003）を統合から外すか。承認のあとに見つかった誤り。v4 で統合した C = .41、N = −.38 は、成績ではなく先延ばしの指標との相関（161ページ、オンライン群 n = 21）。成績との相関は論文に載っていない。Amendment 1 で v4 の判定を引き継ぐと登録したので、外すならこの修正に書く。
- [x] アイゼンクの尺度を除いた感度分析を外向性と神経症傾向で報告する（2026-11-02 決定、C1 の最後の一文）。

**成績の出どころの分類**（Claude が抽出記録の `outcome_instrument` から案を作り、常盤が承認。統合候補50本）

| 分類 | 本数 | 記録 |
|---|---|---|
| 自己評価 | 12 | R00019 Eckley、R00487 Liu、R00663 Zhou、R01284 Syed Abdul Mutalib、R03790 Ayalon、R05724 Kaspar、R05949 Quigley、R06233 Li、R06257 Tavitiyaman 2022、R06745 Besser、R06854 Tavitiyaman 2021、R06897 Kartal |
| 自己申告の点数・GPA | 6 | R00034 Siddiquei、R00852 Daud、R05874 Shiell、R05973 Rodrigues、R07555 Bourrouk、R08573 Myronidou |
| 出どころを要確認 | 3 | R00665 Burton 2006、R08569 Tabe Bordbar、R14643 Burton 2010（抽出記録に、名簿か自己申告かの記載がない） |
| 記録された成績 | 28 | 残り |
| 保留 | 1 | A-15 Elvers（成績との相関がない。上の確認事項） |

R00019 は「取れると思う最高の成績」の予想なので、自己評価に入れた。

---

## Justification（修正理由の欄）

```
Amendment 3 (30 December 2026): two changes to the operational definitions of Amendment 2 (B2), one clarification of the attitude outcome (B1), and two added analyses (a sensitivity analysis by source of the achievement measure, and the method for the comparison with face-to-face meta-analyses registered as RQ2).

When all full texts had been read, the decisions were checked against the operational definitions of Amendment 2. Two cases were not settled by them, and one ruling of Amendment 2 was found too narrow for the review's question:
- Eysenck inventories. Amendment 2 excluded inventories that are not Big Five or HEXACO. The original registration admits a Big-Five-aligned scale with published psychometric properties, and Eysenck's extraversion and neuroticism scales are aligned with the Big Five domains of the same names. One included study already used an Eysenck inventory. The reviewer therefore admits Eysenck extraversion and neuroticism.
- Single sessions. Amendment 2 excluded a single laboratory session. A single e-learning module taken once at home raises the same question, and it is excluded on the same ground.

The two added analyses:
- Source of the achievement measure. The registered primary outcome accepts self-reported performance as the last choice in its order of priority. The full texts showed that several studies measured only a self-rating of performance or learning, which shares its method with the personality questionnaire. The primary analysis is unchanged; sensitivity analyses show whether it depends on these studies.
- Comparison with face-to-face meta-analyses. RQ2 was registered without a statistical method. The method is fixed here, before the updated synthesis is run.

Timing: C1 to C3 were decided on 2 November 2026, after all 668 full texts of the main search were read and decided. C4 and C5 were decided on 30 December 2026, after nine more full texts from the second round of citation searching were decided, while the remaining records of that round were still to be screened, and after reading a meta-analysis on the same topic found by the search (Chai et al., 2026, Educational Psychology Review, https://doi.org/10.1007/s10648-026-10178-9). All of this is before the updated synthesis is run. Known at that time: the coefficients of the individual studies, the pooled results of manuscript v4 (nine studies; for example Conscientiousness r = .185), the results of Chai et al., and the benchmark values used in C5. The affected reports and their coefficients had been seen. C1 and C2 move one study into the quantitative pool (an Eysenck extraversion study) and one out of it (a single e-learning module); all affected reports are listed in the decision log.

Rules and per-record decisions: https://github.com/etoki/paper (metaanalysis/sr_update/extraction/, criteria_ft.md version 5 and decisions_for_et.md).
```

---

## Analysis Plan → Data inclusion and exclusion（先頭に足す）

```
=== AMENDMENT 3 (30 December 2026) ===
This block changes two operational definitions of Amendment 2 (B2) and clarifies the attitude outcome of Amendment 2 (B1). Two added analyses (C4, C5) are under "Other planned analysis". Everything else is unchanged. The earlier text follows below the line.

C1. EYSENCK EXTRAVERSION AND NEUROTICISM (changes B2, "Validated inventory")
Eysenck's extraversion and neuroticism scales (EPI, EPQ, EPQ-R and the junior forms) are treated as Big-Five-aligned scales with published psychometric properties, as the original registration allows, and are eligible for extraversion and neuroticism. Psychoticism and the Lie scale are not used. Items merely attributed to Eysenck in an ad-hoc questionnaire remain excluded. Other inventories that are not Big Five or HEXACO (for example the Freiburg Personality Inventory, MBTI, Keirsey) remain excluded. A sensitivity analysis that leaves out the studies measured with an Eysenck inventory is reported for extraversion and neuroticism.

C2. SINGLE SESSIONS (extends B2, "single laboratory session")
A single session with an educational tool is not an online learning environment wherever it is taken, in a laboratory or at home: for example one e-learning module completed once within a face-to-face course.

C3. ATTITUDE OUTCOME (clarifies B1)
"Willingness for online learning" in B1 includes the intention to adopt or to continue online learning. This is an application of B1, not a new outcome. With it, ten studies report an attitude outcome; no trait reaches k >= 10, so the outcome is reported narratively, as registered.

```

このブロックは、欄の先頭（今ある `=== AMENDMENT 2 (29 October 2026) ===` の上）に入れる。その下の Amendment 2・1 と元の文面はそのまま残す。

---

## Analysis Plan → Other planned analysis（先頭に足す）

```
=== AMENDMENT 3 (30 December 2026) ===
This block adds two analyses. The registered primary analysis is unchanged. The earlier text follows below the line.

C4. SENSITIVITY ANALYSIS BY SOURCE OF THE ACHIEVEMENT MEASURE
Each study in the primary pool is classified, from its description of the measure and without regard to its coefficients, as:
(a) recorded: grades, GPA, examination or test scores taken from institutional, instructor or platform records, or scored by the researchers;
(b) self-reported grades: a grade or GPA stated by the student;
(c) self-rated performance: the student's judgement of their own performance, learning or expected grade;
(d) source of the grade or GPA not stated.
For each trait, the primary model (random effects, REML, Hartung-Knapp-Sidik-Jonkman confidence interval) is re-estimated:
- without (c);
- without (b), (c) and (d).
The primary analysis keeps all four groups, as registered. The classification of every study is published with the data.

C5. COMPARISON WITH FACE-TO-FACE META-ANALYSES (method for RQ2)
Primary benchmark: Chen, Cheung and Zeng (2025, Personality and Individual Differences, 240, 113163), because it covers university students in traditional higher education and reports uncorrected correlations for all five traits: Conscientiousness .206 [.170, .241], Openness .081 [.055, .108], Agreeableness .082 [.050, .113], Extraversion -.009 [-.036, .017], Neuroticism -.029 [-.065, .008].
Secondary benchmark: the uncorrected correlations of Mammadov (2022, Journal of Personality, 90, 222-255), all education levels: Conscientiousness .20 [.18, .22], Openness .13 [.11, .15], Agreeableness .07 [.05, .08], Extraversion .01 [-.01, .02], Neuroticism -.02 [-.03, .00].
Estimates corrected for unreliability are not used, because this review pools uncorrected correlations.

Online estimate: the pool without self-rated performance (C4, without (c)), because the primary benchmark used grades, examinations, GPA and standardized tests. The comparison is repeated with the full primary pool.

Test, for each trait, on the Fisher z scale: difference = online minus benchmark. Its standard error is the square root of the sum of the two squared standard errors: the Hartung-Knapp-Sidik-Jonkman standard error of the online estimate, and the standard error recovered from the benchmark's 95% confidence interval (width divided by 2 x 1.96). Confidence intervals and tests use the t distribution with k - 1 degrees of freedom, k being the number of online studies.
- Difference: two-sided test at .05, Holm-corrected across the five traits within each benchmark.
- Equivalence: two one-sided tests at .05 each, with bounds of -.10 and +.10 on the Fisher z scale. The bound of .10 is a conventional value for a small correlation.
Reading of the results: "different" if the Holm-corrected difference test is significant; "equivalent" if the 90% confidence interval lies within the bounds; both can hold, meaning a difference too small to matter by this bound; "inconclusive" if neither holds. A non-significant difference alone is not read as equivalence.

Overlap: studies in the online pool that are also in a benchmark are identified from the benchmark's list of included studies, and the comparison with that benchmark is repeated without them.
Limits: this is an indirect comparison between separate syntheses, whose studies also differ in country, period, design and size (Chen et al. included only samples above 200). It does not show that the mode of delivery causes a difference.

=== AMENDMENT 2 (29 October 2026) ===
```

このブロックは、欄の先頭（今ある `=== AMENDMENT 2 (29 October 2026) ===` の上）に入れる。最後の区切り行は今あるものと同じなので、重ねて入れない。その下の Amendment 2 と元の文面はそのまま残す。
