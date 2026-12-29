# OSF に入れる文面（Amendment 2、案）

2026-10-29 の常盤の判定を、登録に反映するための修正。英語の各ブロックを OSF の該当欄の**先頭**に足す。Amendment 1 のブロックと元の文面はそのまま残す。

## 日本語の要約（登録するのは下の英語部分だけ）

- **足すこと**: 副次結果に「オンライン学習・デジタル学習技術への態度」を加える。探索的（事後に決めた）と明記する。
- **分析の条件は登録どおり**: 副次結果は k ≥ 10（結果変数 × 特性ごと）で統合し、それ未満は文章で記述する。
  - 今の時点で見つかっているのは7本なので、このままなら記述になる。
  - 本数を見てから閾値を下げることはしない。
  - 動機づけ（3本）を態度とまとめて10本にすることもしない。
- **はっきりさせること**: 適格性の判定基準。どれも登録の文言の範囲内だが、全文を読んだ後に決めたので、そう書く。
  - LMS を使う対面授業は対面。
  - 実験室での1回だけの教材使用は、オンライン学習ではない。
  - 受講形態を学生が選べる授業やハイブリッド型は、A5 で扱う。
  - 尺度名のない性格尺度と、FPI のように Big Five 以外の目録は除外。
- **止めること**: 「適格性が曖昧なら著者に問い合わせる」という登録の手順。Amendment 1 で止めたのは欠損統計値の問い合わせだけで、この手順が残っていた。曖昧な例は書面の規則で判定し、記録に残す。
- **修正が要らないもの**: 「一部の特性だけ」。登録の Measured variables に「少なくとも1つの特性を報告」とあるので、そのまま認められている。

**OSF での入れ方**: Amendment 1 と同じく、Update から新しい版を作る。

| OSF の欄 | 足す内容 |
|---|---|
| Variables → Measured variables | 副次結果に態度を加える（B1） |
| Analysis Plan → Data inclusion and exclusion | 判定基準の明確化と、曖昧な例の扱い（B2、B3） |
| Analysis Plan → Other planned analysis | S1 を態度にも当てはめる（B4） |

**登録前に常盤さんが決めること**:
- [x] 態度の定義の範囲（2026-10-29、案のまま意欲と不安も含めると決定）。下の案では「オンライン学習・遠隔学習・デジタル学習技術に対する態度・意欲・不安」としている。Randler 2014 の「遠隔学習への意欲と不安」を含めるため。
- [ ] 日付。下の文面は 2026-10-29 にしてある。

---

## Justification（修正理由の欄）

```
Amendment 2 (29 October 2026): one exploratory secondary outcome, and operational definitions for eligibility decisions.

While reading the full texts found by the replication search (Amendment 1), several eligible studies (online setting, validated Big Five measure) were found whose only outcome is the learner's attitude towards online learning or towards digital learning technology. This outcome was not registered. This amendment adds it as an exploratory secondary outcome under the registered rule for secondary outcomes (analysed if k >= 10 per outcome x trait, otherwise reported narratively).

The amendment also records how the registered eligibility criteria were applied to borderline reports, and replaces the registered procedure for ambiguous eligibility (author contact), consistent with Amendment 1's decision not to contact authors.

Timing: this amendment is registered after 378 full texts were read and before the updated synthesis is run. The coefficients of the attitude studies had been seen when the amendment was written (seven such studies at that point). The k >= 10 threshold is the registered one and is not changed; attitude is not combined with other unregistered outcomes to reach it.

Three sections are amended, each by a block added at its top; earlier text is kept below each block:
- Measured variables: the added secondary outcome.
- Data inclusion and exclusion: operational definitions; ambiguous eligibility.
- Other planned analysis: secondary analysis S1 applied to the added outcome.

Rules and per-record decisions: https://github.com/etoki/paper (metaanalysis/sr_update/extraction/).
```

---

## Variables → Measured variables（先頭に足す）

```
=== AMENDMENT 2 (29 October 2026) ===
This block adds one item to (C) SECONDARY OUTCOMES below. Everything else in this section is unchanged.

B1. ADDED SECONDARY OUTCOME (exploratory, post hoc)
- Attitude towards online learning: the learner's attitude towards, willingness for, or anxiety about online or distance learning, or towards digital learning technology, measured on a quantitative scale.
It is extracted and analysed under the same rule as the registered secondary outcomes (analysed if k >= 10 per outcome x trait). It is reported as exploratory and post hoc. Other unregistered outcomes (motivation, burnout, autonomy and similar) are not added; studies whose only outcome is one of these remain excluded for want of an eligible outcome, and their coefficients are kept in the extraction log.

=== ORIGINAL TEXT (23 April 2026) ===
```

---

## Analysis Plan → Data inclusion and exclusion（先頭に足す）

```
=== AMENDMENT 2 (29 October 2026) ===
This block records how the eligibility criteria below were applied, and replaces "ELIGIBILITY AMBIGUITY RESOLUTION". The criteria themselves are unchanged. The earlier text follows below the line.

B2. OPERATIONAL DEFINITIONS
The review asks whether personality relates to achievement differently when the learner is not physically present in the class, so that the setting constrains behaviour less than a timetabled class does. The criteria below were applied as follows. They were settled after reading the full texts and are applied to every report.
- "Online component": a campus course with timetabled face-to-face classes that also uses a learning management system (Canvas, Moodle, Blackboard) is face-to-face instruction and is excluded. Blended means that part of the instruction is delivered online in place of class time.
- A single laboratory session with an educational tool (for example desktop virtual reality) is not an online learning environment.
- Courses in which students choose between attending in person and following online (for example watching recorded lectures), and hybrid courses, are in scope. When the report gives no statistic for the online students alone, Amendment 1's rule A5 applies: evidence map, not the quantitative pool.
- "Validated inventory": the instrument must be named or cited. A report that does not identify its personality instrument is excluded. Inventories that are not Big Five or HEXACO (for example the Freiburg Personality Inventory, MBTI, Keirsey) are excluded even when a scale shares a name with a Big Five domain.
- A validated measure of a single Big Five domain is eligible, as stated under Measured variables ("at least one of the following traits"). Single constructs outside the Big Five (grit, proactive personality, core self-evaluation) are excluded.

B3. AMBIGUOUS ELIGIBILITY (replaces "ELIGIBILITY AMBIGUITY RESOLUTION")
Authors are not contacted (Amendment 1). A report whose eligibility is ambiguous is decided by the reviewer under the definitions in B2, and the decision and its reason are logged. A report whose full text is incomplete is recorded as not assessable and listed separately.

=== ORIGINAL TEXT (23 April 2026) ===
```

---

## Analysis Plan → Other planned analysis（先頭に足す）

```
=== AMENDMENT 2 (29 October 2026) ===
B4. Secondary analysis S1 below applies to the secondary outcome added in Amendment 2 (attitude towards online learning) without change: the same random-effects REML + HKSJ model if k >= 10 per trait; otherwise a narrative report. Results for this outcome are labelled exploratory. The earlier text follows below the line.

=== ORIGINAL TEXT (23 April 2026) ===
```
