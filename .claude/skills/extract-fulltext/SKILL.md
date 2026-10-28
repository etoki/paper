---
name: extract-fulltext
description: sr_update の全文の段階を進める。PDF を読んで組み入れの判定とデータ抽出の案を作り、検証して常盤さんの確認用の表にする。「全文を読んで」「データを抽出して」「本文から数字を取って」「全文の選別を進めて」と言われた時に使う。★必ず既知25本の試験から始める（規則の欠陥は本番前に見つける）／★判定するのは常盤1人、Claude は案を出すだけ／★換算はしない（pool.py が Peterson-Brown を適用するので二重になる）／★「画像で読めませんでした」で終わらせない（5段の手順がある）。
---

# 全文を読んで抽出する

一言で: **「`data_extraction_populated.csv` の列にそのまま貼れる数字と、組み入れの判定を1本1行で出す」**。

散文の要約は作らない。必要なのは**固定した列**に入る値と、事前登録どおりの判定だ。
500本を超える論文を同じ形で埋めることが、数字を再現できる条件になる。

| 置き場所 | 中身 |
|---|---|
| `metaanalysis/sr_update/extraction/criteria_ft.md` | 判定と抽出の規則（**版番号つき**。これを子エージェントに渡す） |
| `metaanalysis/sr_update/extraction/make_batches.py` | 読む束を作る |
| `metaanalysis/sr_update/extraction/merge_extractions.py` | 検証する・v4 と照合する・確認用の表を作る |
| `metaanalysis/sr_update/extraction/batches/` | 入力（書誌だけ。git に入れる） |
| `metaanalysis/sr_update/extraction/extractions/` | 案の出力（git に入れる） |
| `metaanalysis/sr_update/extraction/extraction_ft.csv` | 常盤さんの確認用（数字を含むので git に入れない） |

---

## §1 ★必ず試験から始める（⛔本番を先にしない）

題名・要旨の段階では、試験で規則の欠陥が見つかり、本番前に直せた
（version 1 は既知28本のうち2本を落としていた）。全文ではもっと強い試験ができる。
**v4 で抽出した値が手元にあるので、同じ値を再現できるかを数字で確かめられる。**

```bash
python metaanalysis/sr_update/extraction/make_batches.py --pilot
```

`batches/ft_pilot.jsonl` に、v4 の研究のうち PDF が手元にある25本が入る。
束ごとに子エージェントを立て（§3 の依頼文）、`extractions/ft_pilot.jsonl` に書かせる。

```bash
python metaanalysis/sr_update/extraction/merge_extractions.py --pilot
```

**見るもの**:

| 指標 | 意味 |
|---|---|
| v4 の25本が全文で残るか | 落ちた研究があれば規則が厳しすぎる。⛔そのまま本番に進まない |
| 両方に値がある欄の一致率 | 低い欄が規則の弱いところ |
| v4 に値があって案が空の欄 | 読み落とし。本文のどこを見るかを規則に足す |
| 案に値があって v4 が空の欄 | v4 の抽出漏れかもしれない。常盤さんに報告する |

一致率が低い欄があれば `criteria_ft.md` を直し、**版番号を上げて**試験をやり直す。
⛔ 規則を直さずに「だいたい合っている」で本番に進まない。

---

## §2 本番

```bash
python metaanalysis/sr_update/extraction/make_batches.py
# 案 include だけ先に読むなら --include-only
```

1束8本。案 include が先、次に案 maybe。束ごとに子エージェントを立てる。
**同時に走らせるのは4つまで**（メモリで止まることがある。2026-10-27 のユーザ指示）。

全部終わったら:

```bash
python metaanalysis/sr_update/extraction/merge_extractions.py
```

### ★束をまたぐ確認（⛔子エージェントには見えない）

子エージェントは PDF 1本しか見ないので、**標本の重複は原理的に見つけられない**。
全部終わったあとに自分で確認する。

```bash
# 著者と年と標本の大きさが近い組を出す
python3 - <<'EOF'
import csv, json, collections
from pathlib import Path
E=Path("metaanalysis/sr_update/extraction")
rows=[json.loads(l) for p in sorted((E/"extractions").glob("ft_[0-9]*.jsonl"))
      for l in open(p,encoding="utf-8") if l.strip()]
by=collections.defaultdict(list)
for o in rows:
    f=o.get("fields") or {}
    by[(str(f.get("first_author","")).lower(), str(f.get("country","")))].append(
        (o["record_id"], f.get("year"), f.get("n_analyzed")))
for k,v in by.items():
    if len(v)>1: print(k, v)
EOF
```

2026-10-28 の試験では、R05745（Audet 2023）が本文で「Fall 2020 の標本は Audet et al.
2021 と同じ」と述べていた。その 2021 年の論文は R06231 として同じレビューに入っている。
v4 は A-05 を `exclude_overlap` としていた。**重複の規則は、この段で適用する。**

検証を通ると `extraction_ft.csv` ができる。並び順は include → include_with_caveat →
unclear → exclude。常盤さんは `et_ft_decision` 欄に判定を入れる。

⛔ **検証で PROBLEM が出たまま「終わりました」と報告しない。**

---

## §3 子エージェントへの依頼文（★毎回これを使う・⛔言い換えない）

```
You are proposing a full-text eligibility decision and a data extraction
for a systematic review.

Work in /Users/eisuke/paper. All paths below are relative to it.

Other agents are reading other batches at the same time and the session
scratchpad is shared, so put every temporary file of your own in a
subdirectory named <name> inside it. One agent has already had a helper
script overwritten by another.

1. Read metaanalysis/sr_update/extraction/criteria_ft.md in full. It is
   version <N>. Follow it exactly.
2. Read metaanalysis/sr_update/extraction/batches/<name>.jsonl. Each line
   is one report: record_id, the path of the PDF, and the bibliographic
   fields.
3. Read each PDF. Use /usr/local/bin/python3 for pypdf. If the text
   cannot be read, work down the ladder in criteria_ft.md and say in
   text_route which step produced the text. Do not stop at "it is an
   image".
4. Judge only from the PDF. Do not use any knowledge of the study from
   outside it.
5. Do not convert anything. Record r where the report gives r and beta
   where it gives only a regression coefficient. analysis/pool.py applies
   the Peterson-Brown conversion, and a second one here would be applied
   twice.
6. Write metaanalysis/sr_update/extraction/extractions/<name>.jsonl: one
   JSON object per line, in the same order as the input, with the keys
   criteria_ft.md lists.
7. Verify before you finish: the line count matches the input, the
   record_ids are in the same order, every object has the required keys,
   every exclude has an E-code, every include_with_caveat has a caveat.

Report the counts per decision, which reports needed OCR, which fields
you could not fill and why, and anything that looked wrong with a PDF.
```

`<N>` は `criteria_ft.md` の版番号を見て書く。

---

## §4 ★守ること

- **判定するのは常盤さん1人。** Claude は案を出すだけで、常盤さんが確認して初めて判定になる
  （2026-10-27 決定）。⛔「Claude が選別した」と書かない。
- **著者には問い合わせない**（修正 A8）。足りない統計値は換算か除外で処理する。
- **対面とオンラインを混ぜた研究**は地図に入れて統合から外す（修正 A5）。
  `ft_decision` は `include_with_caveat`、`pool` は `no`。
- **v4 の31行は書き替えない。** 学会論文の再現スクリプトが依存している。
- **全文が入手できなかった記録**は `fulltext/unavailable.csv` にあり、この段階の対象外。
  PRISMA の流れ図では「全文を入手できなかった」として報告する。
- 20%を7日以上あけて読み直し、一致度を出す（登録どおり）。

## §5 終わりの関門

```bash
python metaanalysis/sr_update/extraction/merge_extractions.py    # 検証 ＋ 表
ls metaanalysis/sr_update/extraction/extractions/ | wc -l        # 束の数と一致するか
```

★ **コミットの見出しに実数を書く**（例「全文25本、一致率82%」）。走らせた証拠になる。
