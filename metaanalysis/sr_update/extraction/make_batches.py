"""Split the full texts to read into batches for the extraction stage.

    python metaanalysis/sr_update/extraction/make_batches.py --pilot
    python metaanalysis/sr_update/extraction/make_batches.py

Input: the records kept at the title/abstract stage that have a PDF in
`fulltext/pdf/`. Reading a full text is far heavier than reading an
abstract, so a batch holds few reports.

Output: `batches/ft_NNN.jsonl`, one record per line with record_id, the
bibliographic fields, and the path of the PDF to read. The batches hold
no abstracts and no full text, so they are committed.

--pilot writes `batches/ft_pilot_NNN.jsonl`: the studies from manuscript v4
whose PDF is in hand and whose values are already in
`analysis/data_extraction_populated.csv`. Running the pilot and comparing
with those values measures whether the rules reproduce a known
extraction, which is the strongest check available before the real run.
`batches/ft_pilot_known.json` maps record_id to v4's study_id.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SR = HERE.parent
ROOT = SR.parent
OUT = HERE / "batches"
PDF = SR / "fulltext" / "pdf"
BATCH_SIZE = 8
BIB = ["title", "authors", "year", "journal", "doi"]

csv.field_size_limit(10 ** 7)
sys.path.insert(0, str(SR / "screening"))


def kept_with_pdf():
    """record_id -> the title/abstract decision, for records with a PDF."""
    path = SR / "screening" / "screening_ta.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run the title/abstract stage first.")
    out = {}
    with path.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            d = ((r.get("et_decision") or "").strip().lower()
                 or (r.get("claude_suggestion") or "").strip().lower())
            if d in ("include", "maybe") and (PDF / f"{r['record_id']}.pdf").exists():
                out[r["record_id"]] = d
    return out


def records():
    with (SR / "records_dedup.csv").open(encoding="utf-8") as f:
        return {r["record_id"]: r for r in csv.DictReader(f)}


def line(rid, rec):
    r = rec[rid]
    out = {"record_id": rid,
           "pdf": f"metaanalysis/sr_update/fulltext/pdf/{rid}.pdf"}
    out.update({k: r.get(k, "") for k in BIB})
    return out


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def pilot(rec, keep):
    import make_batches as ta  # the title/abstract batcher, for known_v4_records
    known = ta.known_v4_records(list(rec.values()))        # study_id -> record_id
    pairs = {rid: sid for sid, rid in known.items() if rid in keep}
    if not pairs:
        raise SystemExit("No v4 study has both a PDF and a screening decision.")
    rows = [line(rid, rec) for rid in sorted(pairs)]
    for i in range(0, len(rows), BATCH_SIZE):
        write_jsonl(OUT / f"ft_pilot_{i // BATCH_SIZE + 1:03d}.jsonl",
                    rows[i:i + BATCH_SIZE])
    (OUT / "ft_pilot_known.json").write_text(
        json.dumps(pairs, indent=1, ensure_ascii=False), encoding="utf-8")
    n = (len(rows) + BATCH_SIZE - 1) // BATCH_SIZE
    print(f"pilot: {len(rows)} full texts of v4 studies in {n} batches "
          f"({len(known)} v4 studies found by the search, "
          f"{len(known) - len(pairs)} without a PDF or a decision)")
    print("study_id:", ", ".join(sorted(pairs.values())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--include-only", action="store_true",
                    help="only records proposed include, not maybe")
    ap.add_argument("--redo", action="store_true",
                    help="also batch records already extracted; by default "
                         "a record that has a proposal in extractions/ is "
                         "left out, so a run adds to the work already done")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    rec = records()
    keep = kept_with_pdf()

    if args.pilot:
        pilot(rec, keep)
        return

    ids = [r for r, d in keep.items() if d == "include"] if args.include_only else list(keep)
    if not args.redo:
        # Already extracted, and also already batched: a batch whose agent
        # is still reading has written no proposal yet, and leaving those
        # ids in would hand the same reports to a second agent. ft_035 was
        # built that way and duplicated ft_033.
        done = set()
        for d in ("extractions", "batches"):
            for q in (HERE / d).glob("*.jsonl"):
                for ln in q.open(encoding="utf-8"):
                    if ln.strip():
                        done.add(json.loads(ln).get("record_id"))
        before = len(ids)
        ids = [r for r in ids if r not in done]
        if before != len(ids):
            print(f"{before - len(ids)} already extracted or already in a "
                  f"batch, left out (pass --redo to read them again)")
    # include first, then maybe; within a group by record_id, so the
    # reports most likely to be included are read first.
    ids.sort(key=lambda r: (0 if keep[r] == "include" else 1, r))
    # Number on from the batches already written: a later run must not
    # overwrite ft_001.jsonl, because extractions/ft_001.jsonl is the
    # proposal for the records that batch held.
    used = [int(p.stem[3:]) for p in OUT.glob("ft_[0-9]*.jsonl")
            if p.stem[3:].isdigit()]
    off = max(used, default=0)
    for i in range(0, len(ids), BATCH_SIZE):
        write_jsonl(OUT / f"ft_{off + i // BATCH_SIZE + 1:03d}.jsonl",
                    [line(r, rec) for r in ids[i:i + BATCH_SIZE]])
    n = (len(ids) + BATCH_SIZE - 1) // BATCH_SIZE
    inc = sum(1 for r in ids if keep[r] == "include")
    print(f"{len(ids)} full texts in {n} batches of up to {BATCH_SIZE} "
          f"({inc} proposed include, {len(ids) - inc} proposed maybe)")


if __name__ == "__main__":
    main()
