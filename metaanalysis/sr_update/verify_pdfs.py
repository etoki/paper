"""Check that every PDF in fulltext/pdf/ is the report it is named after.

    /usr/local/bin/python3 metaanalysis/sr_update/verify_pdfs.py
    /usr/local/bin/python3 metaanalysis/sr_update/verify_pdfs.py --ids R01507

Why: an open-access location can point at a different paper. R01507 was
downloaded from the URL OpenAlex gave for its DOI and turned out to be an
unrelated ERIC document about ADHD coaching; the extraction run found it
by reading the file. A PDF that is the wrong paper produces wrong numbers
silently, so every file is checked against its record.

A file passes when the first pages carry the record's DOI, or the
record's normalised title, or enough of the record's author surnames and
its year. Anything else is reported for a human to look at; the script
moves and deletes nothing.

Output: fulltext/pdf_check.csv with one row per PDF (record_id, verdict,
evidence), and a summary on the terminal.
"""
from __future__ import annotations

import argparse
import csv
import html
import re
import sys
import unicodedata
from pathlib import Path

try:
    import pypdf
except ImportError:
    sys.exit("pypdf is needed; run this with /usr/local/bin/python3.")

HERE = Path(__file__).resolve().parent
PDF = HERE / "fulltext" / "pdf"
PAGES = 4
csv.field_size_limit(10 ** 7)


def norm(t):
    t = html.unescape(html.unescape(t or ""))
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def text_of(path):
    try:
        rd = pypdf.PdfReader(str(path))
        return " ".join((rd.pages[i].extract_text() or "")
                        for i in range(min(PAGES, len(rd.pages))))
    except Exception as e:
        return f"__ERROR__ {type(e).__name__}: {e}"


def surnames(authors):
    """Rough surname list from a 'Surname, Given; Surname, Given' field."""
    out = []
    for part in re.split(r"[;&]| and ", authors or ""):
        part = part.strip()
        if not part:
            continue
        head = part.split(",")[0] if "," in part else part.split()[-1]
        head = norm(head)
        if len(head) >= 4:
            out.append(head)
    return out


def check(rid, row, body):
    doi = (row.get("doi") or "").strip().lower()
    if doi and norm(doi) in body:
        return "ok", f"doi {doi}"
    title = norm(row.get("title", ""))
    if len(title) >= 25 and title[:70] in body:
        return "ok", "title"
    names = surnames(row.get("authors", ""))
    hit = [n for n in names if n in body]
    year = (row.get("year") or "").strip()
    if hit and (len(hit) >= 2 or (year and year in body)):
        return "likely", f"authors {','.join(hit[:3])}" + (f" + year {year}" if year in body else "")
    if hit:
        return "weak", f"author {hit[0]} only"
    return "mismatch", "no doi, title, or author found in the first pages"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, default=HERE / "records_dedup.csv")
    ap.add_argument("--ids", nargs="*")
    args = ap.parse_args()
    with args.records.open(encoding="utf-8") as f:
        rec = {r["record_id"]: r for r in csv.DictReader(f)}

    files = sorted(PDF.glob("*.pdf"))
    if args.ids:
        want = set(args.ids)
        files = [p for p in files if p.stem in want]
    rows = []
    for n, p in enumerate(files, 1):
        rid = p.stem
        row = rec.get(rid)
        if not row:
            rows.append({"record_id": rid, "verdict": "no_record", "evidence": "",
                         "title": "", "doi": ""})
            continue
        body = text_of(p)
        if body.startswith("__ERROR__"):
            verdict, why = "unreadable", body[10:120]
        elif len(norm(body)) < 300:
            verdict, why = "no_text", f"{len(norm(body))} chars extracted"
        else:
            verdict, why = check(rid, row, norm(body))
        rows.append({"record_id": rid, "verdict": verdict, "evidence": why,
                     "title": row.get("title", "")[:90], "doi": row.get("doi", "")})
        if n % 50 == 0:
            print(f"  {n}/{len(files)}")

    out = HERE / "fulltext" / "pdf_check.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["record_id", "verdict", "evidence", "title", "doi"])
        w.writeheader()
        w.writerows(rows)

    import collections
    print(f"\n{len(rows)} PDFs checked: "
          f"{dict(collections.Counter(r['verdict'] for r in rows))}")
    for bad in ("mismatch", "weak", "no_text", "unreadable", "no_record"):
        these = [r for r in rows if r["verdict"] == bad]
        if these:
            print(f"\n{bad} ({len(these)}):")
            for r in these:
                print(f"  {r['record_id']}  {r['evidence'][:60]}  {r['title'][:60]}")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
