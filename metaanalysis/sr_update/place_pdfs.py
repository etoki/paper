"""Put hand-downloaded PDFs under their record_id.

    python metaanalysis/sr_update/place_pdfs.py --dry-run
    python metaanalysis/sr_update/place_pdfs.py

Publishers name a download whatever they like: `theobald2021.pdf`,
`EJ1196465.pdf`, `10.4018@ijhcitp.2016070103.pdf`. The full-text stage
needs `fulltext/pdf/<record_id>.pdf`. This script reads each PDF dropped
into `fulltext/`, works out which record it is, and moves it into
`fulltext/pdf/` under the right name.

How a file is identified, in order:
  1. a DOI in the first three pages that matches a record's DOI. The text
     layer often loses the punctuation, so "10 1007 s10639 023 12222 5"
     is read as 10.1007/s10639-023-12222-5.
  2. the record's title appearing in the first two pages.
  3. nothing: the file stays where it is and is listed as unidentified.

Titles are compared after unescaping HTML entities, because ERIC stores
"Students&apos;" where other sources store "Students'".

Duplicate records: the search kept some papers twice, as an ERIC record
with no DOI and a record with a DOI, under different record_ids and
sometimes different years (print vs online). When a placed record has
such a twin that is also still in the screening, the same PDF is copied
there too, so the reviewer is not sent to download it a second time.

Output: `fulltext/placed_by_hand.csv` records, for each file, the
record_id it became, how it was identified, and any twin it was also
copied to. The PDFs themselves are not committed.

Run `fetch_fulltext.py --rebuild-lists` afterwards to take the placed
records off the to-download list.
"""
from __future__ import annotations

import argparse
import collections
import csv
import html
import re
import shutil
import sys
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

try:
    import pypdf
except ImportError:
    sys.exit("pypdf is needed. On this machine it is installed for "
             "/usr/local/bin/python3, so run this script with that one.")

HERE = Path(__file__).resolve().parent
csv.field_size_limit(10 ** 7)
TITLE_MIN = 20       # shorter titles match too much
TITLE_SOLO = 30      # under this, a surname must appear as well: the
                     # 22-character title "Educational Technology" (R03405)
                     # matched Perera's dissertation, which belongs to R06443
TITLE_SCORE = 0.90   # accept a title match only above this
PAGES = 3

# Files whose text layer is unusable (scanned, or glyph-encoded so that
# "An Exploration" comes out as "g36 g81 g3 g40 g91..."). Identified by
# hand from the filename and the record's title, and kept here so the
# run stays reproducible.
BY_HAND = {
    # 2026-10-29, third round. The PDF title or the first page names the
    # paper but the text layer is empty, Korean, or the title differs.
    "49332.pdf": "R06178",
    # Lievens et al. 2002. The record's title uses a non-ASCII hyphen
    # ("five‐factor"), so the title match fell on R07970, an encyclopedia
    # entry titled "Five-Factor Model of Personality".
    "lievens2002.pdf": "R06188",
    "Personalmotivationalvolitionalandcontextualantecedentsofprocrastinationinhomework.pdf": "R06363",
    "View of Factors Mediating the Link Between Engagement and Satisfaction Among Online English-Mediated Instruction Learners During COVID-19.pdf": "R06251",
    "View of Student's Reflections on Their Learning and Note\u2011Taking Activities in a Blended Learning Course.pdf": "R07066",
    "kim2004.pdf": "R06218",
    "schniederjans2005.pdf": "R06217",
    "nakayama2015.pdf": "R07091",
    "nakayama2018.pdf": "R07073",
    # 2026-10-31: no DOI in the text layer, and titles cut or misspelt in
    # the record ("learning stratigies"); the Hough et al. scan has no text
    "blickle1996.pdf": "R08286",
    "ferguson2000.pdf": "R08143",
    "flemming1932.pdf": "R08104",
    "hougheatondunnettekampmccloy1990.pdf": "R08116",
    "wolfe1995.pdf": "R08169",
    # matched R07970 ("Five-Factor Model of Personality", an encyclopedia
    # entry) by its short title, like lievens2002.pdf
    "defruyt1996.pdf": "R08132",
    # 2026-11-02: title broken in the text layer ("T ests") or by a
    # non-ASCII hyphen ("Self‐Esteem")
    "hair2003.pdf": "R08398",
    "reddock2011.pdf": "R08362",
    # 2026-11-02: "&" in the PDF title where the record has "and"
    "2397.pdf": "R08478",
    "View of Characteristics of students in developing reflective thinking in basic algebra.pdf": "R07178",
    # Browser-printed pages with no text layer; the PDF title or the
    # filename carries the record's title.
    "View of Characteristics promoted in order to develop student's critical thinking disposition in online discussions during a fully online course.pdf": "R01489",
    # PDF title is the Russian title of R04747 (Predictive value of
    # psychometric testing ... medical education); no text layer.
    "aaa.pdf": "R04747",
    # The text layer is font garbage; the filename is the record's title.
    "Opening_Doors_for_Learners_Barriers_and.pdf": "R03303",
    "The_Association_of_Formative_Feedback_with_Engagement_and_Student_Performance.pdf": "R03949",
    "downs2019.pdf": "R06021",
    # No text layer at all; the filename carries the full title.
    "View of Examining Student Characteristics, Self-Regulated Learning Strategies, and Their Perceived Effects on Satisfaction and Academic Performance in MOOCs.pdf": "R00758",
    # First page carries the journal and date but not the title; the
    # journal (J. of e-Learning and Knowledge Society, Sept 2019) and the
    # author in the filename match De Santis et al.
    "DeSantis-PredictiveModelMOOCs.pdf": "R00356",
    # The title is Portuguese and the PDF breaks it across a hyphen
    # ("per - manência"), so neither spelling matches the record.
    "1981-1802-eq-60-64-e28633.pdf": "R06899",
    # The title is set with dotless Turkish i (Analysıs, Traıts), which
    # normalisation drops rather than folding to "i".
    "EJ1299693.pdf": "R00099",
    # P05.pdf was mapped to R02570 here and that was wrong: it is
    # Aretoulis et al., INTED2024 pp. 6845-6852, "… the Rationale and
    # Methodology of an Innovative and Effective Framework", while R02570
    # is the 2026 IJOTB article on the results of the same project. The
    # INTED paper is in no record, so the file is in wrong_paper/ and
    # R02570 is back on the by-hand list. An extraction subagent found
    # this by reading the PDF, as with R01507.
    # 2026-10-29 batch. Elsevier PDF whose title runs words together
    # ("behaviour ofMOOC").
    "1-s2.0-S2666920X22000716-main.pdf": "R08664",
    # The first page is the introduction; the title is not printed.
    "EDUAlOtaibi10841_2.pdf": "R06074",
    # One-page poster; ligatures garble the title ("Conﬁgura5on").
    "Personality Types and the Configuration of Online Learning Groups.pdf": "R06280",
    # Spaced-out letters in the masthead ("V olume") push the title off.
    "The_Impact_of_E_Learning_Technologies_on.pdf": "R08624",
    # Persian body set in glyph names (/farsiyehfinal …); filename carries
    # the first author's given name, and the references are Moodle and
    # personality-type studies, which fits Momeni Rad et al.
    "akbar856-A-10-136-4-5b1754f.pdf": "R05912",
    # Image-only first pages, read from a rendering. Each holds the first
    # page alone and is listed in incomplete.csv.
    "ca62d2cc508f4945ed26ce8ff7080e78.pdf": "R08212",
    "f5d06a96504cfa25648919c7da47320e.pdf": "R06209",
    # ProQuest previews (PREVIEW watermark, 24 pages), title page read
    # from a rendering. Also in incomplete.csv.
    "out (3).pdf": "R08113",
    "out.pdf": "R06436",
    # place_pdfs took this for R05910 ("Personality traits and learning",
    # 31 characters), a phrase in Köseoğlu's abstract; it is R08450.
    "EJ1118920.pdf": "R08450",
    # Extra space inside the first word ("T owards") from the type-setter.
    "Towards_Actionable_Learning_Analytics_Us.pdf": "R00117",
    # Ligature in "aﬀect"; the 2017 paper by the same authors (R00060) is
    # a different study, already placed.
    "weiser et al-participation in synchronous elearning, published, tihe 2018.pdf": "R08588",
}


def norm(t):
    t = html.unescape(html.unescape(t or ""))
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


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


def year(r):
    try:
        return int(r["year"])
    except (ValueError, KeyError, TypeError):
        return 0


def dois_in(text):
    """DOIs in a PDF's text, repairing punctuation the text layer dropped."""
    out = []
    for m in re.finditer(r"10[\s.]?\d{4,5}[\s/]+[^\s]{3,60}", (text or "").lower()):
        s = re.sub(r"^10[\s.]?(\d{4,5})[\s/]+", r"10.\1/", m.group(0))
        out.append(s.strip().rstrip(".,;)"))
    return out


def twins(rows):
    """record_ids that hold the same paper: same title, year within one."""
    groups = collections.defaultdict(list)
    for r in rows:
        n = norm(r["title"])
        if len(n) >= 25:
            groups[n].append(r)
    out = collections.defaultdict(list)
    for v in groups.values():
        if len(v) > 1 and max(year(x) for x in v) - min(year(x) for x in v) <= 1:
            for a in v:
                out[a["record_id"]] = [b["record_id"] for b in v
                                       if b["record_id"] != a["record_id"]]
    return out


def kept_ids(path):
    if not path.exists():
        return set()
    out = set()
    with path.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            d = ((r.get("et_decision") or "").strip().lower()
                 or (r.get("claude_suggestion") or "").strip().lower())
            if d in ("include", "maybe"):
                out.add(r["record_id"])
    return out


def text_of(path):
    try:
        rd = pypdf.PdfReader(str(path))
        return " ".join((rd.pages[i].extract_text() or "")
                        for i in range(min(PAGES, len(rd.pages))))
    except Exception:
        return ""


def identify(path, by_doi, cands):
    if path.name in BY_HAND:
        return BY_HAND[path.name], "title (by hand)"
    raw = text_of(path)
    for c in dois_in(raw):
        hit = next((r for d, r in by_doi.items() if c.startswith(d)), None)
        if hit:
            return hit["record_id"], "doi"
    head = norm(raw)[:1200]
    best, score, best_t = None, 0.0, ""
    for rid, nt, names in cands:
        if len(nt) < TITLE_MIN:
            continue
        if len(nt) < TITLE_SOLO and not any(n in head for n in names):
            continue
        s = 1.0 if nt in head else SequenceMatcher(None, nt, head[:len(nt) + 60]).ratio()
        if s > score:
            best, score, best_t = rid, s, nt
    if score < TITLE_SCORE:
        return "", ""
    # A short title that is a phrase inside a longer one matches the longer
    # paper's first page: "Personality and Academic Performance" (R05708)
    # took the preprint of "Academic Success Online: The Mediating Role of
    # Self-Efficacy on Personality and Academic Performance" (R00042),
    # whose own title missed because the PDF prints "self-e cacy". So when
    # another candidate's title contains this one and nearly matches the
    # same page, the longer title wins.
    for rid, nt, _ in cands:
        if rid == best or best_t not in nt or len(nt) <= len(best_t):
            continue
        at = head.find(nt[:20])
        if at < 0:
            continue
        if SequenceMatcher(None, nt, head[at:at + len(nt) + 12]).ratio() >= 0.85:
            return rid, "title (longer title contains the first match)"
    return best, "title"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, default=HERE / "records_dedup.csv")
    ap.add_argument("--out", type=Path, default=HERE / "fulltext")
    ap.add_argument("--screening", type=Path,
                    default=HERE / "screening" / "screening_ta.csv")
    ap.add_argument("--dry-run", action="store_true",
                    help="say what would be placed and move nothing")
    args = ap.parse_args()

    with args.records.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_doi = {(r["doi"] or "").strip().lower(): r for r in rows if (r["doi"] or "").strip()}
    cands = [(r["record_id"], norm(r["title"]), surnames(r.get("authors", "")))
             for r in rows if norm(r["title"])]
    twin = twins(rows)
    keep = kept_ids(args.screening)
    pdf_dir = args.out / "pdf"
    pdf_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in args.out.iterdir()
                   if p.is_file() and p.suffix.lower() == ".pdf")
    if not files:
        sys.exit(f"No PDFs directly in {args.out}. Nothing to place.")

    log = []
    for p in files:
        rid, how = identify(p, by_doi, cands)
        if not rid:
            log.append({"file": p.name, "record_id": "", "matched_by": "",
                        "also_placed_as": "", "note": "not identified"})
            print(f"  ?  {p.name}")
            continue
        dest = pdf_dir / f"{rid}.pdf"
        if dest.exists():
            log.append({"file": p.name, "record_id": rid, "matched_by": how,
                        "also_placed_as": "", "note": "already present; left in place"})
            print(f"  =  {p.name} -> {rid} (already there)")
            continue
        also = [q for q in twin.get(rid, [])
                if q in keep and not (pdf_dir / f"{q}.pdf").exists()]
        if not args.dry_run:
            shutil.move(str(p), str(dest))
            for q in also:
                shutil.copy2(str(dest), str(pdf_dir / f"{q}.pdf"))
        log.append({"file": p.name, "record_id": rid, "matched_by": how,
                    "also_placed_as": ";".join(also),
                    "note": "same paper under another record_id" if also else ""})
        print(f"  ok {p.name} -> {rid} [{how}]"
              + (f" + {','.join(also)}" if also else ""))

    if not args.dry_run:
        with (args.out / "placed_by_hand.csv").open("a" if (args.out / "placed_by_hand.csv").exists()
                                                    else "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["file", "record_id", "matched_by",
                                              "also_placed_as", "note"])
            if f.tell() == 0:
                w.writeheader()
            w.writerows(log)

    placed = [l for l in log if l["record_id"] and "not identified" not in l["note"]]
    print(f"\n{len(placed)} of {len(log)} files placed"
          + (" (dry run, nothing moved)" if args.dry_run else ""))
    print("identified by:", dict(collections.Counter(l["matched_by"] for l in placed)))
    missing = [l["file"] for l in log if not l["record_id"]]
    if missing:
        print(f"{len(missing)} not identified, left in {args.out}: {missing}")
    print(f"{len(list(pdf_dir.glob('*.pdf')))} PDFs now in {pdf_dir}")


if __name__ == "__main__":
    main()
