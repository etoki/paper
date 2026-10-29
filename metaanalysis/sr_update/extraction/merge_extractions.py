"""Check the proposed extractions and build the reviewer's sheet.

    python metaanalysis/sr_update/extraction/merge_extractions.py --pilot
    python metaanalysis/sr_update/extraction/merge_extractions.py

Reads `extractions/<name>.jsonl` (written by the Claude runs from the
matching `batches/<name>.jsonl`) and checks that every input record has
exactly one proposal, with an allowed decision, a reason code where one
is required, and numbers inside their possible range.

--pilot also compares the proposal with the values manuscript v4 already
holds in `analysis/data_extraction_populated.csv`, field by field, and
prints the agreement. That is the measurement that says whether the rules
in `criteria_ft.md` reproduce a known extraction.

The full run writes `extraction_ft.csv` for the reviewer: one row per
report, Claude's proposal next to empty columns for ET's decision. It
holds no abstracts, but it does hold extracted numbers, so it is kept
local like the screening sheet.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SR = HERE.parent
ROOT = SR.parent

DECISIONS = {"include", "include_with_caveat", "exclude", "unclear"}
CODES = {f"E{i}" for i in range(1, 8)}
POOL = {"yes", "no"}
ROUTES = {"text_layer", "ocr", "partial"}
CORR = ["r_O_outcome", "r_C_outcome", "r_E_outcome", "r_A_outcome", "r_N_outcome"]
BETA = ["beta_O", "beta_C", "beta_E", "beta_A", "beta_N"]

csv.field_size_limit(10 ** 7)


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def num(v):
    try:
        return float(str(v).strip())
    except (TypeError, ValueError):
        return None


def check(name):
    inp = read_jsonl(HERE / "batches" / f"{name}.jsonl")
    out_path = HERE / "extractions" / f"{name}.jsonl"
    if not inp:
        return inp, {}, []          # an emptied batch file, e.g. a duplicate
    if not out_path.exists():
        return inp, {}, [f"{name}: no extractions file"]
    out = read_jsonl(out_path)
    problems, by_id = [], {}
    for o in out:
        rid = o.get("record_id")
        where = f"{name}: {rid}"
        if rid in by_id:
            problems.append(f"{where} proposed twice")
        d = o.get("ft_decision")
        if d not in DECISIONS:
            problems.append(f"{where} bad ft_decision {d!r}")
        if d == "exclude" and o.get("ft_reason") not in CODES:
            problems.append(f"{where} exclude without a valid reason")
        # An unclear record may say why it is unclear; include may not,
        # because the reason field is where the E-code lives.
        if d in ("include", "include_with_caveat") and o.get("ft_reason"):
            problems.append(f"{where} reason given for {d}")
        if d == "include_with_caveat" and not (o.get("caveat") or "").strip():
            problems.append(f"{where} include_with_caveat without a caveat")
        if d in ("include", "include_with_caveat") and o.get("pool") not in POOL:
            problems.append(f"{where} bad pool {o.get('pool')!r}")
        if o.get("text_route") not in ROUTES:
            problems.append(f"{where} bad text_route {o.get('text_route')!r}")
        f = o.get("fields") or {}
        if not isinstance(f, dict):
            problems.append(f"{where} fields is not an object")
            f = {}
        for k in CORR + BETA:
            v = num(f.get(k))
            if v is not None and not -1.0 <= v <= 1.0:
                problems.append(f"{where} {k} = {v} is outside -1 to 1")
        for k in ("n_total", "n_analyzed", "n_for_correlations"):
            v = num(f.get(k))
            if v is None or v == int(v) and v >= 10:
                continue
            # The registered minimum of 10 is an eligibility rule, so a
            # smaller sample is a reason to exclude, not a bad reading:
            # R02167 really did analyse 8 students and is excluded.
            if d == "exclude" and v == int(v) and v > 0:
                continue
            problems.append(f"{where} {k} = {f.get(k)!r} is not a count of 10 or more")
        v = num(f.get("pct_female"))
        if v is not None and not 0 <= v <= 100:
            problems.append(f"{where} pct_female = {v} is outside 0 to 100")
        if d in ("include", "include_with_caveat") and o.get("pool") == "yes":
            if not any(num(f.get(k)) is not None for k in CORR + BETA):
                problems.append(f"{where} pool = yes but no correlation or beta")
            if str(f.get("primary_achievement", "")).strip() not in ("yes", "partial"):
                problems.append(f"{where} pool = yes but primary_achievement is "
                                f"{f.get('primary_achievement')!r} (version 2: the "
                                f"pool is achievement only)")
        if any(num(f.get(k)) is not None for k in CORR + BETA):
            if f.get("outcome_direction") not in ("higher_is_better", "lower_is_better"):
                problems.append(f"{where} an effect size is recorded but "
                                f"outcome_direction is {f.get('outcome_direction')!r}")
        if str(f.get("education_level", "")).strip() == "Mixed":
            problems.append(f"{where} education_level is a bare 'Mixed'; "
                            f"use Mixed_UG_Grad or Mixed_secondary_postsecondary")
        if str(f.get("design", "")).strip() == "longitudinal":
            problems.append(f"{where} design is a bare 'longitudinal'; "
                            f"say the number of waves")
        by_id[rid] = o
    want = [r["record_id"] for r in inp]
    missing = [r for r in want if r not in by_id]
    extra = [r for r in by_id if r not in set(want)]
    if missing:
        problems.append(f"{name}: {len(missing)} without a proposal: {missing[:5]}")
    if extra:
        problems.append(f"{name}: {len(extra)} for unknown records: {extra[:5]}")
    return inp, by_id, problems


# --------------------------------------------------------------------------
# pilot: compare with v4's own extraction
# --------------------------------------------------------------------------

def norm_text(v):
    return " ".join(str(v or "").strip().lower().replace("-", "_").replace(" ", "_").split())


MODALITY_SAME = {
    "fully_online": {"fully_online", "online", "e_learning"},
    "blended": {"blended", "hybrid"},
    "mooc": {"mooc", "fully_online"},
    "emergency_remote": {"emergency_remote", "fully_online"},
    "mixed_delivery": {"mixed_delivery", "face_to_face", "not_online_specific"},
}


def same(field, mine, theirs):
    """Does the proposal agree with v4 for this field?"""
    if field in CORR + BETA:
        a, b = num(mine), num(theirs)
        return a is not None and b is not None and abs(a - b) <= 0.015
    if field in ("n_total", "n_analyzed", "n_for_correlations", "personality_item_count"):
        a, b = num(mine), num(theirs)
        return a is not None and b is not None and a == b
    if field in ("pct_female", "age_mean", "age_sd") or field.startswith("alpha_"):
        a, b = num(mine), num(theirs)
        return a is not None and b is not None and abs(a - b) <= 0.05
    if field == "modality":
        a, b = norm_text(mine), norm_text(theirs)
        return a == b or b in MODALITY_SAME.get(a, set())
    if field == "personality_instrument":
        a, b = norm_text(mine), norm_text(theirs)
        return bool(a) and bool(b) and (a in b or b in a or a.split("_")[0] == b.split("_")[0])
    return norm_text(mine) == norm_text(theirs) and norm_text(mine) != ""


COMPARE = (["n_total", "n_analyzed", "pct_female", "age_mean", "education_level",
            "design", "modality", "personality_instrument", "outcome_type", "era",
            "n_for_correlations"] + CORR + BETA)



# How v4's single `inclusion_status` column maps onto the two questions
# this stage asks separately: is the study in the evidence map, and is it
# in the quantitative pool. v4's pool rule lives in analysis/pool.py:
# inclusion_status in (include, include_COI, include_with_caveat) and
# primary_achievement in (yes, partial), minus POOL_EXCLUSIONS.
V4_IN_MAP = {"include", "include_COI", "include_secondary",
             "include_with_caveat", "exclude_from_primary"}
V4_POOL_STATUS = {"include", "include_COI", "include_with_caveat"}
V4_POOL_EXCLUSIONS = {"A-37"}


def v4_decision(row, sid):
    """(in_map, in_pool) as v4 recorded them, or (None, None) if unknown."""
    inc = (row.get("inclusion_status") or "").strip()
    if not inc or inc == "PDF_unavailable":
        return None, None
    in_map = inc in V4_IN_MAP
    in_pool = (inc in V4_POOL_STATUS
               and (row.get("primary_achievement") or "").strip() in ("yes", "partial")
               and sid not in V4_POOL_EXCLUSIONS)
    return in_map, in_pool

def pilot():
    names = sorted(p.stem for p in (HERE / "batches").glob("ft_pilot_[0-9]*.jsonl"))
    if not names:
        sys.exit("No pilot batches. Run make_batches.py --pilot first.")
    by_id = {}
    for name in names:
        _inp, part, problems = check(name)
        for p in problems:
            print("PROBLEM", p)
        by_id.update(part)
    known = json.loads((HERE / "batches" / "ft_pilot_known.json").read_text(encoding="utf-8"))
    with (ROOT / "analysis" / "data_extraction_populated.csv").open(encoding="utf-8") as f:
        v4 = {r["study_id"]: r for r in csv.DictReader(f)}

    print("\nProposed decisions:", dict(Counter(o["ft_decision"] for o in by_id.values())))
    print("Text route:", dict(Counter(o.get("text_route", "") for o in by_id.values())))

    tally = defaultdict(lambda: Counter())
    per_study = {}
    for rid, sid in sorted(known.items(), key=lambda x: x[1]):
        o = by_id.get(rid)
        if not o:
            continue
        mine = o.get("fields") or {}
        theirs = v4.get(sid, {})
        agree = differ = missed = added = 0
        detail = []
        for field in COMPARE:
            t = (theirs.get(field) or "").strip()
            m = mine.get(field)
            m = "" if m is None else str(m).strip()
            if not t and not m:
                continue
            if not t:
                tally[field]["only_claude"] += 1
                added += 1
            elif not m:
                tally[field]["only_v4"] += 1
                missed += 1
            elif same(field, m, t):
                tally[field]["agree"] += 1
                agree += 1
            else:
                tally[field]["differ"] += 1
                differ += 1
                detail.append(f"{field}: v4={t!r} claude={m!r}")
        per_study[sid] = (rid, o["ft_decision"], agree, differ, missed, added, detail)

    print("\nPer study (agree / differ / only v4 / only Claude):")
    for sid, (rid, d, a, x, mi, ad, detail) in sorted(per_study.items()):
        flag = "  <-- excluded" if d.startswith("exclude") else ""
        print(f"  {sid} {rid} {d:20} {a:3} / {x:3} / {mi:3} / {ad:3}{flag}")
        for line in detail[:4]:
            print(f"        {line}")

    print("\nDecision against v4 (in the map / in the pool):")
    dm = Counter()
    for rid, sid in sorted(known.items(), key=lambda x: x[1]):
        o = by_id.get(rid)
        if not o:
            continue
        theirs = v4.get(sid, {})
        v_map, v_pool = v4_decision(theirs, sid)
        if v_map is None:
            dm["v4 unknown"] += 1
            continue
        m_map = o["ft_decision"] in ("include", "include_with_caveat")
        m_pool = o.get("pool") == "yes"
        dm["map agree" if m_map == v_map else "map differ"] += 1
        dm["pool agree" if m_pool == v_pool else "pool differ"] += 1
        if m_map != v_map or m_pool != v_pool:
            print(f"  {sid} {rid}: v4 map={v_map} pool={v_pool} / "
                  f"claude {o['ft_decision']} pool={o.get('pool')} "
                  f"({theirs.get('inclusion_status','')})")
    print("  ", dict(dm))

    print("\nPer field:")
    tot = Counter()
    for field in COMPARE:
        c = tally[field]
        if not c:
            continue
        both = c["agree"] + c["differ"]
        rate = f"{c['agree'] / both:.0%}" if both else "-"
        print(f"  {field:24} agree {c['agree']:3} differ {c['differ']:3} "
              f"({rate})  only v4 {c['only_v4']:3}  only Claude {c['only_claude']:3}")
        tot += c
    both = tot["agree"] + tot["differ"]
    print(f"\nOverall where both have a value: {tot['agree']}/{both} "
          f"({tot['agree'] / both:.0%})" if both else "\nNothing to compare")
    print(f"v4 has a value and the proposal does not: {tot['only_v4']}")
    print(f"The proposal has a value and v4 does not: {tot['only_claude']}")
    kept = sum(1 for _, (_, d, *_rest) in per_study.items() if not d.startswith("exclude"))
    print(f"\nv4 studies kept at full text: {kept} of {len(per_study)}")


# --------------------------------------------------------------------------

def full():
    batches = sorted(p.stem for p in (HERE / "batches").glob("ft_[0-9]*.jsonl"))
    rows, problems = [], []
    for b in batches:
        inp, by_id, pr = check(b)
        problems += pr
        for r in inp:
            o = by_id.get(r["record_id"], {})
            f = o.get("fields") or {}
            rows.append({"record_id": r["record_id"], "batch": b,
                         "claude_ft_decision": o.get("ft_decision", ""),
                         "claude_ft_reason": o.get("ft_reason", ""),
                         "claude_pool": o.get("pool", ""),
                         "caveat": o.get("caveat", ""),
                         "text_route": o.get("text_route", ""),
                         "pages_read": o.get("pages_read", ""),
                         "notes": o.get("notes", ""),
                         "et_ft_decision": "", "et_ft_reason": "", "et_note": "",
                         "title": r.get("title", ""), "year": r.get("year", ""),
                         "journal": r.get("journal", ""), "doi": r.get("doi", ""),
                         **{k: f.get(k, "") for k in COMPARE}})
    # ET's decisions live in et_decisions.csv, which is committed. The
    # sheet is rebuilt from scratch on every run, so a decision typed only
    # into extraction_ft.csv would be wiped by the next batch.
    et_path = HERE / "et_decisions.csv"
    et = {}
    if et_path.exists():
        with et_path.open(encoding="utf-8-sig") as f:
            et = {r["record_id"]: r for r in csv.DictReader(f)}
    seen = {r["record_id"] for r in rows}
    for rid in sorted(set(et) - seen):
        problems.append(f"et_decisions.csv names {rid}, which no batch holds")
    for r in rows:
        d = et.get(r["record_id"])
        if d:
            r["et_ft_decision"] = d["et_ft_decision"]
            r["et_ft_reason"] = d["et_ft_reason"]
            r["et_note"] = d["et_note"]
            r["et_pool"] = d.get("et_pool", "")
    for p in problems:
        print("PROBLEM", p)
    if problems:
        sys.exit("Fix the problems above before building the sheet.")
    order = {"include": 0, "include_with_caveat": 1, "unclear": 2, "exclude": 3}
    rows.sort(key=lambda r: (order.get(r["claude_ft_decision"], 4), r["record_id"]))
    fields = (["record_id", "claude_ft_decision", "claude_ft_reason", "claude_pool",
               "caveat", "et_ft_decision", "et_ft_reason", "et_pool", "et_note",
               "title", "year", "journal", "doi"] + COMPARE
              + ["text_route", "pages_read", "notes", "batch"])
    with (HERE / "extraction_ft.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} reports; decisions: "
          f"{dict(Counter(r['claude_ft_decision'] for r in rows))}")
    print(f"pool = yes: {sum(1 for r in rows if r['claude_pool'] == 'yes')}")
    def pooled(r):
        if r.get("et_ft_decision"):
            if r["et_ft_decision"] == "exclude":
                return False
            return (r.get("et_pool") or r["claude_pool"]) == "yes"
        return r["claude_pool"] == "yes"
    print(f"ET has decided {sum(1 for r in rows if r['et_ft_decision'])}; "
          f"pool = yes after those decisions: {sum(1 for r in rows if pooled(r))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    pilot() if a.pilot else full()
