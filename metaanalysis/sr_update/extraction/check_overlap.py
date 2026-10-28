"""Find reports that are the same study, across batches.

    /usr/local/bin/python3 metaanalysis/sr_update/extraction/check_overlap.py

A subagent reads one PDF and cannot see that another batch held the same
study, so overlapping samples and duplicate records have to be found
here. Three things are checked:

1. record_ids that dedup() marked as the same paper (same title, year
   within one), or that were given the same PDF by hand.
2. proposals that agree on first author and year.
3. proposals that agree on first author and analysed sample size.

Anything printed is for a human to decide; the script changes nothing.
"""
from __future__ import annotations

import collections
import csv
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SR = HERE.parent
csv.field_size_limit(10 ** 7)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def proposals():
    out = {}
    for p in sorted((HERE / "extractions").glob("ft_*.jsonl")):
        for ln in p.open(encoding="utf-8"):
            if not ln.strip():
                continue
            o = json.loads(ln)
            o["_batch"] = p.stem
            out[o["record_id"]] = o
    return out


def main():
    pp = load("pp", SR / "place_pdfs.py")
    rows = list(csv.DictReader((SR / "records_dedup.csv").open(encoding="utf-8")))
    prop = proposals()
    print(f"{len(prop)} proposals read\n")

    def line(rid):
        o = prop.get(rid)
        if not o:
            return f"{rid} (not extracted)"
        f = o.get("fields") or {}
        return (f"{rid} [{o['_batch']}] {o['ft_decision']}/pool={o['pool']} "
                f"{f.get('first_author', '?')} {f.get('year', '?')} "
                f"n={f.get('n_analyzed', '?')}")

    print("=== 1. same paper by dedup (title + year) ===")
    seen = set()
    for a, others in pp.twins(rows).items():
        for b in others:
            key = tuple(sorted((a, b)))
            if key in seen or not (a in prop or b in prop):
                continue
            seen.add(key)
            print(f"  {line(key[0])}\n  {line(key[1])}\n")

    print("=== 2. same paper placed by hand ===")
    path = SR / "fulltext" / "placed_by_hand.csv"
    if path.exists():
        for r in csv.DictReader(path.open(encoding="utf-8")):
            twin = (r.get("also_placed_as") or "").strip()
            if twin and r["record_id"]:
                print(f"  {line(r['record_id'])}\n  {line(twin)}\n")

    print("=== 3. same first author and year ===")
    by = collections.defaultdict(list)
    for rid, o in prop.items():
        f = o.get("fields") or {}
        a = str(f.get("first_author", "")).strip().lower()
        if a:
            by[(a, str(f.get("year", "")))].append(rid)
    for (a, y), ids in sorted(by.items()):
        if len(ids) > 1:
            for rid in ids:
                print("  " + line(rid))
            print()

    print("=== 4. same first author and analysed n ===")
    by = collections.defaultdict(list)
    for rid, o in prop.items():
        f = o.get("fields") or {}
        a = str(f.get("first_author", "")).strip().lower()
        n = str(f.get("n_analyzed", "")).strip()
        if a and n:
            by[(a, n)].append(rid)
    for (a, n), ids in sorted(by.items()):
        if len(ids) > 1 and not all(
                str((prop[i].get("fields") or {}).get("year", "")) ==
                str((prop[ids[0]].get("fields") or {}).get("year", "")) for i in ids):
            for rid in ids:
                print("  " + line(rid))
            print()


if __name__ == "__main__":
    main()
