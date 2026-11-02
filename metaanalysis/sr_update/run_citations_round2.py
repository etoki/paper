"""Second round of citation searching (Amendment 1, A1).

    python metaanalysis/sr_update/run_citations_round2.py --resolve   # fill OpenAlex ids for seeds without a DOI
    python metaanalysis/sr_update/run_citations_round2.py             # backward + forward from seeds_round2.csv
    python metaanalysis/sr_update/run_citations_round2.py --round 3 --seeds seeds_round3.csv

Seeds are the studies newly included by this search (`seeds_round2.csv`,
built from extraction/et_decisions.csv). For each seed, the reference list
(backward) and the citing works (forward) are fetched from OpenAlex, as in
run_search.search_citations. Records already in records_dedup.csv (by DOI,
then by normalised title and year) are dropped; the rest get record_ids that
continue after the last existing one, so nothing already screened is
renumbered.

Outputs:
  raw/citations_round2/            every API response, unmodified
  raw/citations_round2/<seed>_records.json   per-seed cache (rerun skips done seeds)
  records_citations_round2.csv     the new records (with abstracts; local only)
  records_dedup.csv, records_index.csv   appended with the new records
  search_log.json                  "citations_round2" entry: date, per-seed counts
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.parse
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_search as rs  # noqa: E402

csv.field_size_limit(10 ** 8)


def resolve_titles(seeds_path):
    """Find OpenAlex ids for seeds that have no DOI, by exact title."""
    seeds = rs.read_csv(seeds_path)
    rec = {r["record_id"]: r for r in rs.read_csv(HERE / "records_dedup.csv")}
    changed = 0
    for s in seeds:
        if s["doi"] or s["openalex_id"]:
            continue
        title = rec[s["seed_id"]]["title"]
        params = {"filter": f'title.search:"{title}"', "per-page": 5, "mailto": rs.MAILTO}
        data = json.loads(rs.get(rs.OPENALEX + "?" + urllib.parse.urlencode(params)))
        hits = [w for w in data["results"]
                if rs.norm_title(w.get("title") or "") == rs.norm_title(title)]
        if hits:
            s["openalex_id"] = "|".join(w["id"].rsplit("/", 1)[-1] for w in hits)
            s["note"] = f"no DOI; found in OpenAlex by exact title on {date.today().isoformat()}"
            changed += 1
            print(f"  {s['seed_id']}: {s['openalex_id']}")
        else:
            s["note"] = "no DOI; not found in OpenAlex by title; search by hand"
            print(f"  {s['seed_id']}: NOT FOUND ({title[:60]})")
    rs.write_csv(seeds_path, seeds, ["seed_id", "role", "doi", "openalex_id", "label", "note"])
    print(f"{changed} seeds resolved")


def search_round(seeds_path, source):
    seeds = rs.read_csv(seeds_path)
    cache_dir = HERE / "raw" / source
    cache_dir.mkdir(parents=True, exist_ok=True)
    per_seed, records, missing = [], [], []
    for s in seeds:
        cache = cache_dir / f"{s['seed_id']}_records.json"
        if cache.exists():
            d = json.loads(cache.read_text(encoding="utf-8"))
            per_seed.append(d["per_seed"]); records += d["records"]
            continue
        ids = [i for i in (s.get("openalex_id") or "").split("|") if i]
        if not s["doi"] and not ids:
            missing.append(s["seed_id"])
            continue
        try:
            works = ([rs.openalex_by_doi(s["doi"])] if s["doi"]
                     else [json.loads(rs.get(f"{rs.OPENALEX}/{i}?mailto={rs.MAILTO}")) for i in ids])
        except Exception as exc:  # noqa: BLE001
            missing.append(f"{s['seed_id']} (not found in OpenAlex: {exc})")
            continue
        wid = "|".join(w["id"].rsplit("/", 1)[-1] for w in works)
        refs = list(dict.fromkeys(r.rsplit("/", 1)[-1] for w in works
                                  for r in w.get("referenced_works", [])))
        back = []
        for i in range(0, len(refs), 50):
            _, recs = rs.openalex_works("ids.openalex:" + "|".join(refs[i:i + 50]),
                                        source, f"{s['seed_id']}_refs{i // 50}")
            back += recs
        _, fwd = rs.openalex_works(f"cites:{wid}", source, f"{s['seed_id']}_citedby")
        for r in back + fwd:
            r["source"] = source
        ps = {"seed_id": s["seed_id"], "openalex_id": wid,
              "backward": len(back), "forward": len(fwd)}
        cache.write_text(json.dumps({"per_seed": ps, "records": back + fwd},
                                    ensure_ascii=False), encoding="utf-8")
        per_seed.append(ps); records += back + fwd
        print(f"  {s['seed_id']}: {len(back)} back, {len(fwd)} forward "
              f"(budget {rs.openalex_budget()})")
    return per_seed, records, missing


def add_new_records(records, source, rnd):
    existing = rs.read_csv(HERE / "records_dedup.csv")
    seen = {}
    for r in existing:
        if r["doi"]:
            seen[("doi", r["doi"].lower())] = r
        seen[("title", rs.norm_title(r["title"]), r["year"])] = r
    last = max(int(r["record_id"][1:]) for r in existing)
    new, dup_existing, dup_within = [], 0, 0
    for r in records:
        keys = [("title", rs.norm_title(r["title"]), r["year"])]
        if r["doi"]:
            keys.insert(0, ("doi", r["doi"].lower()))
        hit = next((seen[k] for k in keys if k in seen), None)
        if hit is not None:
            if hit.get("record_id", "").startswith("R") and hit in existing:
                dup_existing += 1
            else:
                dup_within += 1
            continue
        last += 1
        rec = {**r, "sources": source, "record_id": f"R{last:05d}",
               **{c: "" for c in rs.SCREEN}, "abstract_source": "openalex" if r["abstract"] else ""}
        for k in keys:
            seen[k] = rec
        new.append(rec)
    rs.write_csv(HERE / f"records_{source}.csv", new, rs.FIELDS)
    dedup_fields = list(existing[0].keys())
    with (HERE / "records_dedup.csv").open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=dedup_fields, extrasaction="ignore")
        w.writerows(new)
    with (HERE / "records_index.csv").open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["record_id", "sources", "source_id", "doi",
                                          "title", "year", "authors", "journal"],
                           extrasaction="ignore")
        w.writerows(new)
    return new, dup_existing, dup_within


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=2)
    ap.add_argument("--seeds", type=Path)
    ap.add_argument("--resolve", action="store_true")
    args = ap.parse_args()
    seeds_path = args.seeds or HERE / f"seeds_round{args.round}.csv"
    source = f"citations_round{args.round}"
    if args.resolve:
        resolve_titles(seeds_path)
        return
    log_path = HERE / "search_log.json"
    log = json.loads(log_path.read_text(encoding="utf-8"))
    if source in log["sources"]:
        sys.exit(f"{source} is already in search_log.json; remove it first to rerun.")
    per_seed, records, missing = search_round(seeds_path, source)
    new, dup_existing, dup_within = add_new_records(records, source, args.round)
    log["sources"][source] = {
        "name": f"OpenAlex backward and forward citation searching, round {args.round} "
                f"(seeds: studies newly included by this search)",
        "date": date.today().isoformat(), "seeds_file": seeds_path.name,
        "per_seed": per_seed, "records_retrieved": len(records),
        "already_in_records_dedup": dup_existing, "duplicates_within_round": dup_within,
        "new_records": len(new), "seeds_to_search_by_hand": missing}
    log["prisma"][f"records_identified_round{args.round}"] = len(records)
    log["prisma"][f"records_screened_round{args.round}"] = len(new)
    log_path.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  {len(records)} records from {len(per_seed)} seeds; {dup_existing} already screened, "
          f"{dup_within} duplicates within the round, {len(new)} new; by hand: "
          f"{', '.join(missing) or 'none'}")


if __name__ == "__main__":
    main()
