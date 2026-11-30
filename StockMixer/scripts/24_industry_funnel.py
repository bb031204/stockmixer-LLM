"""Read-only industry-channel funnel for one prepared NASDAQ/NYSE/SP500 panel.

Counts how many articles/stock-days survive each step from the imported snapshot
to active industry cells, so coverage loss is attributed to a concrete step:

  S1 snapshot articles -> S2 published inside the dataset axis -> S3 upstream scope
  label contains 'industry' -> S4 upstream structured industry impacts -> S5 verified
  industry relations (after scope review / confidence gates) -> S6 relation code has
  any membership in this dataset -> S7 membership valid at the article event date
  -> S8 active panel cells (stock x decision day, by split).

Usage: python scripts/24_industry_funnel.py --panel <..._preparation/NASDAQ_panel>
"""
import argparse
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def valid_on(member, day):
    start, end = member.get("valid_from"), member.get("valid_to")
    if member.get("verification_status") == "reference_only":
        return True  # undated reference membership (retrospective only)
    return bool(start) and start <= day and (not end or day < end)


def funnel(panel):
    panel = Path(panel)
    axis = json.loads((panel / "axis.json").read_text(encoding="utf-8"))
    dates, train_end, valid_end = axis["trading_dates"], axis["train_end_idx"], axis["valid_end_idx"]
    first, last = dates[0], dates[-1]
    bindings = rows(panel / "relation_article_bindings.jsonl")
    relations = [r for r in rows(panel / "article_relations.jsonl") if r.get("channel") == "industry"]
    members = rows(panel / "relation_industry_memberships.jsonl")
    provenance = [r for r in rows(panel / "provenance.jsonl") if r.get("channel") == "industry"]
    published = {b["source_id"]: str(b.get("published_at") or "")[:10] for b in bindings}
    in_axis = {s for s, d in published.items() if first <= d <= last}
    labelled = {b["source_id"] for b in bindings if b["source_id"] in in_axis and "industry" in (b.get("impact_scope") or [])}
    structured = {b["source_id"] for b in bindings if b["source_id"] in in_axis and b.get("industry_impacts")}
    verified = [r for r in relations if r["source_id"] in in_axis]
    by_code = defaultdict(list)
    for m in members:
        by_code[m["industry_key"]].append(m)
    with_members = [r for r in verified if by_code.get(r["industry_key"])]
    dated = [r for r in with_members if any(valid_on(m, published[r["source_id"]]) for m in by_code[r["industry_key"]])]
    cells = {(p["stock_uid"], p["decision_idx"]) for p in provenance}
    split = Counter("train" if d < train_end - 1 else "valid" if d < valid_end - 1 else "test" for _, d in cells)
    membership_days = Counter((date.fromisoformat(m["valid_to"]) - date.fromisoformat(m["valid_from"])).days
                              if m.get("valid_to") else "open" for m in members)
    missing_codes = Counter(r["industry_key"] for r in verified if not by_code.get(r["industry_key"]))
    steps = [
        ("S1 snapshot articles", len(bindings)),
        ("S2 published inside axis " + first + ".." + last, len(in_axis)),
        ("S3 upstream scope label has 'industry'", len(labelled)),
        ("S4 upstream structured industry_impacts", len(structured)),
        ("S5 verified industry relations (articles)", len({r["source_id"] for r in verified})),
        ("S6 relation code has any membership", len({r["source_id"] for r in with_members})),
        ("S7 membership valid on event date", len({r["source_id"] for r in dated})),
        ("S8 active industry cells (stock x day)", len(cells)),
    ]
    return {"panel": str(panel), "dataset": axis["dataset"], "steps": steps, "cells_by_split": dict(split),
            "memberships": {"rows": len(members), "stocks": len({m["stock_uid"] for m in members}),
                            "codes": dict(Counter(m["industry_key"] for m in members)),
                            "validity_days": {str(k): v for k, v in membership_days.items()},
                            "status": dict(Counter(m.get("verification_status") for m in members)),
                            "validity_basis": dict(Counter(m.get("validity_basis") or m.get("membership_basis") for m in members))},
            "relation_codes_without_members": dict(missing_codes.most_common()),
            "relation_codes": dict(Counter(r["industry_key"] for r in verified).most_common())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="optional JSON report path")
    args = parser.parse_args()
    report = funnel(args.panel)
    width = max(len(name) for name, _ in report["steps"])
    for name, value in report["steps"]:
        print(f"{name:<{width}}  {value}")
    print("cells by split:", report["cells_by_split"])
    print("memberships:", json.dumps(report["memberships"], ensure_ascii=False))
    print("relation codes without members:", report["relation_codes_without_members"])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
