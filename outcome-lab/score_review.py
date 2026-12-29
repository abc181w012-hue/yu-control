"""Score a completed blind manual-review CSV against independently audited gold labels."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "review"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--completed", required=True)
    args = ap.parse_args()
    comp = list(csv.DictReader(open(args.completed, encoding="utf-8-sig", newline="")))
    gold = {r["review_id"]: r for r in csv.DictReader(open(ROOT / "review_master.csv", encoding="utf-8-sig", newline=""))}
    filled = [r for r in comp if str(r.get("reviewer_label", "")).strip()]
    if not filled:
        raise SystemExit("No reviewer_label entries found; the manual-review pack is still blank/unreviewed.")
    missing = sorted(set(gold) - {r["review_id"] for r in filled})
    confusion = Counter()
    by_app = defaultdict(Counter)
    bad = []
    for r in filled:
        rid = r["review_id"]
        lab = r["reviewer_label"].strip().lower()
        if lab not in {"success", "no_effect", "unexpected", "unsure"}:
            bad.append({"review_id": rid, "issue": "invalid reviewer_label", "value": r["reviewer_label"]})
            continue
        g = gold[rid]["gold_label"]
        confusion[(g, lab)] += 1
        by_app[gold[rid]["app"]][(g, lab)] += 1
    labeled = [r for r in filled if r["reviewer_label"].strip().lower() != "unsure"]
    agree = sum(r["reviewer_label"].strip().lower() == gold[r["review_id"]]["gold_label"] for r in labeled)
    out = {"completed_file": str(Path(args.completed)), "rows_filled": len(filled), "rows_total_in_master": len(gold),
           "missing_rows": missing, "invalid": bad, "agreed_non_unsure": agree, "decided_non_unsure": len(labeled),
           "agreement_non_unsure": agree / len(labeled) if labeled else None, "unsure": sum(r["reviewer_label"].strip().lower() == "unsure" for r in filled),
           "confusion_rows_gold_cols_reviewer": {f"{g}->{p}": n for (g, p), n in sorted(confusion.items())},
           "by_app": {a: {f"{g}->{p}": n for (g, p), n in sorted(c.items())} for a, c in by_app.items()},
           "note": "Reviewer agreement is against controlled expected labels, not against independent human gold. Conflicting rows require adjudication; do not overwrite gold automatically."}
    dest = ROOT / "review_score.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
