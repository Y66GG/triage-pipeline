import csv
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_gold() -> dict:
    gold = {}
    with open(DATA_DIR / "gold_labels.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["id"].strip():
                gold[row["id"]] = row
    return gold


def run_eval():
    results = {r["id"]: r for r in json.loads((DATA_DIR / "results.json").read_text(encoding="utf-8"))}
    gold = load_gold()

    if not gold:
        print("data/gold_labels.csv has no filled-in rows yet — hand-label ~10 messages first.")
        return

    cat_matches, pri_matches, mismatches = 0, 0, []
    n = 0
    total_latency, total_tokens = 0, 0

    for msg_id, gold_row in gold.items():
        if msg_id not in results:
            continue
        n += 1
        pred = results[msg_id]
        total_latency += pred["_meta"].get("latency_ms", 0)
        total_tokens += pred["_meta"].get("total_tokens", 0)

        cat_ok = pred["category"] == gold_row["gold_category"]
        pri_ok = pred["priority"] == gold_row["gold_priority"]
        cat_matches += cat_ok
        pri_matches += pri_ok

        if not (cat_ok and pri_ok):
            mismatches.append({
                "id": msg_id,
                "message": pred["original_message"][:120],
                "predicted": {"category": pred["category"], "priority": pred["priority"]},
                "gold": {"category": gold_row["gold_category"], "priority": gold_row["gold_priority"]},
            })

    report = {
        "n_evaluated": n,
        "category_agreement": round(cat_matches / n, 3) if n else None,
        "priority_agreement": round(pri_matches / n, 3) if n else None,
        "avg_latency_ms": round(total_latency / n, 1) if n else None,
        "avg_tokens_per_message": round(total_tokens / n, 1) if n else None,
        "mismatches": mismatches,
    }

    (DATA_DIR / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print(f"Evaluated {n} hand-labeled messages")
    print(f"Category agreement: {report['category_agreement']*100:.1f}%")
    print(f"Priority agreement:  {report['priority_agreement']*100:.1f}%")
    print(f"Avg latency: {report['avg_latency_ms']} ms | Avg tokens: {report['avg_tokens_per_message']}")
    if mismatches:
        print(f"\n{len(mismatches)} mismatches (full detail in eval_report.json):")
        for m in mismatches:
            print(f"  [{m['id']}] pred={m['predicted']} gold={m['gold']}")


if __name__ == "__main__":
    run_eval()
