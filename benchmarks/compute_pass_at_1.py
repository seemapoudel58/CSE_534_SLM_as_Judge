"""Compute per-problem pass@1 from a joined judgment file made by collect_labels.py.

Reports three selection strategies over the same candidate pools:
- first candidate: candidate number 1 in each pool
- expected random: mean fraction of passing candidates per problem
- judge selection: highest estimated P(correct), ties broken by lowest candidate number

Usage:
    python benchmarks/compute_pass_at_1.py JOINED.jsonl [JOINED2.jsonl ...] --output OUT.csv
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def p_correct(row):
    conf = float(row["judge_confidence"])
    return conf if str(row["judge_label"]) == "1" else 1.0 - conf


def summarize(path):
    pools = defaultdict(list)
    with open(path) as source:
        for line in source:
            if line.strip():
                row = json.loads(line)
                pools[row["target_id"]].append(row)

    sizes = {len(pool) for pool in pools.values()}
    if len(sizes) != 1:
        raise SystemExit(f"{path}: pools have different sizes {sorted(sizes)}")
    missing = [r["target_id"] for pool in pools.values() for r in pool if r.get("true_label") in (None, "")]
    if missing:
        print(f"warning: {len(missing)} candidates in {path} have no test label; counted as failing")

    first = judge = 0
    random_total = 0.0
    for pool in pools.values():
        pool.sort(key=lambda r: int(r["candidate_number"]))
        passed = [str(r.get("true_label")) == "1" for r in pool]
        first += passed[0]
        random_total += sum(passed) / len(passed)
        best = max(range(len(pool)), key=lambda i: (p_correct(pool[i]), -i))
        judge += passed[best]

    n = len(pools)
    return {
        "candidates_per_problem": sizes.pop(),
        "problems": n,
        "first_candidate_passes": first,
        "judge_selected_passes": judge,
        "first_candidate_pass_at_1": round(first / n, 4),
        "expected_random_pass_at_1": round(random_total / n, 4),
        "judge_selected_pass_at_1": round(judge / n, 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("joined", type=Path, nargs="+", help="Joined JSONL from collect_labels.py")
    parser.add_argument("--output", type=Path, required=True, help="CSV path to write")
    args = parser.parse_args()

    rows = [summarize(path) for path in args.joined]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
