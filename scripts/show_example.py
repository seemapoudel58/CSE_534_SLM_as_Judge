"""Show one problem end to end: the task, every candidate with the judge's score
and the real test result, the test cases, and the answer the judge picked.

Usage:
    python scripts/show_example.py                       # default example: mbpp_624_is_upper
    python scripts/show_example.py HumanEval_67_fruit_distribution
    python scripts/show_example.py --list                # list problem IDs you can show
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def extract_method(completion, signature):
    """Same extraction as benchmarks/prepare_multipl_e.py: the code that was actually tested."""
    fenced = re.search(r"```[ \t]*(?:java)?[ \t]*\n(.*?)```", completion, re.I | re.S)
    if fenced:
        return fenced.group(1).strip()
    position = completion.find(signature)
    code = completion[position:] if position >= 0 else completion
    return re.split(r"(?<=})\n[ \t]*\n[ \t]*Please note that\b", code.strip(), maxsplit=1)[0]

LINE = "=" * 78


def p_correct(row):
    conf = float(row["judge_confidence"])
    return conf if str(row["judge_label"]) == "1" else 1.0 - conf


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("problem", nargs="?", default="mbpp_624_is_upper")
    parser.add_argument("--joined", type=Path, default=ROOT / "results/benchmark_labels/training_candidates_05_benchmark_judged_with_truth.jsonl")
    parser.add_argument("--inputs", type=Path, default=ROOT / "results/benchmarks/05/multipl_e_inputs")
    parser.add_argument("--list", action="store_true", help="List the problem IDs and stop")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.joined.open() if line.strip()]
    if args.list:
        for target in sorted({r["target_id"] for r in rows}):
            print(target)
        return
    pool = sorted((r for r in rows if r["target_id"] == args.problem), key=lambda r: int(r["candidate_number"]))
    if not pool:
        raise SystemExit(f"No problem called {args.problem}. Use --list to see the IDs.")

    first = pool[0]
    print(LINE)
    print(f"PROBLEM: {args.problem}   ({first['dataset']})")
    print(LINE)
    print(first["description"].strip())
    print("\nSignature:\n" + first["signature"])

    best = max(range(len(pool)), key=lambda i: (p_correct(pool[i]), -i))
    for i, row in enumerate(pool):
        passed = str(row.get("true_label")) == "1"
        tag = "   <== JUDGE'S PICK" if i == best else ""
        print("\n" + LINE)
        print(f"CANDIDATE {row['candidate_number']}   judge P(correct) = {p_correct(row):.2f}   "
              f"real tests: {'PASS' if passed else 'FAIL'} ({row.get('evaluation_status')}){tag}")
        print(LINE)
        print(extract_method(row["completion"], row["signature"]))

    test_file = args.inputs / first["dataset"] / f"{args.problem}.json"
    print("\n" + LINE)
    print("TEST CASES")
    print(LINE)
    if test_file.exists():
        print(json.loads(test_file.read_text())["tests"].strip())
    else:
        print("CoderEval tests run inside the original Java project, so they are not stored here.")

    chosen = pool[best]
    passed = str(chosen.get("true_label")) == "1"
    print("\n" + LINE)
    print(f"FINAL ANSWER: candidate {chosen['candidate_number']} "
          f"(highest P(correct) = {p_correct(chosen):.2f}) -> {'PASSES' if passed else 'FAILS'} the tests")
    print(f"First answer would have: {'PASSED' if str(first.get('true_label')) == '1' else 'FAILED'}")
    print(LINE)


if __name__ == "__main__":
    main()
