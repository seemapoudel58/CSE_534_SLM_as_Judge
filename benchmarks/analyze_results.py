"""Extra analyses on a joined judgment file (output of collect_labels.py).

1. Bootstrap 95% confidence intervals for the pass@1 gains and for Cohen's kappa
2. Error analysis: what kind of failing answers the judge wrongly called correct
3. Ranking quality: ROC-AUC of the judge's P(correct), and metrics at stricter thresholds

Usage:
    python benchmarks/analyze_results.py results/benchmark_labels/training_candidates_05_benchmark_judged_with_truth.jsonl
    python benchmarks/analyze_results.py JOINED.jsonl --output report.md
Uses only the Python standard library.
"""
import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


def extract_method(completion, signature):
    """Same extraction as benchmarks/prepare_multipl_e.py: the code that was actually tested."""
    fenced = re.search(r"```[ \t]*(?:java)?[ \t]*\n(.*?)```", completion, re.I | re.S)
    if fenced:
        return fenced.group(1).strip()
    position = completion.find(signature)
    code = completion[position:] if position >= 0 else completion
    return re.split(r"(?<=})\n[ \t]*\n[ \t]*Please note that\b", code.strip(), maxsplit=1)[0]


def p_correct(row):
    conf = float(row["judge_confidence"])
    return conf if str(row["judge_label"]) == "1" else 1.0 - conf


def passed(row):
    return str(row.get("true_label")) == "1"


def metrics(pairs):
    """pairs = [(judge_says_correct, really_passed), ...]"""
    tp = sum(j and t for j, t in pairs)
    tn = sum(not j and not t for j, t in pairs)
    fp = sum(j and not t for j, t in pairs)
    fn = sum(not j and t for j, t in pairs)
    n = len(pairs)
    expected = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp))
    kappa = ((tp + tn) * n - expected) / (n * n - expected) if n * n != expected else 0.0
    return {
        "accuracy": (tp + tn) / n,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "kappa": kappa,
        "said_correct": tp + fp,
    }


def roc_auc(rows):
    pos = [p_correct(r) for r in rows if passed(r)]
    neg = [p_correct(r) for r in rows if not passed(r)]
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def per_problem(pools):
    out = []
    for pool in pools:
        flags = [passed(r) for r in pool]
        best = max(range(len(pool)), key=lambda i: (p_correct(pool[i]), -i))
        out.append((flags[best], flags[0], sum(flags) / len(flags)))
    return out


def ci(values):
    values = sorted(values)
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def error_type(row):
    code = extract_method(row["completion"], row["signature"])
    name = re.search(r"(\w+)\s*\(", row["signature"])
    status = str(row.get("evaluation_status", ""))
    if name and not re.search(r"\b" + re.escape(name.group(1)) + r"\s*\(", code):
        return "Renamed the method (signature not kept)"
    if re.search(r"\bclass\s+\w+", code) or "static void main" in code:
        return "Wrapped in an extra class or main method"
    low = status.lower()
    if "syntax" in low or "compile" in low:
        return "Other compile error"
    if "timeout" in low:
        return "Timed out"
    return "Compiles but wrong result or crash"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("joined", type=Path)
    parser.add_argument("--output", type=Path, help="Markdown report path (default: next to the input)")
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.joined.open() if line.strip()]
    rows = [r for r in rows if r.get("true_label") not in (None, "")]
    groups = defaultdict(list)
    for r in rows:
        groups[r["target_id"]].append(r)
    pools = [sorted(g, key=lambda r: int(r["candidate_number"])) for g in groups.values()]
    n = len(pools)
    lines = [f"# Analysis of {args.joined.name}", "", f"{n} problems, {len(rows)} answers, {sum(map(passed, rows))} passed the tests.", ""]

    # 1. Bootstrap
    rng = random.Random(args.seed)
    base = per_problem(pools)
    vs_first, vs_random, kappas = [], [], []
    for _ in range(args.samples):
        idx = [rng.randrange(n) for _ in range(n)]
        sample = [base[i] for i in idx]
        judge = sum(s[0] for s in sample) / n
        vs_first.append(100 * (judge - sum(s[1] for s in sample) / n))
        vs_random.append(100 * (judge - sum(s[2] for s in sample) / n))
        pairs = [(str(r["judge_label"]) == "1", passed(r)) for i in idx for r in pools[i]]
        kappas.append(metrics(pairs)["kappa"])
    judge = 100 * sum(b[0] for b in base) / n
    first = 100 * sum(b[1] for b in base) / n
    rand = 100 * sum(b[2] for b in base) / n
    kappa = metrics([(str(r["judge_label"]) == "1", passed(r)) for r in rows])["kappa"]
    lines += ["## 1. Are the gains real? (bootstrap 95% confidence intervals)", "",
              f"Resampled the {n} problems {args.samples:,} times (seed {args.seed}).", "",
              "| Measure | Value | 95% CI | Share of resamples <= 0 |", "| --- | ---: | ---: | ---: |"]
    for label, value, dist in (("Judge minus first answer (pass@1 points)", judge - first, vs_first),
                               ("Judge minus random pick (pass@1 points)", judge - rand, vs_random),
                               ("Cohen's kappa", kappa, kappas)):
        lo, hi = ci(dist)
        share = sum(d <= 0 for d in dist) / len(dist)
        lines.append(f"| {label} | {value:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {share:.1%} |")
    lines += ["", "If a CI includes 0, that gain is not statistically reliable with this many problems.", ""]

    # 2. Error analysis
    false_pos = [r for r in rows if str(r["judge_label"]) == "1" and not passed(r)]
    kinds = Counter(error_type(r) for r in false_pos)
    lines += ["## 2. What fools the judge? (answers it called correct that failed)", "",
              f"{len(false_pos)} false positives.", "", "| Type | Count | Share |", "| --- | ---: | ---: |"]
    for kind, count in kinds.most_common():
        lines.append(f"| {kind} | {count} | {count / len(false_pos):.0%} |")
    missed = no_pass = 0
    for pool in pools:
        flags = [passed(r) for r in pool]
        best = max(range(len(pool)), key=lambda i: (p_correct(pool[i]), -i))
        if not flags[best]:
            if any(flags):
                missed += 1
            else:
                no_pass += 1
    lines += ["", f"Judge's pick failed on {missed + no_pass} problems: on {no_pass} of them no answer passed "
              f"(nothing to pick), on {missed} a passing answer existed but the judge chose another.", ""]

    # 3. Ranking and thresholds
    auc = roc_auc(rows)
    lines += ["## 3. Does the judge's confidence rank answers well?", "",
              f"ROC-AUC = {auc:.3f} (0.5 = random ranking, 1.0 = every passing answer scored above every failing one).", "",
              "| Say 'correct' when P(correct) >= | Said correct | Accuracy | Precision | Recall | Kappa |",
              "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for threshold in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9):
        m = metrics([(p_correct(r) >= threshold, passed(r)) for r in rows])
        lines.append(f"| {threshold:.2f} | {m['said_correct']} | {m['accuracy']:.1%} | {m['precision']:.1%} | {m['recall']:.1%} | {m['kappa']:.3f} |")
    lines += ["", "Pass@1 selection only uses the ranking, so the threshold does not change pass@1."]

    report = "\n".join(lines) + "\n"
    out = args.output or args.joined.with_name(args.joined.stem + "_analysis.md")
    out.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
