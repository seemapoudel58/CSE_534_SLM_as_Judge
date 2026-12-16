"""Join benchmark execution results to the saved candidate-level judge verdicts."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from slm_as_judge import ROOT, calculate_metrics, with_true_label, write_metrics


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def collect_multipl_e(inputs, results):
    labels = {}
    for path in sorted(results.glob("*/*.results.json")):
        data = json.loads(path.read_text())
        task = json.loads((inputs / path.parent.name / f"{data['name']}.json").read_text())
        for index, result in enumerate(data["results"]):
            expected = task["prompt"] + task["completions"][index] + "\n" + task["tests"]
            if result["program"] != expected:
                raise ValueError(f"Unexpected program in {path}, candidate index {index}")
            status = result["status"]
            label = {"OK": 1, "SyntaxError": 0, "Exception": 0, "Timeout": 0}.get(status)
            labels[data["name"], task["candidate_numbers"][index]] = (label, status)
    return labels


def collect_codereval(root):
    labels = {}
    for path in sorted(root.glob("*/candidates.jsonl_out.jsonl")):
        source = read_jsonl(path.with_name("candidates.jsonl"))[0]
        controls = path.with_name("control.jsonl_out.jsonl")
        if not controls.exists():
            continue
        control = read_jsonl(controls)
        valid = len(control) == 1 and control[0]["_id"] == source["_id"] and (
            len(control[0]["generate_results"]) == 1
            and control[0]["generate_results"][0]["is_pass"] is True
        )
        for row in read_jsonl(path):
            if row["_id"] != source["_id"] or row["codes"] != source["generate_results"]:
                raise ValueError(f"Unexpected candidates in {path}")
            for number, result in enumerate(row["generate_results"], 1):
                if result["generate_code"] != source["generate_results"][number - 1]:
                    raise ValueError(f"Candidate order differs in {path}")
                if not valid:
                    labels[row["_id"], number] = (None, "unevaluated_reference_failed")
                else:
                    passed = result["is_pass"]
                    reason = result.get("errormessage")
                    label = 1 if passed else 0 if reason else None
                    status = "OK" if passed else reason or "unevaluated_no_diagnostic"
                    labels[row["_id"], number] = (label, status)
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("judged", type=Path)
    parser.add_argument(
        "output", type=Path, nargs="?",
        help="Output JSONL path (default: runs/benchmark_labels/)",
    )
    parser.add_argument("--run-dir", type=Path, default=ROOT / "results" / "benchmarks" / "03")
    args = parser.parse_args()
    stem = args.judged.stem.removesuffix("_judged")
    output_path = args.output or (
        ROOT / "runs" / "benchmark_labels" / f"{stem}_benchmark_judged_with_truth.jsonl"
    )
    metrics_path = output_path.with_name(f"{output_path.stem}_metrics.csv")
    for path in (output_path, metrics_path):
        if path.exists():
            parser.error(f"Output already exists: {path}. Choose a different output path.")
    root = args.run_dir
    labels = collect_multipl_e(root / "multipl_e_inputs", root / "multipl_e_results")
    labels.update(collect_codereval(root / "codereval_run"))
    rows = []
    for judged in read_jsonl(args.judged):
        key = judged["target_id"], judged["candidate_number"]
        label, status = labels.get(key, (None, "unevaluated_no_result"))
        rows.append({**with_true_label(judged, label), "evaluation_status": status})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    for key, count in sorted(Counter((row["dataset"], str(row["true_label"])) for row in rows).items()):
        print(*key, count)
    if any(row["true_label"] is not None for row in rows):
        metrics = calculate_metrics(rows)
        write_metrics(metrics_path, metrics)
        print(metrics)


if __name__ == "__main__":
    main()
