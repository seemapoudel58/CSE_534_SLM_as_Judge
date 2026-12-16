"""Convert generated Java methods into inputs for the official MultiPL-E evaluator."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import pyarrow.parquet as parquet

ROOT = Path(__file__).resolve().parent
SUITES = ("humaneval-java", "mbpp-java")


def extract_method(completion, signature):
    fenced = re.search(r"```[ \t]*(?:java)?[ \t]*\n(.*?)```", completion, re.I | re.S)
    if fenced:
        return fenced.group(1).strip()
    position = completion.find(signature)
    code = completion[position:] if position >= 0 else completion
    return re.split(r"(?<=})\n[ \t]*\n[ \t]*Please note that\b", code.strip(), maxsplit=1)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--codereval-output", type=Path)
    args = parser.parse_args()

    tasks = {
        (suite, task["name"]): task
        for suite in SUITES
        for task in parquet.read_table(ROOT / f"{suite}.parquet").to_pylist()
    }
    groups = defaultdict(list)
    with args.candidates.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            groups[row["dataset"], row["target_id"]].append(row)

    prepared = {}
    for (suite, target), rows in groups.items():
        if suite not in SUITES:
            continue
        task = tasks[suite, target]
        prefix, signature = task["prompt"].rstrip().rsplit("\n", 1)
        closing, tests = task["tests"].split("\n", 1)
        if closing.strip() != "}" or any(row["signature"].strip() != signature.strip() for row in rows):
            raise ValueError(f"Unexpected benchmark template for {target}")
        ordered = sorted(rows, key=lambda row: row["candidate_number"])
        numbers = [row["candidate_number"] for row in ordered]
        if len(numbers) != len(set(numbers)):
            raise ValueError(f"Duplicate candidate numbers for {target}")
        prepared[suite, target] = {
            "name": target,
            "language": task["language"],
            "prompt": prefix + "\n",
            "tests": tests,
            "completions": [extract_method(row["completion"], row["signature"]) for row in ordered],
            "candidate_numbers": numbers,
        }

    if args.codereval_output:
        metadata = json.loads((ROOT / "CoderEval" / "CoderEval4Java.json").read_text())
        known_ids = {task["_id"] for task in metadata["RECORDS"]}
        with args.codereval_output.open("x", encoding="utf-8") as output:
            for (suite, target), rows in groups.items():
                if suite != "CoderEval":
                    continue
                if target not in known_ids:
                    raise ValueError(f"Unknown CoderEval task {target}")
                ordered = sorted(rows, key=lambda row: row["candidate_number"])
                methods = [extract_method(row["completion"], row["signature"]) for row in ordered]
                output.write(json.dumps({"_id": target, "generate_results": methods}, ensure_ascii=False) + "\n")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    for (suite, target), task in prepared.items():
        folder = args.output_dir / suite
        folder.mkdir(exist_ok=True)
        (folder / f"{target}.json").write_text(json.dumps(task, ensure_ascii=False), encoding="utf-8")
    print(f"Prepared {sum(len(task['completions']) for task in prepared.values())} candidates across {len(prepared)} tasks.")


if __name__ == "__main__":
    main()
