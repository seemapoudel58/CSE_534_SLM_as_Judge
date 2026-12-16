"""Stage CoderEval tasks for run_codereval_docker.sh.

Reads the combined JSONL written by prepare_multipl_e.py --codereval-output and creates
<run-dir>/codereval_run/<task-id>/candidates.jsonl plus a reference control.jsonl
(the task's original code from CoderEval4Java.json).

Usage:
    python benchmarks/stage_codereval.py CODEREVAL_INPUTS.jsonl RUN_DIR
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", type=Path, help="JSONL from prepare_multipl_e.py --codereval-output")
    parser.add_argument("run_dir", type=Path, help="Benchmark run directory (BENCHMARK_RUN_DIR)")
    parser.add_argument("--metadata", type=Path, default=ROOT / "CoderEval" / "CoderEval4Java.json")
    args = parser.parse_args()

    records = {task["_id"]: task for task in json.loads(args.metadata.read_text())["RECORDS"]}
    staged = 0
    with args.inputs.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            task_id = row["_id"]
            if task_id not in records:
                raise SystemExit(f"Unknown CoderEval task {task_id}")
            folder = args.run_dir / "codereval_run" / task_id
            folder.mkdir(parents=True, exist_ok=False)
            (folder / "candidates.jsonl").write_text(
                json.dumps({"_id": task_id, "generate_results": row["generate_results"]}, ensure_ascii=False) + "\n",
                encoding="utf-8")
            (folder / "control.jsonl").write_text(
                json.dumps({"_id": task_id, "generate_results": [records[task_id]["code"]]}, ensure_ascii=False) + "\n",
                encoding="utf-8")
            staged += 1
    print(f"Staged {staged} CoderEval tasks in {args.run_dir / 'codereval_run'}")


if __name__ == "__main__":
    main()
