#!/bin/bash
set -euo pipefail
benchmark_dir="$(cd "$(dirname "$0")" && pwd)"
run_dir="${BENCHMARK_RUN_DIR:-$benchmark_dir/../runs/benchmark}"
if ! command -v docker >/dev/null && [ -x /Applications/Docker.app/Contents/Resources/bin/docker ]; then
    export PATH="/Applications/Docker.app/Contents/Resources/bin:$PATH"
fi

run_evaluator() {
    docker run --rm --platform linux/amd64 --network none --cap-drop ALL \
        --security-opt no-new-privileges --pids-limit 256 --memory 3g --cpus 4 \
        --read-only --tmpfs /tmp:rw,nosuid,nodev,size=512m \
        --mount "type=bind,src=$benchmark_dir/MultiPL-E/evaluation/src,dst=/evaluator,readonly" \
        --mount "type=bind,src=$benchmark_dir/multipl_e_deps,dst=/deps,readonly" \
        --mount "type=bind,src=$benchmark_dir/multipl_e_deps/javatuples-1.2.jar,dst=/usr/multiple/javatuples-1.2.jar,readonly" \
        --mount "type=bind,src=$1,dst=/inputs,readonly" \
        --mount "type=bind,src=$2,dst=/results" \
        -e PYTHONPATH=/deps/tqdm-4.67.1-py3-none-any.whl -e PYTHONDONTWRITEBYTECODE=1 \
        -e JAVA_TOOL_OPTIONS=-XX:ActiveProcessorCount=2 \
        slm-codereval-official:local /usr/local/bin/python3 /evaluator/main.py "${@:3}"
}

mkdir -p "$run_dir/multipl_e_control_results"
run_evaluator "$benchmark_dir/multipl_e_deps" "$run_dir/multipl_e_control_results" \
    --file /inputs/control.json --output-dir /results --max-workers 1
python3 - "$run_dir/multipl_e_control_results/control.results.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as source:
    statuses = [row["status"] for row in json.load(source)["results"]]
if statuses[:2] != ["OK", "SyntaxError"]:
    raise SystemExit(f"MultiPL-E control failed: {statuses[:2]}")
print("MultiPL-E control passed: passing and noncompiling candidates were classified correctly.")
PY
mkdir -p "$run_dir/multipl_e_results"
run_evaluator "$run_dir/multipl_e_inputs" "$run_dir/multipl_e_results" \
    --dir /inputs --output-dir /results --recursive --max-workers 4
