#!/bin/bash
set -euo pipefail
benchmark_dir="$(cd "$(dirname "$0")" && pwd)"
run_dir="${BENCHMARK_RUN_DIR:-$benchmark_dir/../runs/benchmark}"
if ! command -v docker >/dev/null && [ -x /Applications/Docker.app/Contents/Resources/bin/docker ]; then
    export PATH="/Applications/Docker.app/Contents/Resources/bin:$PATH"
fi

run_task() {
    local task_dir="$1"
    local candidate_count
    candidate_count="$(python3 -c 'import json, sys; print(len(json.load(open(sys.argv[1]))["generate_results"]))' "$task_dir/candidates.jsonl")"
    docker run --rm --platform linux/amd64 --network none --cap-drop ALL \
        --security-opt no-new-privileges --pids-limit 256 --memory 2g --cpus 2 \
        --mount "type=bind,src=$task_dir,dst=/run-benchmark" \
        -e OPENBLAS_NUM_THREADS=1 -e JAVA_TOOL_OPTIONS=-XX:ActiveProcessorCount=2 \
        -w /home/travis/builds/java slm-codereval-official:local /bin/sh -c '
            /usr/local/bin/python3 JavaExec.py /run-benchmark/control.jsonl 1
            /usr/local/bin/python3 JavaExec.py /run-benchmark/candidates.jsonl "$1"
        ' benchmark "$candidate_count" > "$task_dir/runner.log" 2>&1
    status=$?
    printf "%s exit=%s\n" "$(basename "$task_dir")" "$status"
    return "$status"
}

if [ "$#" -eq 1 ]; then
    set +e
    run_task "$run_dir/codereval_run/$1"
else
    export benchmark_dir
    find "$run_dir/codereval_run" -mindepth 1 -maxdepth 1 -type d -print0 |
        xargs -0 -P 3 -I '{}' /bin/bash -c 'bash "$1" "$(basename "$2")"' _ "$0" '{}'
fi
