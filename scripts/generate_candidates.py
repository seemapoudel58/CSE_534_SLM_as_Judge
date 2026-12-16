"""Generate Java candidate methods with DeepSeek-Coder from the training subset."""

import argparse
import json
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "deepseek-ai/deepseek-coder-1.3b-instruct"


def load_problems(path):
    problems = {}
    for row in json.loads(path.read_text(encoding="utf-8")):
        problem = {
            key: row[key]
            for key in ("target_id", "dataset", "description", "signature")
        }
        previous = problems.setdefault(problem["target_id"], problem)
        if previous != problem:
            raise ValueError(f"Inconsistent problem metadata for {problem['target_id']}")
    return problems


def generation_prompt(problem):
    return (
        "Implement the Java method described below. Preserve the method signature "
        "and return only the complete Java method, without Markdown or explanation.\n\n"
        f"Description:\n{problem['description']}\n\n"
        f"Signature:\n{problem['signature']}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "training_set.json")
    parser.add_argument(
        "--output", type=Path,
        help="Output JSONL path (default: runs/candidates/ with the candidate count in the name)",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--target-id", help="Generate for just one problem by ID")
    selection.add_argument("--limit", type=int, help="Use only the first N distinct problems")
    parser.add_argument(
        "--num-candidates", type=int, default=1,
        help="Answers per problem (default: 1).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--revision", default="main", help="Model revision or commit hash")
    parser.add_argument("--dry-run", action="store_true", help="Show the first prompt without loading the model")
    args = parser.parse_args()

    if args.num_candidates < 1 or args.max_new_tokens < 1 or not args.temperature > 0:
        parser.error("Candidate count, token limit, and temperature must be positive.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if args.output is None:
        count = "single" if args.num_candidates == 1 else f"{args.num_candidates:02d}"
        args.output = ROOT / "runs" / "candidates" / f"training_candidates_{count}.jsonl"
    if not args.input.is_file():
        parser.error(f"Input dataset does not exist: {args.input}")

    problems = load_problems(args.input)
    if args.target_id:
        if args.target_id not in problems:
            parser.error(f"Unknown target ID: {args.target_id}")
        selected = [problems[args.target_id]]
    else:
        selected = list(problems.values())[:args.limit]
    if not selected:
        parser.error("The input contains no problems.")

    print(f"{len(selected)} problems × {args.num_candidates} candidates", flush=True)
    if args.dry_run:
        print(f"First problem: {selected[0]['target_id']}\n{generation_prompt(selected[0])}")
        return
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}. Choose a different --output.")

    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    device = args.device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    print(f"Loading {MODEL_ID} on {device}", flush=True)
    dtype = torch.float32 if device == "cpu" else torch.float16
    config_path = Path(hf_hub_download(MODEL_ID, "config.json", revision=args.revision))
    revision = config_path.parent.name
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=revision, dtype=dtype
    ).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision)
    set_seed(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("x", encoding="utf-8") as output, torch.inference_mode():
        for index, problem in enumerate(selected, start=1):
            print(f"[{index}/{len(selected)}] {problem['target_id']}", flush=True)
            prompt = generation_prompt(problem)
            inputs = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(device)
            prompt_length = inputs["input_ids"].shape[-1]

            for number in range(1, args.num_candidates + 1):
                start = perf_counter()
                tokens = model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=args.temperature,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=tokenizer.eos_token_id,
                )
                completion = tokenizer.decode(
                    tokens[0, prompt_length:].cpu(), skip_special_tokens=True
                )
                row = {
                    **problem,
                    "candidate_number": number,
                    "model": MODEL_ID,
                    "revision": revision,
                    "device": device,
                    "seed": args.seed,
                    "temperature": args.temperature,
                    "max_new_tokens": args.max_new_tokens,
                    "prompt": prompt,
                    "completion": completion,
                    "generation_seconds": perf_counter() - start,
                }
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()

    print(f"Saved candidates to {args.output}")


if __name__ == "__main__":
    main()
