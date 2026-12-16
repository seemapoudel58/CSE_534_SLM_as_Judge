"""Judge candidates with the authors' fine-tuned judge (or any judge) using the paper's prompt."""

import argparse
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from slm_as_judge import judgment_prompt, load_candidates, resolve_device  # noqa: E402

FINETUNED_MODEL = "therealanonymous/Qwen2.5-Coder-3B-Instruct-ft-as-a-judge-for-code-correctness"
DEFAULT_SYSTEM = (
    "You are an expert Java code correctness evaluator. "
    "Judge only whether the candidate satisfies the described task."
)
PAPER_PROMPT_HEADER = (
    'You will be provided with the description ("Description") and the signature ("Signature") '
    'of a Java function to implement. You will also see a candidate implementation ("Candidate"). '
    'Your role is to evaluate the correctness of the Candidate, providing as output either 0 or 1, '
    "and no other text:\n\n"
    "0. **Wrong Implementation**: The implementation does not correctly implement the described function.\n"
    "1. **Correct Implementation**: The implementation correctly implements the described function.\n\n"
)


def paper_prompt(candidate):
    """The prompt format the authors used to fine-tune their judge (the `instruction` field
    of data/training_set.json, reproduced exactly)."""
    return (
        PAPER_PROMPT_HEADER
        + f"# Description:\n{candidate['description']}\n\n"
        + f"# Signature:\n{candidate['signature']}\n\n"
        + f"# Candidate:\n{candidate['completion']}\n\n"
        + "# Output:\n"
    )


def messages_for(candidate, style):
    if style == "paper":
        return [{"role": "user", "content": paper_prompt(candidate)}]
    return [{"role": "system", "content": DEFAULT_SYSTEM},
            {"role": "user", "content": judgment_prompt(candidate)}]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="Candidate JSONL")
    parser.add_argument("--output", type=Path, required=True, help="Judgment JSONL to create")
    parser.add_argument("--model", default=FINETUNED_MODEL, help="Hugging Face model ID")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--prompt-style", choices=("paper", "default"), default="paper")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--dry-run", action="store_true", help="Print the first prompt and stop")
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"Input file does not exist: {args.input}")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}. Choose a different path.")
    try:
        candidates = load_candidates(args.input)
    except ValueError as error:
        parser.error(str(error))
    print(f"{len(candidates)} candidates to judge with {args.model} ({args.prompt_style} prompt)", flush=True)
    if args.dry_run:
        for message in messages_for(candidates[0], args.prompt_style):
            print(f"--- {message['role']} ---\n{message['content']}")
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        device = resolve_device(torch, args.device)
    except ValueError as error:
        parser.error(str(error))
    dtype = torch.float32 if device == "cpu" else torch.float16
    print(f"Loading {args.model} on {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=dtype).to(device).eval()
    forward_options = {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(model.forward).parameters else {}

    label_token_ids = []
    for label in ("0", "1"):
        ids = tokenizer.encode(label, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Label {label!r} is not a single token for this tokenizer.")
        label_token_ids.append(ids[0])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output, torch.inference_mode():
        for index, candidate in enumerate(candidates, start=1):
            inputs = tokenizer.apply_chat_template(
                messages_for(candidate, args.prompt_style), add_generation_prompt=True,
                tokenize=True, return_dict=True, return_tensors="pt",
            ).to(device)
            logits = model(**inputs, **forward_options).logits[0, -1][label_token_ids]
            probs = torch.softmax(logits.float(), dim=0)
            label = int(probs.argmax().item())
            row = {
                **candidate,
                "judge_model": args.model,
                "judge_revision": args.revision,
                "judge_device": device,
                "judge_prompt_style": args.prompt_style,
                "judge_label": label,
                "true_label": None,
                "judge_confidence": float(probs[label].item()),
            }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            print(f"[{index}/{len(candidates)}] {candidate['target_id']} candidate "
                  f"{candidate.get('candidate_number', '?')}: label={label}, confidence={row['judge_confidence']:.4f}", flush=True)
    print(f"Saved judgments to {args.output}")


if __name__ == "__main__":
    main()
