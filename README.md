# Using a Small Language Model as a Code Judge

Seema Poudel and Naznin Haque
CSE 534 – Generative AI, Prof. Weibing Zheng

For our course project, we wanted to see if a small language model could pick a working Java solution more often than we could by just taking the first answer.

We used DeepSeek-Coder to generate several solutions for each problem. Then we asked Qwen2.5-Coder to score each solution and picked the one it rated highest. We ran the Java tests to see which solutions actually worked.

## What we found

We tried this on 80 problems from HumanEval-Java, MBPP-Java, and CoderEval. When we generated 10 solutions per problem, the fine-tuned judge picked a passing solution for 6 more problems than we got by taking the first answer.

| How we picked a solution | Problems solved |
| --- | ---: |
| First answer | 18 out of 80 |
| Base Qwen model | 22 out of 80 |
| Fine-tuned Qwen model | 24 out of 80 |

These results are preliminary. We used problems from the original study’s training set, so the fine-tuned model may have seen them before. We still need to try this on new problems.

You can find the [full results](results/analysis/) here, including our runs with 3 and 5 solutions per problem.

## Try it out

To see a saved example without downloading the models, run this from the project folder.

```bash
python3 scripts/show_example.py mbpp_624_is_upper
```

To generate and score 3 solutions each for 2 problems, use Python 3.12 and run the commands below. The first run downloads the models from Hugging Face.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python scripts/generate_candidates.py --limit 2 --num-candidates 3 \
  --output runs/candidates/example.jsonl

python scripts/slm_as_judge.py --input runs/candidates/example.jsonl \
  --judgments-only --output runs/judgments/example_judged.jsonl
```

The scores are saved in `runs/judgments/`. Running the Java tests is a separate step that requires Docker and additional [benchmark setup](benchmarks/).

## Reference

We based our project on [this paper by Crupi, Tufano, and Bavota](https://doi.org/10.1145/3744916.3787822) and their [replication package](https://github.com/crupig/llm-trained-as-a-judge-RP).
