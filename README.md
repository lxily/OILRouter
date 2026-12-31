# OILRouter

[LLMRouterBench Performance–Cost](https://llmrouterbench.github.io/?track=cost) · Office Intelligence Lab（HUAWEI）

OILRouter predicts each eligible model’s quality and cost for a prompt. [Bidirectional matching](oilrouter/training/matching.py) compares each first call with its strongest alternative, accounting for the quality and total cost of both paths. After each reply, the router keeps the best answer so far and decides whether another call is worth its expected cost.

## Routing settings

For each seed, [Auto](oilrouter/training/learning.py) uses three-fold out-of-fold predictions on the training split to learn a routing rule from 31 search trials. It compares the rule with GPT-5 on shared training prompts and estimates uncertainty by resampling within each task.

- `auto` (default) selects the lowest-cost setting whose estimated gain covers the mean absolute bootstrap deviation.
- `robust` uses the same rule and also requires the gain to cover the mean absolute difference between bootstrap samples.

The cost sweep includes both modes, 85 price points from the learned rule and 1,595 settings from [frontier.yaml](frontier.yaml). [config.yaml](config.yaml) controls the sweep. All settings are frozen before test inference. The ZIP’s `manifest.json` lists the configuration IDs, parameters and per-seed prices.

## Reproduce

Use Python 3.12 and uv on CPU. From the extracted ZIP or source directory, run

```sh
uv sync --locked
uv run --locked python -X utf8 -m unittest discover -s tests
uv run --locked python -X utf8 -m oilrouter run-all --workers 5
```

The first run downloads the pinned data and encoder. `run-all` prepares the splits, trains each seed independently, exports `dist/submission.zip` and verifies the decisions by replay. Use `--workers 1` to reduce memory use.

## Evaluation

- The [benchmark loader](https://github.com/ynulihao/LLMRouterBench/tree/811df08b1b37646064eeb8cb6acfd498bf99885a) and [response archive](https://huggingface.co/datasets/NPULH/LLMRouterBench/tree/374c617392605287a451c308a6042e758a651f41) cover all 13 models and 10 datasets. The 70/30 prompt splits use seeds 42, 999, 2024, 2025 and 3407.
- The prompt features combine lexical signals and frozen [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) embeddings with a 256-token limit and masked mean pooling. The paper uses GTE.
- The [router](oilrouter/router.py) reads only replies from models it has called. Every call counts toward cost. The [exporter](oilrouter/submission.py) records the ordered `calls` and final `model` in `results/decisions.json` for 1,682 settings × 5 seeds × 3,738 prompts (31,436,580 decisions).
- ArenaHard test index 103 and HLE test index 1494 each refer to distinct prompts with disjoint candidate sets. [The adaptor](oilrouter/benchmark.py) excludes overlapping training variants. Both ArenaHard prompts remain in seed 999. Match on `dataset`, `split`, `index` and `model` within each seed and setting.
