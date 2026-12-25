# OILRouter

[LLMRouterBench Performance–Cost](https://llmrouterbench.github.io/?track=cost) · V36.0 · Office Intelligence Lab

OILRouter predicts quality and cost for each eligible model from a prompt's frozen MiniLM embedding, lexical features and structure. A cascade can buy another answer when its expected improvement justifies the additional cost. A calibrated reply model scores answers already obtained. Some settings also use agreement between those answers.

## Submission

The package contains the router, benchmark adaptor, environment lock, `manifest.json` and one JSON array in `results/decisions.json`. It covers all 13 models and 10 datasets on the Performance–Cost track. Each of the 614 settings covers 3,738 held-out prompts for each of five seeds, giving **11,475,660 decisions**.

Each decision records `seed`, `dataset`, `split`, `index`, `config`, the ordered list of chargeable calls in `calls` and the model selected from that list in `model`. Only a selected model's cached response is visible to the cascade. For structured conversations, the adaptor retains assistant text without tool calls. Every setting accounts for its full call sequence, including responses reused across settings.

## Reproduce

Use CPython 3.12 and uv on CPU. The run environment used Windows, Python 3.12.14 and uv 0.12.6. From the repository or extracted ZIP root run

```sh
uv sync --locked
uv run --locked python -X utf8 -m unittest discover -s tests
uv run --locked python -X utf8 -m granopt_v36 run-all --workers 5
```

The first run downloads the pinned benchmark, precomputed responses and encoder. No API keys or live model calls are needed. Use `--workers 1` to reduce peak memory. The command prepares features and replies, fits the predictors, selects policies, freezes all settings, exports `dist/v36/submission.zip` and verifies the decisions by replay. The output JSON is approximately 1.87 GB uncompressed.

The individual stages are `prepare`, `responses`, `backbone`, `signals`, `fit`, `select`, `freeze`, `export` and `check`. This package reused matching training artifacts and ran the last three stages. The manifest lists the exact model IDs, settings, input hashes and decision checksum. The benchmark adapters are [prompt splits](granopt_v27/prepare.py) and [response replay](granopt_v35/prepare.py). The [router](granopt_v36/router.py) and [exporter](granopt_v36/release.py) use the same routing implementation.

## Training and evaluation

- The [official loader](https://github.com/ynulihao/LLMRouterBench/tree/811df08b1b37646064eeb8cb6acfd498bf99885a) uses `config/baseline_config_performance_cost.yaml` and the [pinned response archive](https://huggingface.co/datasets/NPULH/LLMRouterBench/tree/374c617392605287a451c308a6042e758a651f41). Splits use 70% training and 30% test with seeds 42, 999, 2024, 2025 and 3407. No datasets are excluded.
- The encoder is frozen [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) with a 256-token limit and masked mean pooling. This differs from the paper's GTE encoder.
- Each seed fits the regional predictors, response calibrators and policy choices from its own training split. Three-fold out-of-fold estimates compare quality and cost. All configurations are fixed before export. Routing uses the prompt, eligible models and previously called models' responses. Held-out scores, realized costs and source IDs are excluded from routing.
- ArenaHard test index 103 and HLE test index 1494 each refer to distinct prompts with disjoint candidate sets. Training variants whose source key also appeared in the test split were excluded (2, 0, 1, 2 and 0 in seed order). Both ArenaHard prompts are retained for seed 999. Include `model` with `dataset`, `split` and `index` when matching these records within a seed and configuration.

## Configurations

[v36.yaml](v36.yaml) defines five families. Each uses price zero and the 121 multipliers `2**(k/10)` for integer `k` from −90 through 30. The configuration ID is `family@price`, with the price formatted to nine significant digits. A higher multiplier favors lower predicted cost.

| Family | Maximum calls | Rule |
|---|---:|---|
| `single` | 1 | Direct quality–cost comparison |
| `cascade` | 3 | Stop when further calls have insufficient expected value |
| `consensus` | 4 | Include agreement between observed replies |
| `deep` | 8 | Use agreement without the uncertainty penalty |
| `adaptive` | 8 | Choose a family and nearby price by predicted region using paired training gains |

`minimum` selects the model with the lowest predicted cost. The remaining settings `economy`, `balanced` (default) and `quality` choose from each seed's training Pareto frontier using cost weights 0.60, 0.40 and 0.20. They minimize the larger weighted loss in normalized accuracy and log cost. Run `uv run --locked python -m granopt_v36 list --all` for every ID.
