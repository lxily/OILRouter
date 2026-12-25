# OILRouter

[LLMRouterBench Performance–Cost](https://llmrouterbench.github.io/?track=cost) · Office Intelligence Lab

[Download submission.zip](https://raw.githubusercontent.com/lxily/OILRouter/v36.0.1/submission.zip) · [SHA-256](https://raw.githubusercontent.com/lxily/OILRouter/v36.0.1/SHA256SUMS) · [Configuration](config.yaml)

OILRouter estimates each eligible model’s quality and cost from the prompt. It can make one call or keep the best answer while checking whether another call is worth its expected cost. The decision uses only the prompt, available models and responses from models already called.

## Reproduce

Use CPython 3.12 and uv on CPU. The reference environment uses Windows, Python 3.12.14 and uv 0.12.6. Run from the repository or the extracted submission.

```sh
uv sync --locked
uv run --locked python -X utf8 -m unittest discover -s tests
uv run --locked python -X utf8 -m oilrouter run-all --workers 5
```

The first run downloads the pinned benchmark, response archive and encoder. No API keys or hosted inference are needed. Use `--workers 1` on memory-constrained systems.

| Command after `python -m oilrouter` | Effect |
|---|---|
| `prepare` | Split the records and prepare prompt features and a separate response cache |
| `train` | Fit each seed independently, select policies and freeze all settings |
| `export` | Write `dist/submission.zip` and `dist/SHA256SUMS` |
| `check` | Replay every decision and compare the complete ordered log byte for byte |
| `list --all` | List all configuration IDs |
| `choose --weight 0.4` | Inspect the training-frontier choice for each seed |
| `sweep` | Reuse the fitted models after editing `config.yaml`, then select and freeze again |

`run-all` runs the first four commands in order. After `sweep`, run `export` and `check` to package the changed settings.

## Route a prompt

After training, provide a callback that returns the selected model’s response. The result includes the final model ID and the ordered list of all calls.

```python
from oilrouter import Router

router = Router(seed=42)

def serve(prompt, invoke):
    return router.route(prompt, lambda model: invoke(model, prompt), setting="balanced")
```

## Policies

Set `setting` to a preference name or an exact ID such as `consensus@0.125`. The price coefficient controls how strongly the router favors lower cost. Each family evaluates zero and `2**(k/10)` for integers −90 through 30. The ID uses nine significant digits.

| Family | Call limit | Selection rule |
|---|---:|---|
| `single` | 1 | Compare predicted quality and price directly |
| `cascade` | 3 | Stop when another call has insufficient expected value |
| `consensus` | 4 | Also use agreement between observed replies |
| `deep` | 8 | Use agreement without an uncertainty penalty |
| `adaptive` | 8 | Choose a family and nearby price by predicted region |

`minimum` calls the model with the lowest predicted cost. The preferences `economy`, `balanced` (default) and `quality` use cost weights 0.60, 0.40 and 0.20. Each minimizes the larger of the weighted losses in accuracy and log cost, normalized over that seed’s training Pareto frontier.

## Evaluation

- The [official loader](https://github.com/ynulihao/LLMRouterBench/tree/811df08b1b37646064eeb8cb6acfd498bf99885a) uses `config/baseline_config_performance_cost.yaml` and the [pinned response archive](https://huggingface.co/datasets/NPULH/LLMRouterBench/tree/374c617392605287a451c308a6042e758a651f41). All 13 models and 10 datasets are included. The five 70/30 prompt splits use seeds 42, 999, 2024, 2025 and 3407.
- The encoder is frozen [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) with 256 tokens and masked mean pooling. This differs from the paper’s GTE encoder.
- [Training](oilrouter/training/) fits regional predictors and calibrates answer quality using only the corresponding seed’s training split. Three-fold out-of-fold estimates guide the policy choices. All settings are frozen before export.
- The [adaptor](oilrouter/benchmark.py) separates training records from cached responses. Structured conversations contribute only assistant text without tool calls. The [router](oilrouter/router.py) logs each selected model before reading its reply. Every setting pays for all of its calls.
- ArenaHard test index 103 and HLE test index 1494 each identify distinct prompts with disjoint candidate sets. Overlapping training variants were excluded (2, 0, 1, 2 and 0 in seed order). Both ArenaHard prompts remain for seed 999. Match on `dataset`, `split`, `index` and `model` within each seed and configuration.

The [exporter](oilrouter/submission.py) writes one array in `results/decisions.json` with **11,475,660 decisions** across 614 settings, five seeds and 3,738 held-out prompts per seed. Each record includes `seed`, `config`, `dataset`, `split`, `index`, the ordered `calls` and the final `model`. The ZIP includes the source, dependencies, tests and `manifest.json` with model IDs, settings and hashes.
