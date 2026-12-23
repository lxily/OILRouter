# OILRouter

**OIL** stands for **Office Intelligence Lab**. The leaderboard name is **OILRouter**. This release is tagged `v21.0`.

OILRouter selects one language model per request. It combines semantic regions, predicted model quality and cost, and budget exchanges between requests. The same trained policies support a range of cost preferences. The internal Python package names retain the original `granopt` prefix for reproducibility.

Submission for [LLMRouterBench Performance–Cost](https://llmrouterbench.github.io/?track=cost). One model is selected per prompt, with all eligible models from the 13-model pool. All ten datasets are retained. One file, `results/decisions.csv`, contains 18 configurations × 5 seeds × 3,738 prompts = 336,420 decisions. Model names, version pins and per-seed split fingerprints are recorded in `manifest.json`. No hosted inference or API key is needed.

## Reproduction

Use CPython 3.12 and uv on a 64-bit CPU system. The original environment used Windows, CPython 3.12.10 and uv 0.13.6. Extract the ZIP into an empty directory. Run these commands at its root. Setup downloads the pinned benchmark, the 1.28 GB precomputed response archive and the encoder. Allow additional space for caches, extracted records and CPU libraries.

```sh
uv sync --locked
uv run --locked python -m granopt prepare
uv run --locked python -m granopt encode
uv run --locked python -m granopt_v5 validate
uv run --locked python -m granopt_v5 fit
uv run --locked python -m granopt_v20 prepare
uv run --locked python -m granopt_v20 study
uv run --locked python -m granopt_v20 freeze
uv run --locked python -m granopt_v21 run-all
uv run --locked python -m granopt_v21 check
```

The V5 and V20 commands fit the two parent architectures. The latter includes V16 supervised model factors and the V17–V20 exchange code. On a machine with matching frozen V5 and V20 states, only the last two commands are needed. The final run freezes all settings together before inference, exports all five splits, checks coverage and packages the results. To run separately, replace `run-all` by `freeze`, then `export`, then `package`. Compare `dist/v21/decisions.csv` with `results/decisions.csv` from the [versioned submission archive](https://github.com/lxily/OILRouter/releases/download/v21.0/submission.zip). Hardware and floating-point libraries can affect discrete choices. Local model weights and training data are regenerated and are excluded from the ZIP.

## Data and inference boundary

- The [pinned loader](https://github.com/ynulihao/LLMRouterBench/tree/811df08b1b37646064eeb8cb6acfd498bf99885a) uses `config/baseline_config_performance_cost.yaml` and [this records snapshot](https://huggingface.co/datasets/NPULH/LLMRouterBench/tree/374c617392605287a451c308a6042e758a651f41). See `granopt/data.py` and `granopt/common.py`. The official prompt split uses 70% training, seeds 42, 999, 2024, 2025 and 3407, and no OOD exclusions.
- Source IDs are preserved. ArenaHard 103 and HLE 1494 each contain distinct prompts with disjoint model sets. Training examples whose source key overlaps held-out questions are quarantined. Seed 999 has both ArenaHard variants in the test data. Keep both rows per configuration. Include the selected **model** with dataset, split and index when joining to the official records. A check that uses only the source index will merge two different requests.
- A pinned [MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) encoder with 256-token truncation, masked mean pooling and normalization replaces the paper's GTE encoder. Hashed lexical features and bounded structural features are computed per prompt. Training dataset labels supervise the regional classifier. At inference the only request inputs are the prompt and its eligible model IDs. Test outcomes, realized costs and source IDs are never routing inputs. The runner adds IDs after selection.
- All fits and learned parameters are seed-local. Earlier versions were locally evaluated on this same public snapshot, and those aggregate results were known when assembling this release. Six previously frozen operating points are retained for continuity, including high accuracy and low cost settings requested for this sweep. The new price grid is fixed across seeds and its coverage was checked on training folds. There is no per-test-row or per-seed selection using held-out outcomes. This release is not a fresh blind evaluation.

## Fixed configurations

The authoritative list is in `v21.json`. The labels denote decision rules. A price coefficient is dimensionless and does not guarantee a particular bill. Every configuration runs independently for the entire test split.

- **Price sweep**. Estimate each model's score relative to a common incumbent using a conditional regional prediction (weight 0.5), a model-factor estimate (0.25) and a directed model-pair estimate (0.25). Unobserved pair terms use the regional estimate. The cost estimate blends the regional cost and bounded conditional estimates. Training costs are normalized by the reference bill and task weights. Select the eligible model maximizing estimated score minus λ times estimated price. `quality-joint` is λ = 0, equivalent to V16. The eleven `lambda-*` IDs give the exact multiplier. `min-cost` minimizes predicted price and breaks ties by predicted quality. Ties then use model order.
- **Regional settings**. `guard-85` and `pair-70` scale the learned regional prices by 0.85 and 0.70 respectively, with the V16 downside adjustment or directed pair estimates. See `granopt_v16/selector.py`.
- **Budget exchanges**. `plain-guard-135` and `middle-risk-135` use a cost coefficient of 0.135 to adjust whole-region thresholds around the V17 policy. The former limits additional changes by request count. The latter limits task-weighted changes and the estimated second moment of losses. Both impose training constraints on release and reinvestment. See `v19.yaml`, `v20.yaml` and the corresponding search modules.
- **Clustering setting**. `minus-5pp` preserves the V5 training target of a five-percentage-point allowance relative to the training reference. The V5 family and rule are selected within each seed by training validation. See `granopt_v5/pareto.py`.

## Single-request inference after fitting

```python
from granopt_v21.release import Router

router = Router(42)
print(router.route("How many primes are below 20?", router.models, setting="lambda-0.6"))
```

The returned string is one eligible model ID. The default setting is `plain-guard-135`. Inference requires the corresponding local trained states and frozen input hashes. No historical decision logs are required for reproduction.
