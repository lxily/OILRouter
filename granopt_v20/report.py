"""Summaries of the nested training study, before generating any test decisions."""

import pandas as pd

from granopt.common import SEEDS

from .study import RUN, validate


def report():
    rows, full = [], []
    for seed in SEEDS:
        data = validate(seed)
        rows.extend(dict(seed=seed, **r) for r in data["scores"])
        for tag, r in data["full"].items():
            record = {"seed": seed, "tag": tag}
            for key, v in r.items():
                if key in ("choices", "order", "parents", "actions"):
                    continue
                if isinstance(v, list):
                    record[key], record["blocked_" + key] = v
                else:
                    record[key] = v
            full.append(record)
    frame = pd.DataFrame(rows)
    frame.to_csv(RUN / "by_seed.csv", index=False)
    pd.DataFrame(full).to_csv(RUN / "policies.csv", index=False)
    summary = (
        frame.groupby(["mode", "tag", "method", "variant"])
        .agg(
            runs=("seed", "size"),
            hit=("hit", "sum"),
            gain_pp=("gain_pp", "mean"),
            worst_pp=("gain_pp", "min"),
            cost_pct=("cost_pct", "mean"),
            switch_pct=("switch_pct", "mean"),
            editing_pp=("edit_gain_pp", "mean"),
            saving_pct=("saving_pct", "mean"),
            released_pct=("released_pct", "mean"),
            spent_pct=("spent_pct", "mean"),
            inner_gain_pp=("inner_gain_pp", "mean"),
            feasible=("feasible", "mean"),
            met_cost=("meets_cost", "sum"),
            depth=("depth", "mean"),
            searched=("searched", "mean"),
            partial=("partial", "mean"),
            fresh=("fresh", "mean"),
            vs_prior_pp=("vs_prior_pp", "mean"),
            vs_prior_pct=("vs_prior_pct", "mean"),
            vs_anchor_pp=("vs_anchor_pp", "mean"),
            vs_anchor_pct=("vs_anchor_pct", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(RUN / "summary.csv", index=False)
    for mode, d in summary.groupby("mode"):
        print(mode)
        print(
            d[d.gain_pp >= 0]
            .sort_values("cost_pct")[["tag", "gain_pp", "cost_pct", "hit"]]
            .head(10)
            .round(4)
            .to_string(index=False)
        )
