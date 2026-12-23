"""Development metrics use held-out folds of the training partition only."""

from collections import Counter

import numpy as np
import pandas as pd

from .common import OUT, settings
from .experiments import Spec, ranked, validated_rows
from .optimization import EPS
from .submission import frozen_manifest

LABELS = {
    "E0": "GPT-5",
    "E1": "簇内性能优先",
    "E2": "簇内加权",
    "E3": "A + MILP",
    "E4": "A + VND",
    "E5": "逐题 Ridge",
    "E6": "B + MILP",
    "E7": "B + VND",
    "auto": "训练内选择",
}


def representative(group, ref):
    valid = [r for r in group if r["complete"]]
    if not valid:
        return None
    met = [r for r in valid if r["accuracy"] >= ref["accuracy"] - EPS]
    return (
        min(met, key=lambda r: (r["total"], -r["accuracy"], r["tag"]))
        if met
        else min(valid, key=lambda r: (-r["accuracy"], r["total"], r["tag"]))
    )


def compare_families(rows, seed):
    """Compare like for like, before choosing a winner on validation scores."""
    by_tag = {r["tag"]: r for r in rows}
    for a in rows:
        spec = Spec(**a["spec"])
        if spec.exp not in ("E3", "E4") or not a["complete"]:
            continue
        counterpart = "E6" if spec.exp == "E3" else "E7"
        b = by_tag[Spec(counterpart, spec.k, spec.margin).tag]
        if not b["complete"]:
            continue
        yield {
            "seed": seed,
            "solver": spec.solver,
            "k": spec.k,
            "margin": spec.margin,
            "delta_pp": 100 * (b["accuracy"] - a["accuracy"]),
            "delta_usd": b["total"] - a["total"],
            "adaptive_share": np.mean([f["adaptive_clusters"] / spec.k for f in b["folds"]]),
        }


def report(seeds):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dest = OUT / ("report" if len(seeds) > 1 else f"report-{seeds[0]}")
    dest.mkdir(exist_ok=True)
    chosen, raw, detail, tasks, paired = [], [], [], [], []
    counts_by_seed = {}
    extended = settings().get("fallback_margins", [])
    for seed in seeds:
        rows = validated_rows(seed)
        eligible = ranked(rows)[:-1]
        extra = sum(r["spec"]["margin"] in extended for r in eligible)
        counts_by_seed[seed] = (len(eligible) - extra, extra)
        paired.extend(compare_families(rows, seed))
        ref = next(r for r in rows if r["spec"]["exp"] == "E0")
        frozen = frozen_manifest(seed)
        selected = Spec(**frozen["spec"]).tag
        for row in rows:
            mode = row["spec"]["exp"]
            base = {"seed": seed, "exp": mode, "tag": row["tag"]}
            raw.append(
                dict(
                    **base,
                    complete=row["complete"],
                    accuracy=row.get("accuracy"),
                    total=row.get("total"),
                    **{k: v for k, v in row["spec"].items() if k != "exp"},
                )
            )
            for log in row["folds"]:
                detail.append(dict(**base, **log))
        for method in LABELS:
            if method == "auto":
                e = next(r for r in rows if r["tag"] == selected)
            else:
                e = representative([r for r in rows if r["spec"]["exp"] == method], ref)
            if e is None:
                continue
            diff = e["accuracy"] - ref["accuracy"]
            chosen.append(
                {
                    "seed": seed,
                    "exp": method,
                    "tag": e["tag"],
                    "accuracy": e["accuracy"],
                    "delta_pp": 100 * diff,
                    "cost": e["total"],
                    "met": diff >= -EPS,
                    "saving": 1 - e["total"] / max(EPS, ref["total"]),
                }
            )
            for task, score in e["by_task"].items():
                tasks.append({"seed": seed, "exp": method, "task": task, "score": score})
    summary = pd.DataFrame(chosen)
    runtimes = pd.DataFrame(detail)
    pairs = pd.DataFrame(
        paired, columns=["seed", "solver", "k", "margin", "delta_pp", "delta_usd", "adaptive_share"]
    )
    for key, df in [
        ("selected", summary),
        ("all_configs", pd.DataFrame(raw)),
        ("by_task", pd.DataFrame(tasks)),
        ("solver_runs", runtimes),
        ("paired_ab", pairs),
    ]:
        df.to_csv(dest / f"{key}.csv", index=False)
    means = summary.groupby("exp").mean(numeric_only=True)
    lines = [
        "# GranOpt-Router 内部验证报告",
        "",
        (
            f"本次包含 {len(seeds)} 个种子。数据仅来自官方训练部分的折外预测，每个数据集等权。"
            "下表的费用按各种子训练部分的总费用取均值，不能直接与官方测试费用比较。"
        ),
        "",
        (
            "每组优先选取达标的最低成本配置，全未达标时展示准确率最高的配置。"
            "选择和汇总共用内部验证折，结果可能偏乐观。节省比例仅在该组全部种子达标时展示。"
        ),
        "",
        "| 方法 | 宏平均准确率 | 相对参考变化（百分点） | 平均费用（美元） | 达标种子 | 节省比例 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode, row in means.iterrows():
        met = int(summary.loc[summary.exp == mode, "met"].sum())
        pct = f"{row.saving:.2%}" if met == len(seeds) else "—"
        lines.append(
            f"| {mode} {LABELS[mode]} | {row.accuracy:.2%} | {row.delta_pp:+.3f} | "
            f"{row.cost:.2f} | {met}/{len(seeds)} | {pct} |"
        )
    lines += [
        "",
        "## 最终路由配置",
        "",
        (
            "每个种子先在初始网格内筛选 E3、E4、E6、E7。若没有达标配置，再考虑扩展网格。"
            "两者都无解时使用 E0。表中的达标数要求五折都有可行解，且合并后的折外宏平均准确率达到同种子参考值。"
        ),
        "",
        "| 种子 | 初始达标数 | 扩展达标数 | 冻结配置 | 折外准确率 | 费用（美元） |",
        "|---:|---:|---:|---|---:|---:|",
    ]
    for r in summary.loc[summary.exp == "auto"].itertuples():
        a, b = counts_by_seed[r.seed]
        lines.append(f"| {r.seed} | {a} | {b} | `{r.tag}` | {r.accuracy:.3%} | {r.cost:.2f} |")
    lines += [
        "",
        "## 相同分区和约束下，B 相比 A 的变化",
        "",
        (
            "按种子、求解器、簇数和准确率余量配对，仅比较两边都有完整折外预测的配置。"
            "变化量为 B 减 A，费用为负表示更省。逐题策略占比按簇计数，各折等权。"
            "多个配置使用同一批验证请求，配对数不能当作独立实验次数。"
        ),
        "",
        "| 求解器 | 配对数 | 准确率变化（百分点） | 费用变化（美元） | B 逐题策略占比 |",
        "|---|---:|---:|---:|---:|",
    ]
    for solver, group in pairs.groupby("solver"):
        lines.append(
            f"| {solver.upper()} | {len(group)} | {group.delta_pp.mean():+.3f} | "
            f"{group.delta_usd.mean():+.2f} | {group.adaptive_share.mean():.2%} |"
        )
    lines += [
        "",
        "## 固定分区求解对照",
        "",
        (
            "表中差距为训练实例上的可行解成本相对整数规划下界的比例，按有界可行实例平均。"
            "训练实例最优性不保证验证集最优。"
        ),
        "",
        "| 方法 | 最优或局部终止 | 超时 | 不可行 | 平均耗时（秒） | 平均差距 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in ("E3", "E4", "E6", "E7"):
        group = runtimes[runtimes.exp == method]
        counts = Counter(group.status)
        gap = group["relative_to_bound"].mean() if "relative_to_bound" in group else np.nan
        gap_text = f"{gap:.4%}" if np.isfinite(gap) else "—"
        lines.append(
            f"| {LABELS[method]} | {counts['optimal'] + counts['local']} | {counts['limit']} | "
            f"{counts['infeasible']} | {group.seconds.mean():.4f} | {gap_text} |"
        )
    lines += ["", "![各配置在训练内部交叉验证上的成本和准确率](frontier.png)", ""]
    (dest / "report.md").write_text("\n".join(lines), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
    df = pd.DataFrame(raw)
    full = (
        df[df.complete]
        .groupby(["exp", "tag"])
        .agg(cost=("total", "mean"), acc=("accuracy", "mean"), n=("seed", "size"))
        .reset_index()
    )
    full = full[full.n == len(seeds)].sort_values(["cost", "acc"], ascending=[True, False])
    labels = ["GPT-5", "Quality", "Weighted", "A MILP", "A VND", "Ridge", "B MILP", "B VND"]
    for mode, group in full.groupby("exp"):
        ax.scatter(
            group.cost, group.acc * 100, s=30, alpha=0.75, label=f"{mode} {labels[int(mode[1:])]}"
        )
    front = full[full.acc > full.acc.cummax().shift(1, fill_value=-1)]
    ax.step(front.cost, front.acc * 100, where="post", color="#304675", lw=1.2, label="Frontier")
    ax.axhline(means.loc["E0", "accuracy"] * 100, color="#a35b30", linewidth=1, ls="--")
    ax.set(
        xlabel="Training partition cost (USD)",
        ylabel="Macro accuracy (%)",
        title="Out-of-fold validation · configurations complete across all seeds",
    )
    ax.grid(alpha=0.15)
    ax.legend(ncol=3, fontsize=8)
    fig.savefig(dest / "frontier.png", dpi=160)
    plt.close(fig)
    print("\n".join(lines))
