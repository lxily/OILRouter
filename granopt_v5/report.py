"""Training-only development and nested accuracy/cost comparisons."""

from collections import defaultdict

import numpy as np
import pandas as pd

from granopt.common import SEEDS, read_json

from .experiment import RUN, config, validated
from .nested import FAMILIES, fingerprint
from .pareto import frontier, select
from .release import check_frozen

LABELS = {
    "V1": "原始自动选择",
    "control": "固定文本分区",
    "K0": "固定 K-Means",
    "V2-K": "鲁棒 K-Means",
    "V2": "鲁棒文本分区",
    "V3": "联合划分",
    "V4-start": "鲁棒二分初解",
    "V4": "鲁棒联合搜索",
    "V5-B": "帕累托预算约束",
    "V5-Q": "帕累托得分约束",
    "balanced": "V5 全部候选达标选择",
}


def entry(seed, name, score, tag=""):
    return {
        "seed": seed,
        "name": name,
        "tag": tag,
        "accuracy": score["accuracy"],
        "delta_pp": 100 * score["delta"],
        "cost": score["total"],
        "saving": score["saving"],
        "meets": score["delta"] >= -1e-12,
    }


def reduce(rows):
    df = pd.DataFrame(rows)
    if not df.empty:
        return df.groupby("name", sort=False).agg(
            accuracy=("accuracy", "mean"),
            delta_pp=("delta_pp", "mean"),
            cost=("cost", "mean"),
            saving=("saving", "mean"),
            meets=("meets", "sum"),
        )
    return df


def results_table(frame, order):
    lines = [
        "| 方法或配置 | 宏平均准确率 | 相对 GPT-5（百分点） | 平均费用（美元） | 费用降幅 | 达标种子 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in order:
        if name not in frame.index:
            continue
        r = frame.loc[name]
        lines.append(
            f"| {name} {LABELS.get(name, '')} | {r.accuracy:.3%} | {r.delta_pp:+.3f} | "
            f"{r.cost:.2f} | {r.saving:.2%} | {int(r.meets)}/5 |"
        )
    return lines


def report():
    dest = RUN / "report"
    dest.mkdir(exist_ok=True)
    cfg = config()
    dev, ablation, outer, all_configs, trace, ds = [], [], [], [], [], []
    logs = defaultdict(list)
    gates = []
    names = None
    for seed in SEEDS:
        v = validated(seed)
        scores = v["validation"]
        selected = select(scores, cfg)
        if check_frozen(seed)["selection"] != selected:
            raise ValueError("Frozen decisions and validation differ")
        names = list(selected)
        gates.extend(r["gate_accuracy"] for r in v["progress"])
        front = set(frontier(scores))
        for tag, score in scores.items():
            family = tag.split("/")[0]
            logs[family].extend(score["logs"])
            all_configs.append({**entry(seed, family, score, tag), "frontier": tag in front})
        for name, tag in selected.items():
            dev.append(entry(seed, name, scores[tag], tag))
        for family in FAMILIES:
            sub = {t: s for t, s in scores.items() if t.startswith(family + "/")}
            key = select(sub, cfg)["balanced"]
            ablation.append(entry(seed, family, scores[key], key))
        path = RUN / str(seed) / "nested" / "metrics.json"
        if path.exists():
            nested = read_json(path)
            if nested["token"] != fingerprint(seed):
                raise ValueError("Nested protocol changed. Run python -m granopt_v5.nested")
            for name, row in nested["metrics"].items():
                outer.append(entry(seed, name, row))
                for task, score in row["by_task"].items():
                    ds.append(
                        {
                            "seed": seed,
                            "name": name,
                            "task": task,
                            "accuracy": score,
                            "reference": nested["baseline"]["by_task"][task],
                        }
                    )
            for fold, choices in enumerate(nested["choices"]):
                for n, t in choices.items():
                    trace.append({"seed": seed, "fold": fold, "name": n, "selected": t})
    if len({r["seed"] for r in outer}) != 5:
        outer, ds, trace = [], [], []
    for stem, rows in [
        ("development", dev),
        ("methods", ablation),
        ("all_configs", all_configs),
        ("nested", outer),
        ("nested_tasks", ds),
        ("nested_choices", trace),
    ]:
        if rows:
            pd.DataFrame(rows).to_csv(dest / f"{stem}.csv", index=False)
    d, a, n = reduce(dev), reduce(ablation), reduce(outer)
    v4 = logs["V4"]
    repairs = sum(l["repair_gain"] > 1e-10 for l in v4)
    verified = sum(l["gap"] <= 1e-10 for l in v4)
    lines = [
        "# GranOpt-Router V1 至 V5 实验记录",
        "",
        (
            "本报告只使用各官方训练划分。每个数据集等权，先按种子汇总，再对五个种子取平均。"
            "费用降幅是各种子相对自身 GPT-5 参考费用的降幅均值。未达标行只表示费用变化。"
        ),
        "",
    ]
    if outer:
        lines += [
            "## 嵌套验证对照",
            "",
            (
                "外层三折，内层三折。V1 依原流程在内层选参，V5 在内层筛选后重新拟合。"
                "每个外层折的题目不参与该折的分区、拟合及筛选。以下各行均使用相同外层划分。"
                "数据与开发集重叠，不能视为新的独立测试集。"
            ),
            "",
        ]
        lines += results_table(n, ["V1", *FAMILIES, "balanced"])
        lines += [
            "",
            "## 16 档配置的嵌套验证",
            "",
            (
                "正负数字表示内层相对参考值的准确率门槛，单位为百分点。折外表现可能偏离门槛。"
                "quality 选最高准确率。balanced 选不低于参考值且费用最低的候选。"
            ),
            "",
        ]
        lines += results_table(n, names)
        n.to_csv(dest / "nested_mean.csv")
    lines += [
        "",
        "## 五折开发结果",
        "",
        (
            "同一批折用于筛选和汇总，可能高估实际表现。前一版使用相同口径得到 45.69% 的费用降幅。"
            "超过参考线的组合优先选费用最低者。若没有达标组合则显示最高准确率者。"
        ),
        "",
    ]
    lines += results_table(a, FAMILIES)
    lines += ["", *results_table(d, names)]
    lines += [
        "",
        "## 搜索检查",
        "",
        f"- 五折验证中，辅助文本分类的平均准确率为 {np.mean(gates):.2%}。它描述分区能力。",
        (
            f"- V4 运行 {len(v4)} 次。大邻域修复有 {repairs} 次改进了初始训练目标，"
            f"{verified} 次达到相同候选集合的动态规划上界。最大加权目标差距为 {max(l['gap'] for l in v4):.6f}。"
        ),
        "- 该上界只适用于当前菜单、风险系数和价格。分区空间受限，训练目标的改进也可能无法泛化。",
        "- 详细记录见 development.csv、all_configs.csv、methods.csv。嵌套结果可在 nested.csv 和 nested_choices.csv 中复核。",
        "",
        "![配置效果](frontier.png)",
        "",
    ]
    (dest / "report.md").write_text("\n".join(lines), encoding="utf8")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.8, 5.2), layout="constrained")
    for df, label, col, mark in [
        (d, "Development (5-fold)", "#406daf", "o"),
        (n, "Nested (3 x 3)", "#008575", "s"),
    ]:
        if df.empty:
            continue
        series = df.loc[names]
        ax.plot(
            100 * series.saving, series.delta_pp, marker=mark, color=col, ms=4, lw=1.6, label=label
        )
        focus = df.loc["balanced"]
        ax.scatter(100 * focus.saving, focus.delta_pp, marker=mark, color=col, s=65, zorder=3)
    if outer:
        r = n.loc["V1"]
        ax.scatter(100 * r.saving, r.delta_pp, marker="D", color="#b56a16", s=55, label="V1 nested")
        r = n.loc["balanced"]
        ax.annotate(
            "V5 balanced",
            (100 * r.saving, r.delta_pp),
            xytext=(12, 22),
            textcoords="offset points",
            arrowprops={"arrowstyle": "-", "color": "#008575"},
        )
    ax.axhline(0, color="#666666", ls="--", lw=1)
    ax.set(
        title="GranOpt · training-only evaluation",
        xlabel="Cost reduction vs GPT-5 (%)",
        ylabel="Macro accuracy change (percentage points)",
    )
    ax.legend(loc="lower left")
    ax.grid(alpha=0.15)
    fig.savefig(dest / "frontier.png", dpi=160)
    plt.close(fig)
    print("Wrote", dest, flush=True)
