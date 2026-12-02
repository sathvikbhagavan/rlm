"""Render appendix F1 panels using full submissions and bounds for lost predictions."""

from __future__ import annotations

import argparse
import math
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import plot_control_appendix as controls
import plot_main_results as main_plots
import plot_model_appendix as profiles
from build_capability_split import read_csv
from build_model_appendix import summarize_model


def corrected_records(rows, audit, endpoint):
    return [
        {**r, "f1": audit[r["run_id"]][endpoint + "_f1"]}
        if r["status"] == "succeeded" and r["run_id"] in audit
        else r
        for r in rows
    ]


def show_bounds(axis, x, lower, upper, color, marker):
    if math.isclose(lower, upper, abs_tol=1e-12):
        axis.plot(x, lower, color=color, marker=marker, ms=4, linestyle="none")
    else:
        axis.vlines(x, lower, upper, color=color, lw=1.5)
        axis.plot([x, x], [lower, upper], color=color, marker="_", linestyle="none", ms=5)


def save(figure, out, name):
    figure.savefig(
        out / (name + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.02,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(figure)


def profile(model, gold, endpoints, out):
    tier_rows = read_csv(gold / "model_appendix" / model / "tier_metrics.csv")
    task_rows = read_csv(gold / "model_appendix" / model / "task_f1.csv")
    by_tier, by_task = {}, {}
    for endpoint, records in endpoints.items():
        tiers, tasks = summarize_model(records, model)
        for src, dest, key in [(tiers, by_tier, "tier"), (tasks, by_task, "task")]:
            for row in src:
                dest.setdefault((str(row[key]), row["method"], row["context"]), {})[endpoint] = row[
                    "f1_mean"
                ]
    core = tuple(
        m
        for m in profiles.CORE_METRICS
        if m[0] != "cost_usd" or model not in {"qwen3.5", "deepseek-v4-flash"}
    )
    contexts = sorted({r["context"] for r in tier_rows}, key=profiles.CONTEXT_ORDER.get)
    for row in tier_rows:
        if row["tier"] == "4":
            k = (row["tier"], row["method"], row["context"])
            assert math.isclose(float(row["f1_mean"]), by_tier[k]["historical"], abs_tol=1e-10)
            row["f1_mean"] = ""
    figure = profiles.metric_page(tier_rows, core)
    for (tier, method, ctx), s in by_tier.items():
        if tier != "4":
            continue
        x = contexts.index(ctx) + 0.08 * (profiles.METHODS.index(method) - 1)
        show_bounds(
            figure.axes[3],
            x,
            s["lower"],
            s["upper"],
            profiles.METHOD_COLORS[method],
            profiles.METHOD_MARKERS[method],
        )
    prefix = model.replace(".", "_")
    save(figure, out, prefix + "_core_metrics")
    bounds = {}
    for r in task_rows:
        if r["task"] not in {"tier4/task13", "tier4/task16"}:
            continue
        key = (r["task"], r["method"], r["context"])
        s = by_task[key]
        assert math.isclose(float(r["f1_mean"]), s["historical"], abs_tol=1e-10)
        if math.isclose(s["lower"], s["upper"], abs_tol=1e-12):
            r["f1_mean"] = str(s["lower"])
        else:
            r["f1_mean"] = ""
            bounds[key] = (s["lower"], s["upper"])
    figure = profiles.task_heatmap(task_rows)
    tasks = list(dict.fromkeys(r["task"] for r in task_rows))
    present = {(r["method"], r["context"]) for r in task_rows}
    columns = [c for c in profiles.COLUMN_ORDER if c in present]
    for (task, method, ctx), (lo, hi) in bounds.items():
        figure.axes[0].text(
            columns.index((method, ctx)),
            tasks.index(task),
            f"{lo:.2f}–{hi:.2f}",
            ha="center",
            va="center",
            fontsize=5.7,
            color="#222",
        )
    save(figure, out, prefix + "_task_heatmap")


def frontier(endpoints, out, per_model):
    rows = endpoints["historical"]
    if per_model:
        fig = main_plots.plot_efficiency_frontier_by_model(rows)
        panels = [(fig.axes[4 * i + 3], model) for i, model in enumerate(main_plots.PAID_MODELS)]
    else:
        fig = main_plots.plot_efficiency_frontier(rows)
        panels = [(fig.axes[3], None)]
    for axis, model in panels:
        for artist in list(axis.lines) + list(axis.collections):
            artist.remove()
        if model:
            points = [
                main_plots.efficiency_points(endpoints[e], model=model) for e in ("lower", "upper")
            ]
            idx = 1
        else:
            points = [
                main_plots.aggregate_efficiency_points(endpoints[e]) for e in ("lower", "upper")
            ]
            idx = 2
        for k, low in points[0].items():
            tier, method, context = k
            if tier == 4:
                hi = points[1][k]
                assert low[0] == hi[0]
                show_bounds(
                    axis,
                    low[0],
                    low[idx],
                    hi[idx],
                    main_plots.METHOD_COLORS[method],
                    main_plots.CONTEXT_MARKERS[context],
                )
    save(fig, out, "efficiency_frontier_by_model" if per_model else "efficiency_frontier")


def oracle_panel(gold, out):
    rows = read_csv(gold / "causal_controls/records.csv")
    audits = {
        r["run_id"]: r
        for r in read_csv(gold.parent / "source_packs/fg_rule_control_full_answer.csv")
    }
    for r in rows:
        if r["run_id"] in audits:
            assert math.isclose(float(r["f1"]), float(audits[r["run_id"]]["historical_f1"]))
            r["f1"] = audits[r["run_id"]]["lower_f1"]
    fig = controls.oracle_heatmaps(rows)
    relation = list(controls.ORACLE_TASKS).index("tier4/task13")
    columns = [
        (ctx, arm) for ctx in controls.CONTEXTS for arm in ("ordinary", "predicate", "executor")
    ]
    for ax, model in zip(fig.axes[:2], ("Qwen 3.5", "Claude Haiku 4.5"), strict=True):
        image = ax.images[0]
        matrix = image.get_array().copy()
        for j, (ctx, arm) in enumerate(columns):
            selection = [
                r
                for r in audits.values()
                if r["context"] == ctx
                and r["arm"] == arm
                and (arm == "executor" or r["model"] == model)
            ]
            lo, hi = (
                statistics.mean(float(r[e + "_f1"]) for r in selection) for e in ("lower", "upper")
            )
            if math.isclose(lo, hi, abs_tol=1e-12):
                continue
            matrix[relation, j] = float("nan")
            (text,) = [t for t in ax.texts if t.get_position() == (j, relation)]
            text.set_text(f"{lo:.2f}–{hi:.2f}")
            text.set_color("#222")
            text.set_fontsize(6.0)
        image.set_data(matrix)
    save(fig, out, "oracle_task_context_heatmaps")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, default=Path("paper_plots/gold/iclr2027"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = read_csv(args.gold / "final_arm_records.csv")
    audit = {
        r["run_id"]: r
        for r in read_csv(args.gold.parent / "source_packs/chain_full_answer_scores.csv")
    }
    endpoints = {
        "historical": rows,
        **{e: corrected_records(rows, audit, e) for e in ("lower", "upper")},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for model in sorted({r["model"] for r in rows}):
        profile(model, args.gold, endpoints, args.output)
    oracle_panel(args.gold, args.output)
    for individual in (False, True):
        frontier(endpoints, args.output, individual)


if __name__ == "__main__":
    main()
