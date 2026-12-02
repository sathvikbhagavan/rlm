"""Reconcile full-answer chain F1 with the fixed question and model weights of the paper."""

from __future__ import annotations

import argparse
import math
import statistics
from pathlib import Path

from build_capability_split import capability_summaries, read_csv, write_csv


def matches(row, key):
    return all(row[k] == v for k, v in key.items())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, default=Path("paper_plots/gold/iclr2027"))
    parser.add_argument(
        "--audit",
        type=Path,
        default=Path("paper_plots/gold/source_packs/chain_full_answer_scores.csv"),
    )
    args = parser.parse_args()
    frozen = read_csv(args.gold / "final_arm_records.csv")
    overlay = {r["run_id"]: r for r in read_csv(args.audit)}
    affected = [r for r in frozen if r["task"] in {"tier4/task13", "tier4/task16"}]
    assert {r["run_id"] for r in affected} == overlay.keys()
    for row in affected:
        audit = overlay[row["run_id"]]
        assert row["f1"] == audit["historical_f1"] and row["task"] == audit["task"]
        assert 0 <= float(audit["lower_f1"]) <= float(audit["upper_f1"]) <= 1
    output = args.gold / "chain_score_correction"
    observed = {
        r["capability_group"]: r for r in read_csv(args.gold / "capability_split/across_models.csv")
    }
    groups = {}
    for endpoint in ("historical", "lower", "upper"):
        updated = [dict(r) for r in frozen]
        for row in updated:
            if row["run_id"] in overlay and row["status"] == "succeeded":
                row["f1"] = overlay[row["run_id"]][endpoint + "_f1"]
        _, across = capability_summaries(updated)
        for r in across:
            group = r["capability_group"]
            entry = groups.setdefault(group, {"capability_group": group})
            for metric in ("across_model_mean_f1", "minimum_model_f1", "maximum_model_f1"):
                value = r[metric]
                if endpoint == "historical":
                    assert math.isclose(value, float(observed[group][metric]), abs_tol=1e-12)
                entry[endpoint + "_" + metric] = value
    write_csv(output / "capability.csv", list(groups.values()))
    model_rows = read_csv(args.gold / "tier_scaling.csv")
    across = [r for r in read_csv(args.gold / "tier_scaling_across_models.csv") if r["tier"] == "4"]
    tier = []
    for published in across:
        scores = {"historical": [], "lower": [], "upper": []}
        for model in published["included_models"].split(";"):
            key = dict(
                model=model, method=published["method"], context=published["context"], tier="4"
            )
            (model_score,) = [r for r in model_rows if matches(r, key)]
            rows = [
                r
                for r in frozen
                if matches(r, key) and (r["status"] == "failed" or r["score_available"] == "True")
            ]
            denominator = sum(int(r["question_count"]) for r in rows)
            assert denominator == int(model_score["resolved_trajectories"])
            for endpoint in scores:
                weighted = 0.0
                for row in rows:
                    score = float(row["f1"] or 0.0)
                    if row["run_id"] in overlay and endpoint != "historical":
                        score = float(overlay[row["run_id"]][endpoint + "_f1"])
                    weighted += int(row["question_count"]) * score
                mean = weighted / denominator
                if endpoint == "historical":
                    assert math.isclose(mean, float(model_score["f1"]), abs_tol=1e-12)
                scores[endpoint].append(mean)
        means = {e: statistics.mean(v) for e, v in scores.items()}
        assert math.isclose(means["historical"], float(published["mean_f1"]), abs_tol=1e-12)
        tier.append(dict(method=published["method"], context=published["context"], **means))
    write_csv(output / "tier4.csv", tier)


if __name__ == "__main__":
    main()
