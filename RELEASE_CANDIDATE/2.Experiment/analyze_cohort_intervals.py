"""Recompute uncertainty intervals with evaluation cohorts as independent units.

The formal experiments use five training seeds, each paired with a disjoint
evaluation cohort.  This audit first averages episodes within each cohort and
then applies a two-sided Student-t interval to the five cohort means.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "3.Results"
OUTPUT = RESULTS / "cohort_intervals"
T_CRITICAL_95 = {2: 12.706204736432095, 3: 4.302652729696142,
                 4: 3.182446305284263, 5: 2.7764451051977987}

METRICS = {
    "is_success": (100.0, "percentage_points"),
    "is_collision": (100.0, "percentage_points"),
    "separation_violation": (100.0, "percentage_points"),
    "procedure_compliance": (100.0, "percentage_points"),
    "slot_error_steps": (1.0, "steps"),
    "min_intruder_sep_m": (1.0, "m"),
    "minimum_separation_m": (1.0, "m"),
    "flight_time_s": (1.0, "s"),
    "route_length_km": (1.0, "km"),
    "mean_replan_ms": (1.0, "ms"),
    "mean_aoi_steps": (1.0, "steps"),
    "packet_delivery_rate": (100.0, "percentage_points"),
}


def _cohort_intervals(frame, group_columns, metrics, cohort_column="eval_cohort"):
    records = []
    grouped = frame.groupby(group_columns, dropna=False, sort=True)
    for group_key, group in grouped:
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        group_values = dict(zip(group_columns, group_key))
        for metric in metrics:
            if metric not in group:
                continue
            scale, unit = METRICS[metric]
            values = pd.to_numeric(group[metric], errors="coerce")
            working = group.loc[values.notna(), [cohort_column]].copy()
            working[metric] = values.loc[values.notna()].to_numpy() * scale
            cohort_means = (
                working.groupby(cohort_column, sort=True)[metric].mean().dropna()
            )
            count = int(len(cohort_means))
            if count == 0:
                continue
            mean = float(cohort_means.mean()) if count else np.nan
            standard_deviation = (
                float(cohort_means.std(ddof=1)) if count >= 2 else np.nan
            )
            if count >= 2:
                critical = T_CRITICAL_95.get(count, 1.959963984540054)
                half_width = critical * standard_deviation / np.sqrt(count)
                low, high = mean - half_width, mean + half_width
            else:
                low, high = np.nan, np.nan
            record = {
                **group_values,
                "metric": metric,
                "unit": unit,
                "episode_count": int(values.notna().sum()),
                "cohort_count": count,
                "mean_of_cohort_means": mean,
                "cohort_standard_deviation": standard_deviation,
                "cohort_t_95_low": low,
                "cohort_t_95_high": high,
                "cohort_means": "|".join(
                    f"{int(index)}:{value:.10g}"
                    for index, value in cohort_means.items()
                ),
            }
            records.append(record)
    return pd.DataFrame(records)


def _main_outputs():
    source = RESULTS / "main_formal" / "main_episode_results.csv"
    frame = pd.read_csv(source)
    metrics = [
        "is_success", "is_collision", "separation_violation",
        "procedure_compliance", "slot_error_steps", "min_intruder_sep_m",
        "flight_time_s", "route_length_km", "mean_replan_ms",
    ]
    scenario = _cohort_intervals(frame, ["method", "scenario"], metrics)
    aggregate = _cohort_intervals(frame, ["method"], metrics)
    return source, scenario, aggregate


def _communication_outputs():
    source = (
        RESULTS / "communication_formal" / "communication_results.csv"
    )
    frame = pd.read_csv(source)
    metrics = [
        "is_success", "is_collision", "separation_violation",
        "procedure_compliance", "slot_error_steps", "min_intruder_sep_m",
        "mean_aoi_steps", "packet_delivery_rate",
    ]
    scenario = _cohort_intervals(
        frame, ["communication_condition", "scenario"], metrics
    )
    aggregate = _cohort_intervals(frame, ["communication_condition"], metrics)

    identity = ["scenario", "train_seed", "eval_cohort", "eval_seed"]
    ideal = frame[frame.communication_condition.eq("ideal")][identity + metrics]
    stressed = frame[~frame.communication_condition.eq("ideal")]
    paired = stressed.merge(
        ideal,
        on=identity,
        how="inner",
        suffixes=("", "_ideal"),
        validate="many_to_one",
    )
    effect_metrics = []
    for metric in metrics:
        effect = f"delta_{metric}"
        paired[effect] = paired[metric] - paired[f"{metric}_ideal"]
        METRICS[effect] = METRICS[metric]
        effect_metrics.append(effect)
    effects = _cohort_intervals(
        paired, ["communication_condition"], effect_metrics
    )
    effects["metric"] = effects.metric.str.removeprefix("delta_")
    return source, scenario, aggregate, effects


def _ablation_outputs():
    source = (
        RESULTS / "ablation_formal" / "paired_variant_differences.csv"
    )
    frame = pd.read_csv(source)
    base_metrics = [
        "is_success", "is_collision", "separation_violation",
        "procedure_compliance", "slot_error_steps", "min_intruder_sep_m",
        "flight_time_s", "route_length_km",
    ]
    effect_metrics = []
    for metric in base_metrics:
        effect = f"variant_minus_full_{metric}"
        METRICS[effect] = METRICS[metric]
        effect_metrics.append(effect)
    effects = _cohort_intervals(
        frame,
        ["ablation_group", "communication_condition", "variant"],
        effect_metrics,
    )
    effects["metric"] = effects.metric.str.removeprefix("variant_minus_full_")
    return source, effects


def _multi_agent_outputs():
    source = (
        RESULTS / "multi_agent_formal" / "multi_agent_results.csv"
    )
    frame = pd.read_csv(source)
    metrics = [
        "is_success", "is_collision", "separation_violation",
        "procedure_compliance", "slot_error_steps", "minimum_separation_m",
        "mean_aoi_steps", "packet_delivery_rate",
    ]
    by_fleet = _cohort_intervals(frame, ["mode", "num_agents"], metrics)
    pooled = _cohort_intervals(frame, ["mode"], metrics)
    return source, by_fleet, pooled


def _validate_cohort_counts(name, frame):
    invalid = frame[frame.cohort_count.ne(5)].copy()
    if invalid.empty:
        return pd.DataFrame()
    invalid.insert(0, "output_file", name)
    return invalid


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sources = []

    main_source, main_scenario, main_aggregate = _main_outputs()
    sources.append(main_source)
    communication = _communication_outputs()
    sources.append(communication[0])
    ablation_source, ablation_effects = _ablation_outputs()
    sources.append(ablation_source)
    multi = _multi_agent_outputs()
    sources.append(multi[0])

    outputs = {
        "main_scenario_cohort_t95.csv": main_scenario,
        "main_aggregate_cohort_t95.csv": main_aggregate,
        "communication_scenario_cohort_t95.csv": communication[1],
        "communication_aggregate_cohort_t95.csv": communication[2],
        "communication_paired_effect_cohort_t95.csv": communication[3],
        "ablation_paired_effect_cohort_t95.csv": ablation_effects,
        "multi_agent_fleet_cohort_t95.csv": multi[1],
        "multi_agent_pooled_cohort_t95.csv": multi[2],
    }
    incomplete = []
    for name, frame in outputs.items():
        incomplete.append(_validate_cohort_counts(name, frame))
        frame.to_csv(OUTPUT / name, index=False, float_format="%.10g")
    incomplete = pd.concat(incomplete, ignore_index=True)
    incomplete.to_csv(
        OUTPUT / "incomplete_cohort_groups.csv", index=False,
        float_format="%.10g"
    )

    manifest = {
        "method": (
            "Two-sided 95% Student-t interval across five evaluation-cohort "
            "means; episodes are averaged within cohort before inference."
        ),
        "t_critical_df4": T_CRITICAL_95[5],
        "source_files": [str(path.relative_to(ROOT)) for path in sources],
        "output_files": list(outputs),
        "cohort_validation": (
            "all output groups contain five cohorts"
            if incomplete.empty
            else f"{len(incomplete)} non-plotted groups contain fewer than five "
                 "cohorts; see incomplete_cohort_groups.csv"
        ),
    }
    (OUTPUT / "audit_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Wrote {len(outputs)} interval tables to {OUTPUT}")


if __name__ == "__main__":
    main()
