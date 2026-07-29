from __future__ import annotations

import argparse
import os
import time

import pandas as pd

from experiment_suite import COMMUNICATION_SCENARIOS, MAIN_SCENARIOS
from run_ablation import (
    FULL,
    NO_AOI,
    NO_MEMORY,
    SHARED_POLICY,
    NO_SHIELD,
    _metric_summary,
    _paired_effect_summary,
    _paired_results,
)
from run_main import _atomic_csv, _atomic_json


EXPECTED_DESIGN = {
    ("structural", "ideal"): {
        "variants": (FULL, NO_MEMORY, SHARED_POLICY, NO_SHIELD),
        "scenarios": tuple(MAIN_SCENARIOS),
    },
    ("context", "delay_3_loss_20"): {
        "variants": (FULL, NO_MEMORY, SHARED_POLICY),
        "scenarios": tuple(COMMUNICATION_SCENARIOS),
    },
    ("communication", "delay_3_loss_20"): {
        "variants": (FULL, NO_AOI),
        "scenarios": tuple(COMMUNICATION_SCENARIOS),
    },
}


def _validate_design(frame, episodes_per_cell):
    required = {
        "ablation_group",
        "communication_condition",
        "variant",
        "scenario",
        "train_seed",
        "eval_cohort",
        "eval_seed",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Ablation data are missing columns: {missing}")

    expected_cells = set()
    for (group, condition), design in EXPECTED_DESIGN.items():
        expected_cells.update(
            (group, condition, variant, scenario)
            for variant in design["variants"]
            for scenario in design["scenarios"]
        )
    cell_counts = frame.groupby(
        [
            "ablation_group",
            "communication_condition",
            "variant",
            "scenario",
        ],
        dropna=False,
    ).size()
    actual_cells = set(cell_counts.index.tolist())
    if actual_cells != expected_cells:
        raise ValueError(
            "Final ablation cells do not match the declared design: "
            f"missing={sorted(expected_cells - actual_cells)}, "
            f"unexpected={sorted(actual_cells - expected_cells)}"
        )
    invalid_counts = cell_counts[cell_counts.ne(int(episodes_per_cell))]
    if not invalid_counts.empty:
        raise ValueError(f"Unexpected rows per cell: {invalid_counts.to_dict()}")

    duplicate_count = int(
        frame.duplicated(
            [
                "ablation_group",
                "communication_condition",
                "variant",
                "scenario",
                "eval_seed",
            ]
        ).sum()
    )
    if duplicate_count:
        raise ValueError(f"Found {duplicate_count} duplicate evaluation keys")

    seed_mismatch_count = 0
    for (group, condition), subset in frame.groupby(
        ["ablation_group", "communication_condition"]
    ):
        full_keys = set(
            zip(
                subset.loc[subset["variant"].eq(FULL), "scenario"],
                subset.loc[subset["variant"].eq(FULL), "eval_seed"].astype(int),
            )
        )
        for variant in sorted(set(subset["variant"]) - {FULL}):
            candidate = subset[subset["variant"].eq(variant)]
            candidate_keys = set(
                zip(candidate["scenario"], candidate["eval_seed"].astype(int))
            )
            seed_mismatch_count += len(full_keys.symmetric_difference(candidate_keys))
    if seed_mismatch_count:
        raise ValueError(f"Found {seed_mismatch_count} unmatched paired seed keys")

    return {
        "cell_count": len(cell_counts),
        "rows_per_cell": int(episodes_per_cell),
        "duplicate_evaluation_keys": duplicate_count,
        "paired_seed_symmetric_difference_count": seed_mismatch_count,
    }


def _write_outputs(frame, outdir, audit):
    os.makedirs(outdir, exist_ok=True)
    frame = frame.sort_values(
        [
            "ablation_group",
            "communication_condition",
            "variant",
            "scenario",
            "eval_seed",
        ]
    ).reset_index(drop=True)
    _atomic_csv(frame, os.path.join(outdir, "ablation_results.csv"))
    common = ["ablation_group", "communication_condition", "variant"]
    _atomic_csv(
        _metric_summary(frame, common),
        os.path.join(outdir, "ablation_summary_overall.csv"),
    )
    _atomic_csv(
        _metric_summary(frame, common + ["scenario"]),
        os.path.join(outdir, "ablation_summary_by_scenario.csv"),
    )
    _atomic_csv(
        _metric_summary(frame, common + ["eval_cohort"]),
        os.path.join(outdir, "ablation_summary_by_cohort.csv"),
    )
    paired = _paired_results(frame)
    _atomic_csv(
        paired,
        os.path.join(outdir, "paired_variant_differences.csv"),
    )
    _atomic_csv(
        _paired_effect_summary(paired),
        os.path.join(outdir, "paired_effect_summary.csv"),
    )

    critical_fields = [
        "is_success",
        "is_collision",
        "separation_violation",
        "flight_time_s",
        "route_length_km",
    ]
    quality = {
        **audit,
        "rows": len(frame),
        "expected_rows": 9750,
        "is_complete": len(frame) == 9750,
        "missing_critical_values": int(frame[critical_fields].isna().sum().sum()),
        "groups": sorted(frame["ablation_group"].unique().tolist()),
        "generated_at_unix": time.time(),
    }
    _atomic_json(quality, os.path.join(outdir, "quality_report.json"))


def main():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_root = os.path.join(project_root, "3.Results")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--structural-results",
        default=os.path.join(
            results_root,
            "structural_ablation_formal",
            "structural_ablation_results.csv",
        ),
    )
    parser.add_argument(
        "--communication-results",
        default=os.path.join(
            results_root,
            "policy_ablation_formal",
            "ablation_results.csv",
        ),
    )
    parser.add_argument(
        "--outdir",
        default=os.path.join(results_root, "ablation_formal"),
    )
    parser.add_argument("--episodes-per-cell", type=int, default=250)
    args = parser.parse_args()

    structural = pd.read_csv(os.path.abspath(args.structural_results))
    communication = pd.read_csv(os.path.abspath(args.communication_results))
    structural = structural[structural["ablation_group"].eq("structural")].copy()
    communication = communication[
        communication["ablation_group"].isin(("context", "communication"))
    ].copy()
    frame = pd.concat([structural, communication], ignore_index=True, sort=False)
    audit = _validate_design(frame, args.episodes_per_cell)
    _write_outputs(frame, os.path.abspath(args.outdir), audit)
    print(
        f"Built final ablation data set with {len(frame)} rows and "
        f"{audit['cell_count']} complete cells.",
        flush=True,
    )


if __name__ == "__main__":
    main()
