from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from config import EnvConfig
from environment import CommunicationAwareAirspaceEnv
from experiment_suite import MAIN_SCENARIOS, run_episode
from run_ablation import (
    FULL,
    GENERATOR_REVISION,
    NO_MEMORY,
    SHARED_POLICY,
    NO_SHIELD,
    _ablation_source_fingerprint,
    _main_full_checkpoint_matches,
    _metric_summary,
    _paired_effect_summary,
    _paired_results,
    _variant_checkpoint_matches,
)
from run_main import (
    _atomic_csv,
    _atomic_json,
    _prevent_windows_sleep,
    _restore_windows_sleep,
    _source_fingerprint,
)
from scenarios import build_env_config
from train_ablations import _configure_worker, _load_policy


EVALUATED_VARIANTS = (NO_MEMORY, SHARED_POLICY, NO_SHIELD)


def _slug(value):
    return "_".join(
        part for part in "".join(
            character.lower() if character.isalnum() else " "
            for character in str(value)
        ).split()
        if part
    )


def _parse_csv(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def _expected_seed(scenario, cohort, episode_zero_based):
    return (
        100000
        + int(cohort) * 10000
        + MAIN_SCENARIOS.index(scenario) * 1000
        + int(episode_zero_based)
    )


def _load_full_rows(path, scenarios, seeds, cohorts, episodes):
    frame = pd.read_csv(path)
    required = {
        "method",
        "scenario",
        "train_seed",
        "eval_cohort",
        "eval_seed",
        "episode",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Main result file is missing columns: {missing}")

    selected = frame[
        frame["method"].eq("PATH-RS")
        & frame["scenario"].isin(scenarios)
        & frame["train_seed"].astype(int).isin(seeds)
        & frame["eval_cohort"].astype(int).isin(cohorts)
    ].copy()
    expected_keys = {
        (scenario, seed, cohort, _expected_seed(scenario, cohort, episode))
        for scenario in scenarios
        for seed, cohort in zip(seeds, cohorts)
        for episode in range(episodes)
    }
    actual_keys = set(
        zip(
            selected["scenario"],
            selected["train_seed"].astype(int),
            selected["eval_cohort"].astype(int),
            selected["eval_seed"].astype(int),
        )
    )
    if len(selected) != len(expected_keys) or actual_keys != expected_keys:
        missing_count = len(expected_keys - actual_keys)
        unexpected_count = len(actual_keys - expected_keys)
        raise ValueError(
            "PATH-RS main rows do not match the requested paired design: "
            f"rows={len(selected)}, expected={len(expected_keys)}, "
            f"missing_keys={missing_count}, unexpected_keys={unexpected_count}"
        )
    if selected.duplicated(
        ["scenario", "train_seed", "eval_cohort", "eval_seed"]
    ).any():
        raise ValueError("PATH-RS main rows contain duplicate evaluation keys")

    selected["ablation_group"] = "structural"
    selected["communication_condition"] = "ideal"
    selected["variant"] = FULL
    selected["model_variant"] = FULL
    selected["communication_delay_steps"] = 0
    selected["packet_loss_rate"] = 0.0
    if "separation_violation" not in selected.columns:
        selected["separation_violation"] = (
            pd.to_numeric(selected["min_intruder_sep_m"], errors="coerce") < 1000.0
        ).astype(int)
    return selected


def _evaluation_job(payload):
    _configure_worker()
    variant = payload["variant"]
    model_variant = FULL if variant == NO_SHIELD else variant
    checkpoint_dir = (
        payload["main_checkpoint_dir"]
        if model_variant == FULL
        else payload["variant_checkpoint_dir"]
    )
    cfg = build_env_config(
        EnvConfig(), payload["scenario"], payload["level"]
    )
    env = CommunicationAwareAirspaceEnv(cfg, use_pbrs=True, use_fluid=True)
    policy = _load_policy(
        checkpoint_dir,
        payload["total_timesteps"],
        payload["seed"],
        model_variant,
        env,
        hard_shield=variant != NO_SHIELD,
        aoi=True,
    )

    rows = []
    started = time.perf_counter()
    episode_start = int(payload["episode_start"])
    for local_episode in range(int(payload["episodes"])):
        episode = episode_start + local_episode
        eval_seed = _expected_seed(
            payload["scenario"], payload["eval_cohort"], episode
        )
        np.random.seed(eval_seed)
        result = run_episode(
            env,
            lambda observation: policy.act(observation),
            eval_seed,
        )
        result.update(
            {
                "ablation_group": "structural",
                "communication_condition": "ideal",
                "variant": variant,
                "model_variant": model_variant,
                "scenario": payload["scenario"],
                "train_seed": int(payload["seed"]),
                "eval_cohort": int(payload["eval_cohort"]),
                "eval_seed": eval_seed,
                "episode": episode + 1,
                "communication_delay_steps": 0,
                "packet_loss_rate": 0.0,
            }
        )
        rows.append(result)
    return {"rows": rows, "seconds": time.perf_counter() - started, **payload}


def _cell_path(outdir, payload):
    first = int(payload["episode_start"]) + 1
    last = int(payload["episode_start"]) + int(payload["episodes"])
    return os.path.join(
        outdir,
        "cells",
        _slug(payload["variant"]),
        (
            f"{_slug(payload['scenario'])}_seed{payload['seed']}_"
            f"cohort{payload['eval_cohort']}_episodes{first}_{last}.csv"
        ),
    )


def _expected_cell_seeds(payload):
    start = int(payload["episode_start"])
    return {
        _expected_seed(payload["scenario"], payload["eval_cohort"], episode)
        for episode in range(start, start + int(payload["episodes"]))
    }


def _cell_is_complete(path, payload):
    if not os.path.exists(path):
        return False
    try:
        frame = pd.read_csv(path)
    except (OSError, ValueError):
        return False
    return bool(
        len(frame) == int(payload["episodes"])
        and set(frame["eval_seed"].astype(int)) == _expected_cell_seeds(payload)
        and frame["variant"].eq(payload["variant"]).all()
        and frame["scenario"].eq(payload["scenario"]).all()
        and frame["train_seed"].eq(int(payload["seed"])).all()
    )


def _prepare(frame):
    frame = frame.copy()
    frame["separation_violation"] = (
        pd.to_numeric(frame["min_intruder_sep_m"], errors="coerce") < 1000.0
    ).astype(int)
    return frame


def _collect_variant_cells(outdir):
    root = os.path.join(outdir, "cells")
    paths = []
    for directory, _, names in os.walk(root):
        paths.extend(
            os.path.join(directory, name)
            for name in names
            if name.endswith(".csv")
        )
    if not paths:
        return pd.DataFrame()
    return _prepare(pd.concat([pd.read_csv(path) for path in paths], ignore_index=True))


def _write_outputs(outdir, full_rows, expected_rows):
    variant_rows = _collect_variant_cells(outdir)
    frame = pd.concat([full_rows, variant_rows], ignore_index=True, sort=False)
    frame = frame.sort_values(
        ["variant", "scenario", "eval_cohort", "episode"]
    ).reset_index(drop=True)
    _atomic_csv(frame, os.path.join(outdir, "structural_ablation_results.csv"))

    summary_groups = [
        "ablation_group",
        "communication_condition",
        "variant",
    ]
    _atomic_csv(
        _metric_summary(frame, summary_groups),
        os.path.join(outdir, "structural_ablation_summary_overall.csv"),
    )
    _atomic_csv(
        _metric_summary(frame, summary_groups + ["scenario"]),
        os.path.join(outdir, "structural_ablation_summary_by_scenario.csv"),
    )
    _atomic_csv(
        _metric_summary(frame, summary_groups + ["eval_cohort"]),
        os.path.join(outdir, "structural_ablation_summary_by_cohort.csv"),
    )

    paired = _paired_results(frame)
    _atomic_csv(
        paired,
        os.path.join(outdir, "structural_paired_variant_differences.csv"),
    )
    if len(frame) == expected_rows:
        _atomic_csv(
            _paired_effect_summary(paired),
            os.path.join(outdir, "structural_paired_effect_summary.csv"),
        )

    expected_per_variant = len(full_rows)
    counts = frame.groupby("variant").size().to_dict()
    mismatch_count = 0
    full_seed_keys = set(zip(full_rows["scenario"], full_rows["eval_seed"].astype(int)))
    for variant in EVALUATED_VARIANTS:
        subset = frame[frame["variant"].eq(variant)]
        variant_seed_keys = set(zip(subset["scenario"], subset["eval_seed"].astype(int)))
        mismatch_count += len(full_seed_keys.symmetric_difference(variant_seed_keys))

    critical_fields = [
        "is_success",
        "is_collision",
        "separation_violation",
        "flight_time_s",
        "route_length_km",
    ]
    quality = {
        "rows": len(frame),
        "expected_rows": expected_rows,
        "is_complete": len(frame) == expected_rows,
        "expected_rows_per_variant": expected_per_variant,
        "rows_per_variant": {key: int(value) for key, value in counts.items()},
        "duplicate_variant_scenario_seed_rows": int(
            frame.duplicated(["variant", "scenario", "eval_seed"]).sum()
        ),
        "paired_seed_symmetric_difference_count": mismatch_count,
        "missing_critical_values": int(frame[critical_fields].isna().sum().sum()),
        "scenarios": sorted(frame["scenario"].unique().tolist()),
        "main_full_rows_reused": len(full_rows),
        "new_variant_rows": len(variant_rows),
        "generated_at_unix": time.time(),
    }
    _atomic_json(quality, os.path.join(outdir, "quality_report.json"))
    return frame


def main():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    main_result_dir = os.path.join(
        project_root, "3.Results", "main_formal"
    )
    variant_result_dir = os.path.join(
        project_root, "3.Results", "policy_ablation_formal"
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-timesteps", type=int, default=500000)
    parser.add_argument("--seeds", default="101,102,103,104,105")
    parser.add_argument("--eval-cohorts", default="1,2,3,4,5")
    parser.add_argument("--scenarios", default=",".join(MAIN_SCENARIOS))
    parser.add_argument("--level", choices=("low", "medium", "high"), default="medium")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--eval-chunk-size", type=int, default=10)
    parser.add_argument("--eval-workers", type=int, default=8)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument(
        "--main-results",
        default=os.path.join(main_result_dir, "main_episode_results.csv"),
    )
    parser.add_argument(
        "--main-checkpoint-dir",
        default=os.path.join(main_result_dir, "checkpoints"),
    )
    parser.add_argument(
        "--variant-checkpoint-dir",
        default=os.path.join(variant_result_dir, "checkpoints"),
    )
    parser.add_argument(
        "--outdir",
        default=os.path.join(
            project_root, "3.Results", "structural_ablation_formal"
        ),
    )
    args = parser.parse_args()

    seeds = [int(value) for value in _parse_csv(args.seeds)]
    cohorts = [int(value) for value in _parse_csv(args.eval_cohorts)]
    scenarios = _parse_csv(args.scenarios)
    if len(seeds) != len(cohorts):
        raise ValueError("--seeds and --eval-cohorts must have the same length")
    unknown_scenarios = sorted(set(scenarios) - set(MAIN_SCENARIOS))
    if unknown_scenarios:
        raise ValueError(f"Unknown scenarios: {unknown_scenarios}")

    outdir = os.path.abspath(args.outdir)
    os.makedirs(outdir, exist_ok=True)
    full_rows = _load_full_rows(
        os.path.abspath(args.main_results),
        scenarios,
        seeds,
        cohorts,
        args.episodes,
    )
    expected_rows = (
        (1 + len(EVALUATED_VARIANTS))
        * len(scenarios)
        * len(seeds)
        * args.episodes
    )

    main_fingerprint = _source_fingerprint()
    variant_fingerprint = _ablation_source_fingerprint(main_fingerprint)
    _atomic_json(
        {
            "generator_revision": GENERATOR_REVISION,
            "source_fingerprint": main_fingerprint,
            "variant_source_fingerprint": variant_fingerprint,
            "train_timesteps": args.train_timesteps,
            "seeds": seeds,
            "eval_cohorts": cohorts,
            "scenarios": scenarios,
            "episodes": args.episodes,
            "eval_seed_formula": (
                "100000 + eval_cohort*10000 + main_scenario_index*1000 + episode"
            ),
            "full_source": os.path.abspath(args.main_results),
            "full_rows_reused": len(full_rows),
            "variants_evaluated": list(EVALUATED_VARIANTS),
        },
        os.path.join(outdir, "run_manifest.json"),
    )

    sleep_guard = _prevent_windows_sleep()
    try:
        if not args.summarize_only:
            for seed in seeds:
                if not _main_full_checkpoint_matches(
                    os.path.abspath(args.main_checkpoint_dir),
                    seed,
                    args.train_timesteps,
                    main_fingerprint,
                ):
                    raise RuntimeError(f"Invalid Full checkpoint for seed {seed}")
                for variant in (NO_MEMORY, SHARED_POLICY):
                    if not _variant_checkpoint_matches(
                        os.path.abspath(args.variant_checkpoint_dir),
                        variant,
                        seed,
                        args.train_timesteps,
                        variant_fingerprint,
                    ):
                        raise RuntimeError(
                            f"Invalid checkpoint for {variant}, seed {seed}"
                        )

            chunk_size = max(1, min(args.eval_chunk_size, args.episodes))
            jobs = []
            for variant in EVALUATED_VARIANTS:
                for scenario in scenarios:
                    for seed, cohort in zip(seeds, cohorts):
                        for episode_start in range(0, args.episodes, chunk_size):
                            jobs.append(
                                {
                                    "variant": variant,
                                    "scenario": scenario,
                                    "seed": seed,
                                    "eval_cohort": cohort,
                                    "episode_start": episode_start,
                                    "episodes": min(
                                        chunk_size, args.episodes - episode_start
                                    ),
                                    "total_timesteps": args.train_timesteps,
                                    "level": args.level,
                                    "main_checkpoint_dir": os.path.abspath(
                                        args.main_checkpoint_dir
                                    ),
                                    "variant_checkpoint_dir": os.path.abspath(
                                        args.variant_checkpoint_dir
                                    ),
                                }
                            )
            pending = [
                job
                for job in jobs
                if not (
                    args.reuse and _cell_is_complete(_cell_path(outdir, job), job)
                )
            ]
            print(
                f"Evaluating {len(pending)} pending cells "
                f"({len(jobs) - len(pending)} reused) with "
                f"{min(args.eval_workers, max(1, len(pending)))} workers.",
                flush=True,
            )
            if pending:
                with ProcessPoolExecutor(
                    max_workers=max(1, min(args.eval_workers, len(pending)))
                ) as executor:
                    futures = [executor.submit(_evaluation_job, job) for job in pending]
                    for index, future in enumerate(as_completed(futures), start=1):
                        result = future.result()
                        _atomic_csv(
                            _prepare(pd.DataFrame(result["rows"])),
                            _cell_path(outdir, result),
                        )
                        if index % 10 == 0 or index == len(pending):
                            _write_outputs(outdir, full_rows, expected_rows)
                        print(
                            f"[eval {index}/{len(pending)}] "
                            f"variant={result['variant']} "
                            f"scenario={result['scenario']} seed={result['seed']} "
                            f"episodes={result['episodes']} "
                            f"seconds={result['seconds']:.1f}",
                            flush=True,
                        )

        frame = _write_outputs(outdir, full_rows, expected_rows)
        print(f"Collected {len(frame)} of {expected_rows} expected rows.", flush=True)
    finally:
        _restore_windows_sleep(sleep_guard)


if __name__ == "__main__":
    main()
