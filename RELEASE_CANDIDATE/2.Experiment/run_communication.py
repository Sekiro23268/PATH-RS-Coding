from __future__ import annotations

import argparse
import hashlib
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from config import EnvConfig
from environment import CommunicationAwareAirspaceEnv
from experiment_suite import (
    COMMUNICATION_CONDITIONS,
    COMMUNICATION_SCENARIOS,
    MAIN_SCENARIOS,
    run_episode,
)
from run_ablation import GENERATOR_REVISION, _main_full_checkpoint_matches
from run_main import (
    _atomic_csv,
    _atomic_json,
    _prevent_windows_sleep,
    _restore_windows_sleep,
    _source_fingerprint,
)
from scenarios import build_env_config
from train_ablations import _configure_worker, _load_policy


IDEAL = "ideal"
NON_IDEAL_CONDITIONS = tuple(
    condition for condition in COMMUNICATION_CONDITIONS if condition[0] != IDEAL
)
METRICS = (
    "is_success",
    "is_collision",
    "separation_violation",
    "procedure_compliance",
    "slot_error_steps",
    "min_intruder_sep_m",
    "flight_time_s",
    "route_length_km",
    "mean_aoi_steps",
    "packet_delivery_rate",
    "mean_replan_ms",
)


def _slug(value):
    return "_".join(
        part
        for part in "".join(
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


def _load_ideal_rows(path, scenarios, seeds, cohorts, episodes):
    frame = pd.read_csv(path)
    selected = frame[
        frame["method"].eq("PATH-RS")
        & frame["scenario"].isin(scenarios)
        & frame["train_seed"].astype(int).isin(seeds)
        & frame["eval_cohort"].astype(int).isin(cohorts)
        & frame["episode"].astype(int).le(int(episodes))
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
        raise ValueError(
            "Main PATH-RS rows do not match the communication paired design: "
            f"rows={len(selected)}, expected={len(expected_keys)}, "
            f"missing={len(expected_keys - actual_keys)}, "
            f"unexpected={len(actual_keys - expected_keys)}"
        )
    selected["communication_condition"] = IDEAL
    selected["delay_steps"] = 0
    selected["packet_loss_rate"] = 0.0
    if "separation_violation" not in selected.columns:
        selected["separation_violation"] = (
            pd.to_numeric(selected["min_intruder_sep_m"], errors="coerce") < 1000.0
        ).astype(int)
    return selected


def _evaluation_job(payload):
    _configure_worker()
    cfg = build_env_config(
        EnvConfig(), payload["scenario"], payload["level"]
    )
    cfg.communication_delay_steps = int(payload["delay_steps"])
    cfg.packet_loss_rate = float(payload["packet_loss_rate"])
    env = CommunicationAwareAirspaceEnv(cfg, use_pbrs=True, use_fluid=True)
    policy = _load_policy(
        payload["checkpoint_dir"],
        payload["total_timesteps"],
        payload["seed"],
        "Full",
        env,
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
                "scenario": payload["scenario"],
                "communication_condition": payload["condition"],
                "delay_steps": int(payload["delay_steps"]),
                "packet_loss_rate": float(payload["packet_loss_rate"]),
                "train_seed": int(payload["seed"]),
                "eval_cohort": int(payload["eval_cohort"]),
                "eval_seed": eval_seed,
                "episode": episode + 1,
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
        _slug(payload["condition"]),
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
        and frame["communication_condition"].eq(payload["condition"]).all()
        and frame["scenario"].eq(payload["scenario"]).all()
        and frame["train_seed"].eq(int(payload["seed"])).all()
    )


def _prepare(frame):
    frame = frame.copy()
    frame["separation_violation"] = (
        pd.to_numeric(frame["min_intruder_sep_m"], errors="coerce") < 1000.0
    ).astype(int)
    return frame


def _collect_cells(outdir):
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


def _metric_summary(frame, columns):
    return (
        frame.groupby(columns, dropna=False)[list(METRICS)]
        .mean()
        .reset_index()
        .sort_values(columns)
    )


def _paired_results(frame):
    identity = ["scenario", "train_seed", "eval_cohort", "eval_seed"]
    paired_metrics = METRICS[:8]
    baseline = frame[frame["communication_condition"].eq(IDEAL)][
        identity + list(paired_metrics)
    ].rename(columns={metric: f"ideal_{metric}" for metric in paired_metrics})
    rows = []
    for condition in sorted(set(frame["communication_condition"]) - {IDEAL}):
        candidate = frame[frame["communication_condition"].eq(condition)][
            identity + list(paired_metrics)
        ]
        paired = candidate.merge(baseline, on=identity, how="inner", validate="one_to_one")
        paired.insert(0, "communication_condition", condition)
        for metric in paired_metrics:
            paired[f"condition_minus_ideal_{metric}"] = (
                paired[metric] - paired[f"ideal_{metric}"]
            )
        rows.append(paired)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _paired_effect_summary(paired):
    metric_specs = (
        ("is_success", 100.0, "percentage_points", "higher"),
        ("is_collision", 100.0, "percentage_points", "lower"),
        ("separation_violation", 100.0, "percentage_points", "lower"),
        ("procedure_compliance", 100.0, "percentage_points", "higher"),
        ("slot_error_steps", 1.0, "steps", "lower"),
        ("min_intruder_sep_m", 1.0, "m", "higher"),
        ("flight_time_s", 1.0, "s", "lower"),
        ("route_length_km", 1.0, "km", "lower"),
    )
    t_critical_95 = {5: 2.7764451051977987}
    rows = []
    for condition, subset in paired.groupby("communication_condition"):
        for metric, scale, unit, preferred_direction in metric_specs:
            candidate = pd.to_numeric(subset[metric], errors="coerce")
            ideal = pd.to_numeric(subset[f"ideal_{metric}"], errors="coerce")
            valid = candidate.notna() & ideal.notna()
            if not valid.any():
                continue
            differences = (
                candidate.loc[valid].to_numpy() - ideal.loc[valid].to_numpy()
            ) * scale
            seed_material = f"{condition}|{metric}".encode("utf-8")
            rng = np.random.default_rng(
                int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "little")
            )
            bootstrap = np.empty(5000, dtype=np.float64)
            for index in range(len(bootstrap)):
                sample = rng.integers(0, len(differences), len(differences))
                bootstrap[index] = differences[sample].mean()
            episode_low, episode_high = np.quantile(bootstrap, [0.025, 0.975])

            cohorts = subset.loc[valid, ["eval_cohort"]].copy()
            cohorts["difference"] = differences
            cohort_means = cohorts.groupby("eval_cohort")["difference"].mean().to_numpy()
            cohort_mean = float(cohort_means.mean())
            critical = t_critical_95.get(len(cohort_means), 1.959963984540054)
            half_width = (
                critical * float(cohort_means.std(ddof=1)) / np.sqrt(len(cohort_means))
                if len(cohort_means) >= 2
                else np.nan
            )
            rows.append(
                {
                    "communication_condition": condition,
                    "metric": metric,
                    "unit": unit,
                    "preferred_direction": preferred_direction,
                    "paired_episode_count": len(differences),
                    "ideal_mean_on_paired_rows": float(ideal.loc[valid].mean() * scale),
                    "condition_mean_on_paired_rows": float(
                        candidate.loc[valid].mean() * scale
                    ),
                    "condition_minus_ideal_mean": float(differences.mean()),
                    "episode_bootstrap_95_low": float(episode_low),
                    "episode_bootstrap_95_high": float(episode_high),
                    "cohort_count": len(cohort_means),
                    "mean_of_cohort_effects": cohort_mean,
                    "cohort_t_95_low": cohort_mean - half_width,
                    "cohort_t_95_high": cohort_mean + half_width,
                }
            )
    return pd.DataFrame(rows).sort_values(["communication_condition", "metric"])


def _write_outputs(outdir, ideal_rows, expected_rows):
    disturbed = _collect_cells(outdir)
    frame = pd.concat([ideal_rows, disturbed], ignore_index=True, sort=False)
    frame = frame.sort_values(
        ["communication_condition", "scenario", "eval_cohort", "episode"]
    ).reset_index(drop=True)
    _atomic_csv(frame, os.path.join(outdir, "communication_results.csv"))
    _atomic_csv(
        _metric_summary(frame, ["communication_condition"]),
        os.path.join(outdir, "communication_summary_overall.csv"),
    )
    _atomic_csv(
        _metric_summary(frame, ["communication_condition", "scenario"]),
        os.path.join(outdir, "communication_summary_by_scenario.csv"),
    )
    _atomic_csv(
        _metric_summary(frame, ["communication_condition", "eval_cohort"]),
        os.path.join(outdir, "communication_summary_by_cohort.csv"),
    )
    paired = _paired_results(frame)
    _atomic_csv(paired, os.path.join(outdir, "paired_condition_differences.csv"))
    if len(frame) == expected_rows:
        _atomic_csv(
            _paired_effect_summary(paired),
            os.path.join(outdir, "paired_effect_summary.csv"),
        )

    ideal_keys = set(zip(ideal_rows["scenario"], ideal_rows["eval_seed"].astype(int)))
    mismatch_count = 0
    for condition in set(frame["communication_condition"]) - {IDEAL}:
        subset = frame[frame["communication_condition"].eq(condition)]
        keys = set(zip(subset["scenario"], subset["eval_seed"].astype(int)))
        mismatch_count += len(ideal_keys.symmetric_difference(keys))
    critical = [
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
        "main_ideal_rows_reused": len(ideal_rows),
        "new_disturbed_rows": len(disturbed),
        "rows_per_condition_scenario": {
            "|".join(key): int(value)
            for key, value in frame.groupby(
                ["communication_condition", "scenario"]
            ).size().to_dict().items()
        },
        "duplicate_condition_scenario_seed_rows": int(
            frame.duplicated(
                ["communication_condition", "scenario", "eval_seed"]
            ).sum()
        ),
        "paired_seed_symmetric_difference_count": mismatch_count,
        "missing_critical_values": int(frame[critical].isna().sum().sum()),
        "generated_at_unix": time.time(),
    }
    _atomic_json(quality, os.path.join(outdir, "quality_report.json"))
    return frame


def main():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    main_dir = os.path.join(project_root, "3.Results", "main_formal")
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-timesteps", type=int, default=500000)
    parser.add_argument("--seeds", default="101,102,103,104,105")
    parser.add_argument("--eval-cohorts", default="1,2,3,4,5")
    parser.add_argument("--scenarios", default=",".join(COMMUNICATION_SCENARIOS))
    parser.add_argument("--level", choices=("low", "medium", "high"), default="medium")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--eval-chunk-size", type=int, default=10)
    parser.add_argument("--eval-workers", type=int, default=8)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument(
        "--main-results",
        default=os.path.join(main_dir, "main_episode_results.csv"),
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=os.path.join(main_dir, "checkpoints"),
    )
    parser.add_argument(
        "--outdir",
        default=os.path.join(
            project_root, "3.Results", "communication_formal"
        ),
    )
    args = parser.parse_args()

    seeds = [int(value) for value in _parse_csv(args.seeds)]
    cohorts = [int(value) for value in _parse_csv(args.eval_cohorts)]
    scenarios = _parse_csv(args.scenarios)
    if len(seeds) != len(cohorts):
        raise ValueError("--seeds and --eval-cohorts must have the same length")
    unknown = sorted(set(scenarios) - set(COMMUNICATION_SCENARIOS))
    if unknown:
        raise ValueError(f"Unknown communication scenarios: {unknown}")

    ideal_rows = _load_ideal_rows(
        os.path.abspath(args.main_results), scenarios, seeds, cohorts, args.episodes
    )
    expected_rows = (
        len(COMMUNICATION_CONDITIONS)
        * len(scenarios)
        * len(seeds)
        * args.episodes
    )
    outdir = os.path.abspath(args.outdir)
    os.makedirs(outdir, exist_ok=True)
    fingerprint = _source_fingerprint()
    _atomic_json(
        {
            "generator_revision": GENERATOR_REVISION,
            "source_fingerprint": fingerprint,
            "train_timesteps": args.train_timesteps,
            "seeds": seeds,
            "eval_cohorts": cohorts,
            "scenarios": scenarios,
            "conditions": [list(condition) for condition in COMMUNICATION_CONDITIONS],
            "episodes": args.episodes,
            "ideal_source": os.path.abspath(args.main_results),
            "ideal_rows_reused": len(ideal_rows),
            "eval_seed_formula": (
                "100000 + eval_cohort*10000 + main_scenario_index*1000 + episode"
            ),
        },
        os.path.join(outdir, "run_manifest.json"),
    )

    sleep_guard = _prevent_windows_sleep()
    try:
        if not args.summarize_only:
            checkpoint_dir = os.path.abspath(args.checkpoint_dir)
            for seed in seeds:
                if not _main_full_checkpoint_matches(
                    checkpoint_dir,
                    seed,
                    args.train_timesteps,
                    fingerprint,
                ):
                    raise RuntimeError(f"Invalid Full checkpoint for seed {seed}")

            chunk_size = max(1, min(args.eval_chunk_size, args.episodes))
            jobs = []
            for condition, delay_steps, packet_loss_rate in NON_IDEAL_CONDITIONS:
                for scenario in scenarios:
                    for seed, cohort in zip(seeds, cohorts):
                        for episode_start in range(0, args.episodes, chunk_size):
                            jobs.append(
                                {
                                    "condition": condition,
                                    "delay_steps": delay_steps,
                                    "packet_loss_rate": packet_loss_rate,
                                    "scenario": scenario,
                                    "seed": seed,
                                    "eval_cohort": cohort,
                                    "episode_start": episode_start,
                                    "episodes": min(
                                        chunk_size, args.episodes - episode_start
                                    ),
                                    "total_timesteps": args.train_timesteps,
                                    "level": args.level,
                                    "checkpoint_dir": checkpoint_dir,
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
                f"Evaluating {len(pending)} pending communication cells "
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
                            _write_outputs(outdir, ideal_rows, expected_rows)
                        print(
                            f"[eval {index}/{len(pending)}] "
                            f"condition={result['condition']} "
                            f"scenario={result['scenario']} seed={result['seed']} "
                            f"seconds={result['seconds']:.1f}",
                            flush=True,
                        )

        frame = _write_outputs(outdir, ideal_rows, expected_rows)
        print(f"Collected {len(frame)} of {expected_rows} expected rows.", flush=True)
    finally:
        _restore_windows_sleep(sleep_guard)


if __name__ == "__main__":
    main()
