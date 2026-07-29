from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from config import EnvConfig
from curriculum import CurriculumAirspaceEnv
from environment import CommunicationAwareAirspaceEnv
from experiment_suite import COMMUNICATION_SCENARIOS, run_episode
from phase_ppo import PhasePPOTrainer
from parameters import private_value
from run_main import (
    _atomic_csv,
    _atomic_json,
    _prevent_windows_sleep,
    _restore_windows_sleep,
    _source_fingerprint,
)
from scenarios import build_env_config
from train_ablations import (
    _checkpoint_path,
    _configure_worker,
    _load_policy,
    _variant_config,
)


GENERATOR_REVISION = "feasible-layout"
FULL = "Full"
NO_MEMORY = "w/o Temporal Memory"
SHARED_POLICY = "Shared Policy"
NO_SHIELD = "w/o Hard Safety Shield"
NO_AOI = "w/o AoI-aware Margin"
TRAINED_VARIANTS = (NO_MEMORY, SHARED_POLICY)
ABLATION_MODEL_FILES = (
    "config.py",
    "networks.py",
    "phase_ppo.py",
    "train_ablations.py",
)

ABLATION_SPECS = (
    {
        "group": "structural",
        "condition": "ideal",
        "variant": FULL,
        "model_variant": FULL,
        "delay": 0,
        "loss": 0.0,
        "hard_shield": True,
        "aoi": True,
        "seed_base": 2_000_000,
    },
    {
        "group": "structural",
        "condition": "ideal",
        "variant": NO_MEMORY,
        "model_variant": NO_MEMORY,
        "delay": 0,
        "loss": 0.0,
        "hard_shield": True,
        "aoi": True,
        "seed_base": 2_000_000,
    },
    {
        "group": "structural",
        "condition": "ideal",
        "variant": SHARED_POLICY,
        "model_variant": SHARED_POLICY,
        "delay": 0,
        "loss": 0.0,
        "hard_shield": True,
        "aoi": True,
        "seed_base": 2_000_000,
    },
    {
        "group": "structural",
        "condition": "ideal",
        "variant": NO_SHIELD,
        "model_variant": FULL,
        "delay": 0,
        "loss": 0.0,
        "hard_shield": False,
        "aoi": True,
        "seed_base": 2_000_000,
    },
    {
        "group": "context",
        "condition": "delay_3_loss_20",
        "variant": FULL,
        "model_variant": FULL,
        "delay": 3,
        "loss": 0.20,
        "hard_shield": True,
        "aoi": True,
        "seed_base": 3_000_000,
    },
    {
        "group": "context",
        "condition": "delay_3_loss_20",
        "variant": NO_MEMORY,
        "model_variant": NO_MEMORY,
        "delay": 3,
        "loss": 0.20,
        "hard_shield": True,
        "aoi": True,
        "seed_base": 3_000_000,
    },
    {
        "group": "context",
        "condition": "delay_3_loss_20",
        "variant": SHARED_POLICY,
        "model_variant": SHARED_POLICY,
        "delay": 3,
        "loss": 0.20,
        "hard_shield": True,
        "aoi": True,
        "seed_base": 3_000_000,
    },
    {
        "group": "communication",
        "condition": "delay_3_loss_20",
        "variant": FULL,
        "model_variant": FULL,
        "delay": 3,
        "loss": 0.20,
        "hard_shield": True,
        "aoi": True,
        "seed_base": 4_000_000,
    },
    {
        "group": "communication",
        "condition": "delay_3_loss_20",
        "variant": NO_AOI,
        "model_variant": FULL,
        "delay": 3,
        "loss": 0.20,
        "hard_shield": True,
        "aoi": False,
        "seed_base": 4_000_000,
    },
)


def _slug(value):
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


def _ablation_source_fingerprint(base_fingerprint):
    digest = hashlib.sha256(base_fingerprint.encode("ascii"))
    root = os.path.dirname(os.path.abspath(__file__))
    for name in ABLATION_MODEL_FILES:
        digest.update(name.encode("utf-8"))
        with open(os.path.join(root, name), "rb") as stream:
            digest.update(stream.read())
    return digest.hexdigest()


def _metadata_path(checkpoint):
    return checkpoint + ".json"


def _variant_checkpoint_matches(
    checkpoint_dir,
    variant,
    seed,
    total_timesteps,
    fingerprint,
):
    checkpoint = _checkpoint_path(checkpoint_dir, variant, seed)
    metadata_path = _metadata_path(checkpoint)
    if not (os.path.exists(checkpoint) and os.path.exists(metadata_path)):
        return False
    try:
        with open(metadata_path, "r", encoding="utf-8") as stream:
            metadata = json.load(stream)
    except (OSError, ValueError):
        return False
    return bool(
        metadata.get("status") == "complete"
        and metadata.get("variant") == variant
        and int(metadata.get("seed", -1)) == int(seed)
        and int(metadata.get("total_timesteps", -1)) == int(total_timesteps)
        and metadata.get("generator_revision") == GENERATOR_REVISION
        and metadata.get("source_fingerprint") == fingerprint
    )


def _main_full_checkpoint_matches(
    checkpoint_dir,
    seed,
    total_timesteps,
    fingerprint,
):
    checkpoint = _checkpoint_path(checkpoint_dir, FULL, seed)
    metadata_path = _metadata_path(checkpoint)
    if not (os.path.exists(checkpoint) and os.path.exists(metadata_path)):
        return False
    try:
        with open(metadata_path, "r", encoding="utf-8") as stream:
            metadata = json.load(stream)
    except (OSError, ValueError):
        return False
    method_or_variant = metadata.get("method", metadata.get("variant"))
    return bool(
        metadata.get("status") == "complete"
        and method_or_variant in {"PATH-RS", FULL}
        and int(metadata.get("seed", -1)) == int(seed)
        and int(metadata.get("total_timesteps", -1)) == int(total_timesteps)
        and metadata.get("generator_revision") == GENERATOR_REVISION
        and metadata.get("source_fingerprint") == fingerprint
    )


def _training_job(payload):
    _configure_worker()
    seed = int(payload["seed"])
    variant = payload["variant"]
    checkpoint_dir = payload["checkpoint_dir"]
    total_timesteps = int(payload["total_timesteps"])
    fingerprint = payload["source_fingerprint"]
    if payload["reuse"] and _variant_checkpoint_matches(
        checkpoint_dir,
        variant,
        seed,
        total_timesteps,
        fingerprint,
    ):
        return {
            "seed": seed,
            "variant": variant,
            "status": "reused",
            "seconds": 0.0,
        }

    cfg = _variant_config(total_timesteps, seed, variant)
    env = CurriculumAirspaceEnv(
        EnvConfig(),
        stage_episodes=max(
            private_value("train.curriculum_stage_episodes_min", int),
            total_timesteps
            // private_value("train.curriculum_stage_timestep_divisor", int),
        ),
        base_seed=seed,
        communication_augmentation=True,
    )
    trainer = PhasePPOTrainer(env, cfg)
    started = time.perf_counter()
    rows = trainer.train()
    elapsed = time.perf_counter() - started

    checkpoint = _checkpoint_path(checkpoint_dir, variant, seed)
    os.makedirs(os.path.dirname(checkpoint), exist_ok=True)
    temporary = checkpoint + ".tmp"
    trainer.save(temporary)
    os.replace(temporary, checkpoint)
    _atomic_csv(pd.DataFrame(rows), checkpoint + ".training.csv")
    _atomic_json(
        {
            "status": "complete",
            "variant": variant,
            "seed": seed,
            "total_timesteps": total_timesteps,
            "device": "cpu",
            "torch_threads": 1,
            "elapsed_seconds": elapsed,
            "generator_revision": GENERATOR_REVISION,
            "source_fingerprint": fingerprint,
            "checkpoint": os.path.basename(checkpoint),
        },
        _metadata_path(checkpoint),
    )
    return {
        "seed": seed,
        "variant": variant,
        "status": "trained",
        "seconds": elapsed,
    }


def _checkpoint_dir_for_variant(payload, variant):
    return (
        payload["full_checkpoint_dir"]
        if variant == FULL
        else payload["variant_checkpoint_dir"]
    )


def _evaluation_job(payload):
    _configure_worker()
    spec = payload["spec"]
    scenario = payload["scenario"]
    cfg = build_env_config(EnvConfig(), scenario, payload["level"])
    cfg.communication_delay_steps = int(spec["delay"])
    cfg.packet_loss_rate = float(spec["loss"])
    env = CommunicationAwareAirspaceEnv(cfg, use_pbrs=True, use_fluid=True)
    checkpoint_dir = _checkpoint_dir_for_variant(payload, spec["model_variant"])
    policy = _load_policy(
        checkpoint_dir,
        payload["total_timesteps"],
        payload["seed"],
        spec["model_variant"],
        env,
        hard_shield=spec["hard_shield"],
        aoi=spec["aoi"],
    )

    scenario_index = COMMUNICATION_SCENARIOS.index(scenario)
    rows = []
    started = time.perf_counter()
    episode_start = int(payload["episode_start"])
    for local_episode in range(int(payload["episodes"])):
        episode = episode_start + local_episode
        eval_seed = (
            int(spec["seed_base"])
            + int(payload["eval_cohort"]) * 10000
            + scenario_index * 1000
            + episode
        )
        np.random.seed(eval_seed)
        result = run_episode(
            env,
            lambda observation: policy.act(observation),
            eval_seed,
        )
        result.update(
            {
                "ablation_group": spec["group"],
                "communication_condition": spec["condition"],
                "variant": spec["variant"],
                "model_variant": spec["model_variant"],
                "scenario": scenario,
                "train_seed": int(payload["seed"]),
                "eval_cohort": int(payload["eval_cohort"]),
                "eval_seed": eval_seed,
                "episode": episode + 1,
                "communication_delay_steps": int(spec["delay"]),
                "packet_loss_rate": float(spec["loss"]),
            }
        )
        rows.append(result)
    return {"rows": rows, "seconds": time.perf_counter() - started, **payload}


def _cell_path(outdir, payload):
    spec = payload["spec"]
    first = int(payload["episode_start"]) + 1
    last = int(payload["episode_start"]) + int(payload["episodes"])
    return os.path.join(
        outdir,
        "cells",
        _slug(spec["group"]),
        _slug(spec["variant"]),
        (
            f"{_slug(payload['scenario'])}_seed{payload['seed']}_"
            f"cohort{payload['eval_cohort']}_episodes{first}_{last}.csv"
        ),
    )


def _expected_eval_seeds(payload):
    spec = payload["spec"]
    scenario_index = COMMUNICATION_SCENARIOS.index(payload["scenario"])
    start = int(payload["episode_start"])
    return {
        int(spec["seed_base"])
        + int(payload["eval_cohort"]) * 10000
        + scenario_index * 1000
        + episode
        for episode in range(start, start + int(payload["episodes"]))
    }


def _cell_is_complete(path, payload):
    if not os.path.exists(path):
        return False
    try:
        frame = pd.read_csv(path)
    except (OSError, ValueError):
        return False
    spec = payload["spec"]
    return bool(
        len(frame) == int(payload["episodes"])
        and set(frame["eval_seed"].astype(int)) == _expected_eval_seeds(payload)
        and frame["ablation_group"].eq(spec["group"]).all()
        and frame["variant"].eq(spec["variant"]).all()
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


def _metric_summary(frame, group_columns):
    metrics = [
        "is_success",
        "is_collision",
        "separation_violation",
        "procedure_compliance",
        "slot_error_steps",
        "min_intruder_sep_m",
        "flight_time_s",
        "route_length_km",
        "mean_replan_ms",
        "shield_intervention_rate",
        "mean_shield_adjustment",
        "mean_aoi_steps",
        "packet_delivery_rate",
    ]
    return (
        frame.groupby(group_columns, dropna=False)[metrics]
        .mean()
        .reset_index()
        .sort_values(group_columns)
    )


def _paired_results(frame):
    identity = [
        "ablation_group",
        "communication_condition",
        "scenario",
        "train_seed",
        "eval_cohort",
        "eval_seed",
    ]
    metrics = [
        "is_success",
        "is_collision",
        "separation_violation",
        "procedure_compliance",
        "slot_error_steps",
        "min_intruder_sep_m",
        "flight_time_s",
        "route_length_km",
    ]
    rows = []
    for (group, condition), subset in frame.groupby(
        ["ablation_group", "communication_condition"]
    ):
        baseline = subset[subset["variant"].eq(FULL)][identity + metrics].rename(
            columns={metric: f"full_{metric}" for metric in metrics}
        )
        for variant in sorted(set(subset["variant"]) - {FULL}):
            candidate = subset[subset["variant"].eq(variant)][identity + metrics]
            paired = candidate.merge(
                baseline,
                on=identity,
                how="inner",
                validate="one_to_one",
            )
            paired.insert(2, "variant", variant)
            for metric in metrics:
                paired[f"variant_minus_full_{metric}"] = (
                    paired[metric] - paired[f"full_{metric}"]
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
    t_critical_95 = {
        2: 12.706204736432095,
        3: 4.302652729696142,
        4: 3.182446305284263,
        5: 2.7764451051977987,
    }
    rows = []
    for (group, condition, variant), subset in paired.groupby(
        ["ablation_group", "communication_condition", "variant"]
    ):
        for metric, scale, unit, preferred_direction in metric_specs:
            full_column = f"full_{metric}"
            candidate = pd.to_numeric(subset[metric], errors="coerce")
            full = pd.to_numeric(subset[full_column], errors="coerce")
            valid = candidate.notna() & full.notna()
            if not valid.any():
                continue
            differences = (
                candidate.loc[valid].to_numpy() - full.loc[valid].to_numpy()
            ) * scale
            seed_material = f"{group}|{condition}|{variant}|{metric}".encode("utf-8")
            bootstrap_seed = int.from_bytes(
                hashlib.sha256(seed_material).digest()[:8], "little"
            )
            rng = np.random.default_rng(bootstrap_seed)
            bootstrap_means = np.empty(5000, dtype=np.float64)
            for index in range(len(bootstrap_means)):
                sample = rng.integers(0, len(differences), len(differences))
                bootstrap_means[index] = differences[sample].mean()
            episode_low, episode_high = np.quantile(
                bootstrap_means, [0.025, 0.975]
            )

            cohort_frame = subset.loc[valid, ["eval_cohort"]].copy()
            cohort_frame["difference"] = differences
            cohort_means = (
                cohort_frame.groupby("eval_cohort")["difference"].mean().to_numpy()
            )
            cohort_count = len(cohort_means)
            cohort_mean = float(cohort_means.mean())
            if cohort_count >= 2:
                critical = t_critical_95.get(cohort_count, 1.959963984540054)
                cohort_half_width = (
                    critical
                    * float(cohort_means.std(ddof=1))
                    / np.sqrt(cohort_count)
                )
                cohort_low = cohort_mean - cohort_half_width
                cohort_high = cohort_mean + cohort_half_width
            else:
                cohort_low = np.nan
                cohort_high = np.nan
            rows.append(
                {
                    "ablation_group": group,
                    "communication_condition": condition,
                    "variant": variant,
                    "metric": metric,
                    "unit": unit,
                    "preferred_direction": preferred_direction,
                    "paired_episode_count": len(differences),
                    "full_mean_on_paired_rows": float(full.loc[valid].mean() * scale),
                    "variant_mean_on_paired_rows": float(
                        candidate.loc[valid].mean() * scale
                    ),
                    "variant_minus_full_mean": float(differences.mean()),
                    "episode_bootstrap_95_low": float(episode_low),
                    "episode_bootstrap_95_high": float(episode_high),
                    "cohort_count": cohort_count,
                    "mean_of_cohort_effects": cohort_mean,
                    "cohort_t_95_low": cohort_low,
                    "cohort_t_95_high": cohort_high,
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["ablation_group", "variant", "metric"]
    )


def _write_outputs(outdir, expected_rows=None):
    frame = _collect_cells(outdir)
    if frame.empty:
        return frame
    sort_columns = [
        "ablation_group",
        "variant",
        "scenario",
        "eval_cohort",
        "episode",
    ]
    frame = frame.sort_values(sort_columns).reset_index(drop=True)
    _atomic_csv(frame, os.path.join(outdir, "ablation_results.csv"))
    by_scenario = _metric_summary(
        frame,
        [
            "ablation_group",
            "communication_condition",
            "variant",
            "scenario",
        ],
    )
    _atomic_csv(by_scenario, os.path.join(outdir, "ablation_summary_by_scenario.csv"))
    overall = _metric_summary(
        frame,
        ["ablation_group", "communication_condition", "variant"],
    )
    _atomic_csv(overall, os.path.join(outdir, "ablation_summary_overall.csv"))
    by_cohort = _metric_summary(
        frame,
        [
            "ablation_group",
            "communication_condition",
            "variant",
            "eval_cohort",
        ],
    )
    _atomic_csv(by_cohort, os.path.join(outdir, "ablation_summary_by_cohort.csv"))
    paired = _paired_results(frame)
    if not paired.empty:
        _atomic_csv(paired, os.path.join(outdir, "paired_variant_differences.csv"))
        if expected_rows is not None and len(frame) == int(expected_rows):
            paired_summary = _paired_effect_summary(paired)
            _atomic_csv(
                paired_summary,
                os.path.join(outdir, "paired_effect_summary.csv"),
            )

    duplicate_count = int(
        frame.duplicated(
            ["ablation_group", "variant", "scenario", "eval_seed"]
        ).sum()
    )
    quality = {
        "rows": len(frame),
        "expected_rows": expected_rows,
        "is_complete": expected_rows is None or len(frame) == int(expected_rows),
        "duplicate_group_variant_scenario_seed_rows": duplicate_count,
        "groups": sorted(frame["ablation_group"].unique().tolist()),
        "variants": sorted(frame["variant"].unique().tolist()),
        "scenarios": sorted(frame["scenario"].unique().tolist()),
        "generated_at_unix": time.time(),
    }
    _atomic_json(quality, os.path.join(outdir, "quality_report.json"))
    return frame


def _parse_csv(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=("all", "train", "evaluate", "summarize"),
        default="all",
    )
    parser.add_argument("--train-timesteps", type=int, default=500000)
    parser.add_argument("--seeds", default="101,102,103,104,105")
    parser.add_argument("--eval-cohorts", default="1,2,3,4,5")
    parser.add_argument("--scenarios", default=",".join(COMMUNICATION_SCENARIOS))
    parser.add_argument("--level", choices=("low", "medium", "high"), default="medium")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--eval-chunk-size", type=int, default=10)
    parser.add_argument("--train-workers", type=int, default=8)
    parser.add_argument("--eval-workers", type=int, default=8)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--train-full", action="store_true")
    parser.add_argument("--full-checkpoint-dir")
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    seeds = [int(value) for value in _parse_csv(args.seeds)]
    cohorts = [int(value) for value in _parse_csv(args.eval_cohorts)]
    scenarios = _parse_csv(args.scenarios)
    if len(seeds) != len(cohorts):
        raise ValueError("--seeds and --eval-cohorts must have the same length")
    unknown_scenarios = sorted(set(scenarios) - set(COMMUNICATION_SCENARIOS))
    if unknown_scenarios:
        raise ValueError(f"Unknown scenarios: {unknown_scenarios}")

    outdir = os.path.abspath(args.outdir)
    variant_checkpoint_dir = os.path.join(outdir, "checkpoints")
    os.makedirs(variant_checkpoint_dir, exist_ok=True)
    if args.train_full:
        full_checkpoint_dir = variant_checkpoint_dir
    elif args.full_checkpoint_dir:
        full_checkpoint_dir = os.path.abspath(args.full_checkpoint_dir)
    else:
        raise ValueError("--full-checkpoint-dir is required unless --train-full is set")

    main_fingerprint = _source_fingerprint()
    variant_fingerprint = _ablation_source_fingerprint(main_fingerprint)
    _atomic_json(
        {
            "source_fingerprint": main_fingerprint,
            "variant_source_fingerprint": variant_fingerprint,
            "generator_revision": GENERATOR_REVISION,
            "train_timesteps": args.train_timesteps,
            "seeds": seeds,
            "eval_cohorts": cohorts,
            "scenarios": scenarios,
            "episodes": args.episodes,
            "eval_chunk_size": args.eval_chunk_size,
            "full_checkpoint_dir": full_checkpoint_dir,
            "variant_checkpoint_dir": variant_checkpoint_dir,
            "ablation_specs": list(ABLATION_SPECS),
        },
        os.path.join(outdir, "run_manifest.json"),
    )

    sleep_guard = _prevent_windows_sleep()
    try:
        if args.phase in {"all", "train"}:
            variants = list(TRAINED_VARIANTS)
            if args.train_full:
                variants.insert(0, FULL)
            jobs = [
                {
                    "seed": seed,
                    "variant": variant,
                    "total_timesteps": args.train_timesteps,
                    "checkpoint_dir": variant_checkpoint_dir,
                    "source_fingerprint": (
                        main_fingerprint if variant == FULL else variant_fingerprint
                    ),
                    "reuse": args.reuse,
                }
                for variant in variants
                for seed in seeds
            ]
            print(
                f"Training {len(jobs)} ablation models with "
                f"{min(args.train_workers, len(jobs))} workers.",
                flush=True,
            )
            with ProcessPoolExecutor(
                max_workers=max(1, min(args.train_workers, len(jobs)))
            ) as executor:
                futures = [executor.submit(_training_job, job) for job in jobs]
                for index, future in enumerate(as_completed(futures), start=1):
                    result = future.result()
                    print(
                        f"[train {index}/{len(jobs)}] variant={result['variant']} "
                        f"seed={result['seed']} status={result['status']} "
                        f"seconds={result['seconds']:.1f}",
                        flush=True,
                    )

        if args.phase in {"all", "evaluate"}:
            for seed in seeds:
                if not _main_full_checkpoint_matches(
                    full_checkpoint_dir,
                    seed,
                    args.train_timesteps,
                    main_fingerprint,
                ):
                    raise RuntimeError(f"Invalid Full checkpoint for seed {seed}")
                for variant in TRAINED_VARIANTS:
                    if not _variant_checkpoint_matches(
                        variant_checkpoint_dir,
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
            for spec in ABLATION_SPECS:
                for scenario in scenarios:
                    for seed, cohort in zip(seeds, cohorts):
                        for episode_start in range(0, args.episodes, chunk_size):
                            jobs.append(
                                {
                                    "spec": dict(spec),
                                    "scenario": scenario,
                                    "seed": seed,
                                    "eval_cohort": cohort,
                                    "episode_start": episode_start,
                                    "episodes": min(
                                        chunk_size, args.episodes - episode_start
                                    ),
                                    "total_timesteps": args.train_timesteps,
                                    "level": args.level,
                                    "full_checkpoint_dir": full_checkpoint_dir,
                                    "variant_checkpoint_dir": variant_checkpoint_dir,
                                }
                            )
            existing = _collect_cells(outdir) if args.reuse else pd.DataFrame()
            existing_keys = set()
            if not existing.empty:
                existing_keys = set(
                    zip(
                        existing["ablation_group"],
                        existing["variant"],
                        existing["scenario"],
                        existing["train_seed"].astype(int),
                        existing["eval_seed"].astype(int),
                    )
                )
            pending = []
            for job in jobs:
                spec = job["spec"]
                complete_from_existing = args.reuse and all(
                    (
                        spec["group"],
                        spec["variant"],
                        job["scenario"],
                        int(job["seed"]),
                        eval_seed,
                    )
                    in existing_keys
                    for eval_seed in _expected_eval_seeds(job)
                )
                path = _cell_path(outdir, job)
                if not complete_from_existing and not (
                    args.reuse and _cell_is_complete(path, job)
                ):
                    pending.append(job)
            print(
                f"Evaluating {len(pending)} pending cells "
                f"({len(jobs) - len(pending)} reused) with "
                f"{min(args.eval_workers, max(len(pending), 1))} workers.",
                flush=True,
            )
            if pending:
                with ProcessPoolExecutor(
                    max_workers=max(1, min(args.eval_workers, len(pending)))
                ) as executor:
                    futures = [executor.submit(_evaluation_job, job) for job in pending]
                    for index, future in enumerate(as_completed(futures), start=1):
                        result = future.result()
                        frame = _prepare(pd.DataFrame(result["rows"]))
                        _atomic_csv(frame, _cell_path(outdir, result))
                        if index % 10 == 0 or index == len(pending):
                            _write_outputs(outdir)
                        spec = result["spec"]
                        print(
                            f"[eval {index}/{len(pending)}] group={spec['group']} "
                            f"variant={spec['variant']} scenario={result['scenario']} "
                            f"seed={result['seed']} seconds={result['seconds']:.1f}",
                            flush=True,
                        )

        expected_rows = (
            len(ABLATION_SPECS)
            * len(scenarios)
            * len(seeds)
            * args.episodes
        )
        frame = _write_outputs(outdir, expected_rows=expected_rows)
        print(f"Collected {len(frame)} of {expected_rows} expected rows.", flush=True)
    finally:
        _restore_windows_sleep(sleep_guard)


if __name__ == "__main__":
    main()
