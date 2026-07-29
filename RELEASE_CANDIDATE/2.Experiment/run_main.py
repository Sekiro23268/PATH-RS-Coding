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
import torch

from baselines import (
    apf_policy,
    astar_policy,
    cc_rrt_star_policy,
    deterministic_constrained_policy,
    mcts_policy,
    orca_inspired_policy,
    risk_aware_mpc_policy,
    rrtstar_policy,
)
from config import EnvConfig
from curriculum import CurriculumAirspaceEnv
from environment import CommunicationAwareAirspaceEnv
from experiment_suite import MAIN_SCENARIOS, checkpoint_paths, run_episode, train_configs
from phase_ppo import PhasePPOTrainer
from parameters import private_value
from ppo import PPOTrainer
from scenarios import build_env_config
from td3 import TD3Trainer
from train_ablations import (
    _configure_worker,
    _load_policy as load_paths_policy,
)


LEARNED_METHODS = ("PPO", "TD3", "PATH-RS")
FAST_CLASSICAL_METHODS = (
    "A*",
    "APF",
    "Deterministic Constrained",
    "ORCA-inspired",
    "RRT*",
    "Risk-aware MPC",
)
SLOW_CLASSICAL_METHODS = ("CC-RRT*", "MCTS")
ALL_METHODS = LEARNED_METHODS + FAST_CLASSICAL_METHODS + SLOW_CLASSICAL_METHODS

BASELINE_POLICIES = {
    "A*": astar_policy,
    "APF": apf_policy,
    "CC-RRT*": cc_rrt_star_policy,
    "Deterministic Constrained": deterministic_constrained_policy,
    "MCTS": mcts_policy,
    "ORCA-inspired": orca_inspired_policy,
    "RRT*": rrtstar_policy,
    "Risk-aware MPC": risk_aware_mpc_policy,
}

TRAINER_TYPES = {
    "PPO": PPOTrainer,
    "TD3": TD3Trainer,
    "PATH-RS": PhasePPOTrainer,
}

CODE_FILES = (
    "env.py",
    "environment.py",
    "scenario_presets.py",
    "scenarios.py",
    "curriculum.py",
    "pathrs.py",
    "strategic.py",
)


def _slug(value):
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


def _atomic_csv(frame, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + ".tmp"
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _atomic_json(payload, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
    os.replace(temporary, path)


def _source_fingerprint():
    digest = hashlib.sha256()
    root = os.path.dirname(os.path.abspath(__file__))
    for name in CODE_FILES:
        path = os.path.join(root, name)
        digest.update(name.encode("utf-8"))
        with open(path, "rb") as stream:
            digest.update(stream.read())
    return digest.hexdigest()


def _checkpoint_path(outdir, method, seed):
    checkpoint_dir = os.path.join(outdir, "checkpoints")
    if method == "PATH-RS":
        return os.path.join(checkpoint_dir, f"paths_full_seed{seed}.pt")
    key = method.lower()
    return checkpoint_paths(checkpoint_dir, seed)[key]


def _checkpoint_metadata_path(outdir, method, seed):
    return _checkpoint_path(outdir, method, seed) + ".json"


def _checkpoint_matches(outdir, method, seed, total_timesteps, fingerprint):
    checkpoint = _checkpoint_path(outdir, method, seed)
    metadata_path = _checkpoint_metadata_path(outdir, method, seed)
    if not (os.path.exists(checkpoint) and os.path.exists(metadata_path)):
        return False
    try:
        with open(metadata_path, "r", encoding="utf-8") as stream:
            metadata = json.load(stream)
    except (OSError, ValueError):
        return False
    return bool(
        metadata.get("status") == "complete"
        and metadata.get("method") == method
        and int(metadata.get("seed", -1)) == int(seed)
        and int(metadata.get("total_timesteps", -1)) == int(total_timesteps)
        and metadata.get("source_fingerprint") == fingerprint
        and metadata.get("generator_revision") == "feasible-layout"
    )


def _training_job(payload):
    _configure_worker(payload["torch_threads"])
    method = payload["method"]
    seed = int(payload["seed"])
    total_timesteps = int(payload["total_timesteps"])
    outdir = payload["outdir"]
    fingerprint = payload["source_fingerprint"]
    checkpoint = _checkpoint_path(outdir, method, seed)
    if payload["reuse"] and _checkpoint_matches(
        outdir, method, seed, total_timesteps, fingerprint
    ):
        return {
            "method": method,
            "seed": seed,
            "status": "reused",
            "seconds": 0.0,
        }

    config = train_configs(total_timesteps, seed, "cpu")
    stage_episodes = max(
        private_value("train.curriculum_stage_episodes_min", int),
        total_timesteps
        // private_value("train.curriculum_stage_timestep_divisor", int),
    )
    env = CurriculumAirspaceEnv(
        EnvConfig(),
        stage_episodes=stage_episodes,
        base_seed=seed,
        communication_augmentation=True,
    )
    trainer = TRAINER_TYPES[method](env, config)
    started = time.perf_counter()
    rows = trainer.train()
    elapsed = time.perf_counter() - started

    os.makedirs(os.path.dirname(checkpoint), exist_ok=True)
    temporary = checkpoint + ".tmp"
    trainer.save(temporary)
    os.replace(temporary, checkpoint)
    log_path = os.path.join(
        outdir,
        "training_logs",
        f"{_slug(method)}_seed{seed}.csv",
    )
    _atomic_csv(pd.DataFrame(rows), log_path)
    _atomic_json(
        {
            "status": "complete",
            "method": method,
            "seed": seed,
            "total_timesteps": total_timesteps,
            "device": "cpu",
            "torch_threads": int(payload["torch_threads"]),
            "elapsed_seconds": elapsed,
            "generator_revision": "feasible-layout",
            "source_fingerprint": fingerprint,
            "checkpoint": os.path.basename(checkpoint),
        },
        _checkpoint_metadata_path(outdir, method, seed),
    )
    return {
        "method": method,
        "seed": seed,
        "status": "trained",
        "seconds": elapsed,
    }


def _load_learned_policy(payload, env):
    method = payload["method"]
    seed = int(payload["seed"])
    total_timesteps = int(payload["total_timesteps"])
    outdir = payload["outdir"]
    if method == "PATH-RS":
        return load_paths_policy(
            os.path.join(outdir, "checkpoints"),
            total_timesteps,
            seed,
            "Full",
            env,
        )

    config = train_configs(total_timesteps, seed, "cpu")
    dummy = CurriculumAirspaceEnv(EnvConfig(), base_seed=seed)
    if method == "PPO":
        trainer = PPOTrainer(dummy, config)
        trainer.load(_checkpoint_path(outdir, method, seed))

        def policy(observation):
            normalized = trainer.obs_rms.normalize(observation)
            tensor = torch.as_tensor(
                normalized, dtype=torch.float32, device=trainer.device
            ).unsqueeze(0)
            with torch.inference_mode():
                mean = trainer.agent.actor(tensor)
            return torch.tanh(mean).cpu().numpy().flatten().astype(np.float32)

        return policy

    trainer = TD3Trainer(dummy, config)
    trainer.load(_checkpoint_path(outdir, method, seed))
    runtime = trainer.make_policy()
    return lambda observation: runtime.act(observation)


def _evaluation_job(payload):
    _configure_worker(1)
    method = payload["method"]
    scenario = payload["scenario"]
    cfg = build_env_config(EnvConfig(), scenario, payload["level"])
    env = CommunicationAwareAirspaceEnv(cfg, use_pbrs=True, use_fluid=True)
    if method in LEARNED_METHODS:
        loaded = _load_learned_policy(payload, env)
        policy = (
            (lambda observation: loaded.act(observation))
            if method == "PATH-RS"
            else loaded
        )
    else:
        baseline = BASELINE_POLICIES[method]
        policy = lambda observation: baseline(env, observation)

    scenario_index = MAIN_SCENARIOS.index(scenario)
    rows = []
    started = time.perf_counter()
    episode_start = int(payload.get("episode_start", 0))
    for local_episode in range(int(payload["episodes"])):
        episode = episode_start + local_episode
        eval_seed = (
            100000
            + int(payload["eval_cohort"]) * 10000
            + scenario_index * 1000
            + episode
        )
        np.random.seed(eval_seed)
        result = run_episode(env, policy, eval_seed)
        result.update(
            {
                "method": method,
                "scenario": scenario,
                "train_seed": int(payload["seed"]),
                "eval_cohort": int(payload["eval_cohort"]),
                "eval_seed": eval_seed,
                "episode": episode + 1,
            }
        )
        rows.append(result)
    return {"rows": rows, "seconds": time.perf_counter() - started, **payload}


def _cell_path(
    outdir,
    method,
    scenario,
    seed,
    cohort,
    episode_start=0,
    episode_count=None,
    total_episodes=None,
):
    suffix = ""
    if (
        episode_count is not None
        and total_episodes is not None
        and int(episode_count) < int(total_episodes)
    ):
        first = int(episode_start) + 1
        last = int(episode_start) + int(episode_count)
        suffix = f"_episodes{first}_{last}"
    return os.path.join(
        outdir,
        "cells",
        _slug(method),
        f"{_slug(scenario)}_seed{seed}_cohort{cohort}{suffix}.csv",
    )


def _cell_is_complete(path, payload):
    if not os.path.exists(path):
        return False
    try:
        frame = pd.read_csv(path)
    except (OSError, ValueError):
        return False
    expected = int(payload["episodes"])
    start = int(payload.get("episode_start", 0))
    scenario_index = MAIN_SCENARIOS.index(payload["scenario"])
    expected_seeds = {
        100000
        + int(payload["eval_cohort"]) * 10000
        + scenario_index * 1000
        + episode
        for episode in range(start, start + expected)
    }
    if len(frame) != expected or set(frame["eval_seed"].astype(int)) != expected_seeds:
        return False
    return bool(
        frame["method"].eq(payload["method"]).all()
        and frame["scenario"].eq(payload["scenario"]).all()
        and frame["train_seed"].eq(int(payload["seed"])).all()
        and frame["eval_cohort"].eq(int(payload["eval_cohort"])).all()
    )


def _prepare(frame):
    frame = frame.copy()
    frame["separation_violation"] = (
        pd.to_numeric(frame["min_intruder_sep_m"], errors="coerce") < 1000.0
    ).astype(int)
    return frame


def _collect_cells(outdir):
    cell_root = os.path.join(outdir, "cells")
    paths = []
    for root, _, names in os.walk(cell_root):
        paths.extend(
            os.path.join(root, name) for name in names if name.endswith(".csv")
        )
    if not paths:
        return pd.DataFrame()
    return _prepare(pd.concat([pd.read_csv(path) for path in paths], ignore_index=True))


def _write_outputs(outdir, expected_rows=None):
    frame = _collect_cells(outdir)
    if frame.empty:
        return frame
    frame = frame.sort_values(
        ["method", "scenario", "eval_cohort", "episode"]
    ).reset_index(drop=True)
    _atomic_csv(frame, os.path.join(outdir, "main_episode_results.csv"))

    rows = []
    for (method, scenario), group in frame.groupby(["method", "scenario"]):
        successful = group[group["is_success"].eq(1)]
        rows.append(
            {
                "method": method,
                "scenario": scenario,
                "episodes": len(group),
                "success_pct": 100.0 * group["is_success"].mean(),
                "collision_pct": 100.0 * group["is_collision"].mean(),
                "separation_violation_pct": 100.0
                * group["separation_violation"].mean(),
                "procedure_compliance_pct": 100.0
                * group["procedure_compliance"].mean(),
                "slot_error_steps": group["slot_error_steps"].mean(),
                "successful_flight_time_s": successful["flight_time_s"].mean(),
                "successful_route_length_km": successful["route_length_km"].mean(),
                "mean_replan_ms": group["mean_replan_ms"].mean(),
                "mean_min_intruder_sep_m": group["min_intruder_sep_m"].mean(),
            }
        )
    summary = pd.DataFrame(rows).sort_values(["method", "scenario"])
    _atomic_csv(summary, os.path.join(outdir, "main_summary_by_scenario.csv"))

    method_rows = []
    z_score = 1.959963984540054
    for method, group in frame.groupby("method"):
        successful = group[group["is_success"].eq(1)]
        episodes = len(group)
        success_rate = float(group["is_success"].mean())
        denominator = 1.0 + z_score**2 / episodes
        center = (success_rate + z_score**2 / (2.0 * episodes)) / denominator
        half_width = (
            z_score
            * np.sqrt(
                success_rate * (1.0 - success_rate) / episodes
                + z_score**2 / (4.0 * episodes**2)
            )
            / denominator
        )
        method_rows.append(
            {
                "method": method,
                "episodes": episodes,
                "success_pct": 100.0 * success_rate,
                "success_wilson_95_low_pct": 100.0 * (center - half_width),
                "success_wilson_95_high_pct": 100.0 * (center + half_width),
                "collision_pct": 100.0 * group["is_collision"].mean(),
                "separation_violation_pct": 100.0
                * group["separation_violation"].mean(),
                "procedure_compliance_pct": 100.0
                * group["procedure_compliance"].mean(),
                "slot_error_steps": group["slot_error_steps"].mean(),
                "successful_flight_time_s": successful["flight_time_s"].mean(),
                "successful_route_length_km": successful["route_length_km"].mean(),
                "mean_replan_ms": group["mean_replan_ms"].mean(),
                "mean_min_intruder_sep_m": group["min_intruder_sep_m"].mean(),
            }
        )
    method_summary = pd.DataFrame(method_rows).sort_values(
        ["success_pct", "collision_pct"], ascending=[False, True]
    )
    _atomic_csv(
        method_summary,
        os.path.join(outdir, "main_summary_by_method.csv"),
    )

    if {"PATH-RS", "Risk-aware MPC"}.issubset(set(frame["method"])):
        comparison_columns = [
            "scenario",
            "eval_seed",
            "train_seed",
            "is_success",
            "is_collision",
            "flight_time_s",
            "route_length_km",
            "min_intruder_sep_m",
        ]
        paths = frame.loc[
            frame["method"].eq("PATH-RS"), comparison_columns
        ].rename(columns={column: f"paths_{column}" for column in comparison_columns[2:]})
        mpc = frame.loc[
            frame["method"].eq("Risk-aware MPC"), comparison_columns
        ].rename(columns={column: f"mpc_{column}" for column in comparison_columns[2:]})
        paired = paths.merge(
            mpc,
            on=["scenario", "eval_seed"],
            how="inner",
            validate="one_to_one",
        )
        paired["both_success"] = (
            paired["paths_is_success"].eq(1) & paired["mpc_is_success"].eq(1)
        ).astype(int)
        paired["successful_flight_time_difference_s"] = np.where(
            paired["both_success"].eq(1),
            paired["paths_flight_time_s"] - paired["mpc_flight_time_s"],
            np.nan,
        )
        paired["successful_route_length_difference_km"] = np.where(
            paired["both_success"].eq(1),
            paired["paths_route_length_km"] - paired["mpc_route_length_km"],
            np.nan,
        )
        _atomic_csv(
            paired.sort_values(["scenario", "eval_seed"]),
            os.path.join(outdir, "path_mpc_paired_results.csv"),
        )

    duplicate_count = int(
        frame.duplicated(["method", "scenario", "eval_seed"]).sum()
    )
    quality = {
        "rows": len(frame),
        "expected_rows": expected_rows,
        "is_complete": expected_rows is None or len(frame) == int(expected_rows),
        "duplicate_method_scenario_seed_rows": duplicate_count,
        "methods": sorted(frame["method"].unique().tolist()),
        "scenarios": sorted(frame["scenario"].unique().tolist()),
        "generated_at_unix": time.time(),
    }
    _atomic_json(quality, os.path.join(outdir, "quality_report.json"))
    return frame


def _prevent_windows_sleep():
    if os.name != "nt":
        return None
    import ctypes

    kernel32 = ctypes.windll.kernel32
    kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    return kernel32


def _restore_windows_sleep(kernel32):
    if kernel32 is not None:
        kernel32.SetThreadExecutionState(0x80000000)


def _parse_csv(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("all", "train", "evaluate", "summarize"), default="all")
    parser.add_argument("--train-timesteps", type=int, default=500000)
    parser.add_argument("--seeds", default="101,102,103,104,105")
    parser.add_argument("--eval-cohorts", default="1,2,3,4,5")
    parser.add_argument("--scenarios", default=",".join(MAIN_SCENARIOS))
    parser.add_argument("--methods", default=",".join(ALL_METHODS))
    parser.add_argument("--level", choices=("low", "medium", "high"), default="medium")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--train-workers", type=int, default=8)
    parser.add_argument("--eval-workers", type=int, default=8)
    parser.add_argument("--eval-chunk-size", type=int, default=50)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    seeds = [int(value) for value in _parse_csv(args.seeds)]
    cohorts = [int(value) for value in _parse_csv(args.eval_cohorts)]
    if len(seeds) != len(cohorts):
        raise ValueError("--seeds and --eval-cohorts must have the same length")
    scenarios = _parse_csv(args.scenarios)
    methods = _parse_csv(args.methods)
    unknown_scenarios = sorted(set(scenarios) - set(MAIN_SCENARIOS))
    unknown_methods = sorted(set(methods) - set(ALL_METHODS))
    if unknown_scenarios:
        raise ValueError(f"Unknown scenarios: {unknown_scenarios}")
    if unknown_methods:
        raise ValueError(f"Unknown methods: {unknown_methods}")

    outdir = os.path.abspath(args.outdir)
    os.makedirs(outdir, exist_ok=True)
    fingerprint = _source_fingerprint()
    _atomic_json(
        {
            "source_fingerprint": fingerprint,
            "generator_revision": "feasible-layout",
            "train_timesteps": args.train_timesteps,
            "seeds": seeds,
            "eval_cohorts": cohorts,
            "scenarios": scenarios,
            "methods": methods,
            "episodes": args.episodes,
            "eval_chunk_size": args.eval_chunk_size,
        },
        os.path.join(outdir, "run_manifest.json"),
    )

    sleep_guard = _prevent_windows_sleep()
    try:
        if args.phase in {"all", "train"}:
            train_methods = [method for method in methods if method in LEARNED_METHODS]
            jobs = [
                {
                    "method": method,
                    "seed": seed,
                    "total_timesteps": args.train_timesteps,
                    "outdir": outdir,
                    "torch_threads": args.torch_threads,
                    "source_fingerprint": fingerprint,
                    "reuse": args.reuse,
                }
                for method in train_methods
                for seed in seeds
            ]
            print(
                f"Training {len(jobs)} models with {min(args.train_workers, len(jobs))} workers.",
                flush=True,
            )
            with ProcessPoolExecutor(
                max_workers=max(1, min(args.train_workers, len(jobs)))
            ) as executor:
                futures = [executor.submit(_training_job, job) for job in jobs]
                for index, future in enumerate(as_completed(futures), start=1):
                    result = future.result()
                    print(
                        f"[train {index}/{len(jobs)}] method={result['method']} "
                        f"seed={result['seed']} status={result['status']} "
                        f"seconds={result['seconds']:.1f}",
                        flush=True,
                    )

        if args.phase in {"all", "evaluate"}:
            chunk_size = max(1, min(int(args.eval_chunk_size), int(args.episodes)))
            jobs = []
            for method in methods:
                for scenario in scenarios:
                    for seed, cohort in zip(seeds, cohorts):
                        for episode_start in range(0, args.episodes, chunk_size):
                            jobs.append(
                                {
                                    "method": method,
                                    "seed": seed,
                                    "eval_cohort": cohort,
                                    "scenario": scenario,
                                    "level": args.level,
                                    "episodes": min(
                                        chunk_size, args.episodes - episode_start
                                    ),
                                    "episode_start": episode_start,
                                    "total_episodes": args.episodes,
                                    "total_timesteps": args.train_timesteps,
                                    "outdir": outdir,
                                }
                            )
            existing = _collect_cells(outdir) if args.reuse else pd.DataFrame()
            existing_keys = set()
            if not existing.empty:
                existing_keys = set(
                    zip(
                        existing["method"],
                        existing["scenario"],
                        existing["train_seed"].astype(int),
                        existing["eval_seed"].astype(int),
                    )
                )
            pending = []
            for job in jobs:
                scenario_index = MAIN_SCENARIOS.index(job["scenario"])
                expected_seeds = {
                    100000
                    + int(job["eval_cohort"]) * 10000
                    + scenario_index * 1000
                    + episode
                    for episode in range(
                        int(job["episode_start"]),
                        int(job["episode_start"]) + int(job["episodes"]),
                    )
                }
                if args.reuse and all(
                    (
                        job["method"],
                        job["scenario"],
                        int(job["seed"]),
                        eval_seed,
                    )
                    in existing_keys
                    for eval_seed in expected_seeds
                ):
                    continue
                path = _cell_path(
                    outdir,
                    job["method"],
                    job["scenario"],
                    job["seed"],
                    job["eval_cohort"],
                    job["episode_start"],
                    job["episodes"],
                    job["total_episodes"],
                )
                if not (args.reuse and _cell_is_complete(path, job)):
                    pending.append(job)
            print(
                f"Evaluating {len(pending)} pending cells ({len(jobs) - len(pending)} reused) "
                f"with {min(args.eval_workers, max(len(pending), 1))} workers.",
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
                        path = _cell_path(
                            outdir,
                            result["method"],
                            result["scenario"],
                            result["seed"],
                            result["eval_cohort"],
                            result["episode_start"],
                            result["episodes"],
                            result["total_episodes"],
                        )
                        _atomic_csv(frame, path)
                        if index % 5 == 0 or index == len(pending):
                            _write_outputs(outdir)
                        print(
                            f"[eval {index}/{len(pending)}] method={result['method']} "
                            f"scenario={result['scenario']} seed={result['seed']} "
                            f"seconds={result['seconds']:.1f}",
                            flush=True,
                        )

        expected_rows = len(methods) * len(scenarios) * len(seeds) * args.episodes
        frame = _write_outputs(outdir, expected_rows=expected_rows)
        print(
            f"Collected {len(frame)} of {expected_rows} expected rows.",
            flush=True,
        )
    finally:
        _restore_windows_sleep(sleep_guard)


if __name__ == "__main__":
    main()
