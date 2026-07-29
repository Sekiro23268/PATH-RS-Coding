from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
import torch

from config import EnvConfig
from curriculum import CurriculumAirspaceEnv
from environment import CommunicationAwareAirspaceEnv
from experiment_suite import (
    COMMUNICATION_SCENARIOS,
    MAIN_SCENARIOS,
    run_episode,
    train_configs,
)
from phase_ppo import PhasePPOTrainer, PhasePolicyRuntime
from parameters import private_value
from pathrs import PATHRSPolicy
from scenarios import build_env_config


SHARED_POLICY = "Shared Policy"
VARIANTS = ("Full", "w/o Temporal Memory", SHARED_POLICY)
VARIANT_SLUGS = {
    "full": "Full",
    "no_memory": "w/o Temporal Memory",
    "shared_policy": SHARED_POLICY,
}


def _configure_worker():
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def _variant_config(total_timesteps, seed, variant):
    cfg = train_configs(total_timesteps, seed, "cpu")
    if variant == "w/o Temporal Memory":
        cfg.history_length = 1
    if variant == SHARED_POLICY:
        cfg.shared_policy_head = True
    return cfg


def _checkpoint_path(checkpoint_dir, variant, seed):
    slug = {
        "Full": "full",
        "w/o Temporal Memory": "no_memory",
        SHARED_POLICY: "shared_policy",
    }[variant]
    return os.path.join(checkpoint_dir, f"paths_{slug}_seed{seed}.pt")


def _train_job(payload):
    _configure_worker()
    seed = payload["seed"]
    variant = payload["variant"]
    checkpoint = _checkpoint_path(payload["checkpoint_dir"], variant, seed)
    log_path = checkpoint + ".training.csv"
    if payload["reuse"] and os.path.exists(checkpoint) and os.path.exists(log_path):
        return {"seed": seed, "variant": variant, "status": "reused", "seconds": 0.0}
    cfg = _variant_config(payload["total_timesteps"], seed, variant)
    env = CurriculumAirspaceEnv(
        EnvConfig(),
        stage_episodes=max(
            private_value("train.curriculum_stage_episodes_min", int),
            payload["total_timesteps"]
            // private_value("train.curriculum_stage_timestep_divisor", int),
        ),
        base_seed=seed,
        communication_augmentation=True,
    )
    trainer = PhasePPOTrainer(env, cfg)
    started = time.perf_counter()
    rows = trainer.train()
    elapsed = time.perf_counter() - started
    temporary = checkpoint + ".tmp"
    trainer.save(temporary)
    os.replace(temporary, checkpoint)
    pd.DataFrame(rows).to_csv(log_path, index=False)
    return {"seed": seed, "variant": variant, "status": "trained", "seconds": elapsed}


def _load_policy(checkpoint_dir, total_timesteps, seed, variant, env, hard_shield=True, aoi=True):
    cfg = _variant_config(total_timesteps, seed, variant)
    dummy = CurriculumAirspaceEnv(EnvConfig(), base_seed=seed)
    trainer = PhasePPOTrainer(dummy, cfg)
    trainer.load(_checkpoint_path(checkpoint_dir, variant, seed))
    runtime = PhasePolicyRuntime(
        trainer.agent,
        trainer.obs_rms,
        cfg.history_length,
        "cpu",
    )
    return PATHRSPolicy(
        env,
        runtime,
        use_phase_heads=variant != SHARED_POLICY,
        use_phase_control=True,
        use_hard_shield=hard_shield,
        use_aoi_margin=aoi,
    )


def _evaluate_job(payload):
    _configure_worker()
    seed = payload["seed"]
    scenario = payload["scenario"]
    scenario_index = MAIN_SCENARIOS.index(scenario)
    rows = []
    structural = list(VARIANTS) + ["w/o Hard Safety Shield"]
    for variant in structural:
        cfg = build_env_config(EnvConfig(), scenario, "medium")
        env = CommunicationAwareAirspaceEnv(cfg, use_pbrs=True, use_fluid=True)
        model_variant = "Full" if variant == "w/o Hard Safety Shield" else variant
        policy = _load_policy(
            payload["checkpoint_dir"],
            payload["total_timesteps"],
            seed,
            model_variant,
            env,
            hard_shield=variant != "w/o Hard Safety Shield",
        )
        for episode in range(payload["episodes"]):
            eval_seed = 910000 + seed * 10000 + scenario_index * 1000 + episode
            result = run_episode(env, lambda observation: policy.act(observation), eval_seed)
            result.update({
                "ablation_group": "structural",
                "variant": variant,
                "scenario": scenario,
                "train_seed": seed,
                "eval_seed": eval_seed,
                "episode": episode + 1,
                "communication_condition": "ideal",
            })
            rows.append(result)

    if scenario in COMMUNICATION_SCENARIOS:
        for variant in VARIANTS:
            cfg = build_env_config(EnvConfig(), scenario, "medium")
            cfg.communication_delay_steps = 3
            cfg.packet_loss_rate = 0.20
            env = CommunicationAwareAirspaceEnv(cfg, use_pbrs=True, use_fluid=True)
            policy = _load_policy(
                payload["checkpoint_dir"],
                payload["total_timesteps"],
                seed,
                variant,
                env,
            )
            communication_index = COMMUNICATION_SCENARIOS.index(scenario)
            for episode in range(payload["episodes"]):
                eval_seed = 930000 + seed * 10000 + communication_index * 1000 + episode
                result = run_episode(
                    env, lambda observation: policy.act(observation), eval_seed
                )
                result.update({
                    "ablation_group": "context",
                    "variant": variant,
                    "scenario": scenario,
                    "train_seed": seed,
                    "eval_seed": eval_seed,
                    "episode": episode + 1,
                    "communication_condition": "delay_3_loss_20",
                })
                rows.append(result)

        for variant, use_aoi in (("Full", True), ("w/o AoI-aware Margin", False)):
            cfg = build_env_config(EnvConfig(), scenario, "medium")
            cfg.communication_delay_steps = 3
            cfg.packet_loss_rate = 0.20
            env = CommunicationAwareAirspaceEnv(cfg, use_pbrs=True, use_fluid=True)
            policy = _load_policy(
                payload["checkpoint_dir"],
                payload["total_timesteps"],
                seed,
                "Full",
                env,
                aoi=use_aoi,
            )
            communication_index = COMMUNICATION_SCENARIOS.index(scenario)
            for episode in range(payload["episodes"]):
                eval_seed = 920000 + seed * 10000 + communication_index * 1000 + episode
                result = run_episode(env, lambda observation: policy.act(observation), eval_seed)
                result.update({
                    "ablation_group": "communication",
                    "variant": variant,
                    "scenario": scenario,
                    "train_seed": seed,
                    "eval_seed": eval_seed,
                    "episode": episode + 1,
                    "communication_condition": "delay_3_loss_20",
                })
                rows.append(result)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-timesteps", type=int, default=100000)
    parser.add_argument("--seeds", default="31,32,33")
    parser.add_argument("--scenarios", default=",".join(MAIN_SCENARIOS))
    parser.add_argument("--variants", default="all")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",")]
    scenarios = [value.strip() for value in args.scenarios.split(",") if value.strip()]
    unknown_scenarios = sorted(set(scenarios) - set(MAIN_SCENARIOS))
    if unknown_scenarios:
        raise ValueError(f"Unknown scenarios: {unknown_scenarios}")
    if args.variants == "all":
        train_variants = list(VARIANTS)
    else:
        variant_slugs = [value.strip() for value in args.variants.split(",") if value.strip()]
        unknown_variants = sorted(set(variant_slugs) - set(VARIANT_SLUGS))
        if unknown_variants:
            raise ValueError(f"Unknown variant slugs: {unknown_variants}")
        train_variants = [VARIANT_SLUGS[value] for value in variant_slugs]
    outdir = os.path.abspath(args.outdir)
    checkpoint_dir = os.path.join(outdir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    train_jobs = [
        {
            "seed": seed,
            "variant": variant,
            "total_timesteps": args.train_timesteps,
            "checkpoint_dir": checkpoint_dir,
            "reuse": args.reuse,
        }
        for seed in seeds
        for variant in train_variants
    ]
    with ProcessPoolExecutor(max_workers=min(args.workers, len(train_jobs))) as executor:
        futures = [executor.submit(_train_job, job) for job in train_jobs]
        for index, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            print(
                f"[train {index}/{len(futures)}] seed={result['seed']} "
                f"variant={result['variant']} status={result['status']} "
                f"seconds={result['seconds']:.1f}",
                flush=True,
            )

    eval_jobs = [
        {
            "seed": seed,
            "scenario": scenario,
            "episodes": args.episodes,
            "total_timesteps": args.train_timesteps,
            "checkpoint_dir": checkpoint_dir,
        }
        for seed in seeds
        for scenario in scenarios
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(eval_jobs))) as executor:
        futures = [executor.submit(_evaluate_job, job) for job in eval_jobs]
        for index, future in enumerate(as_completed(futures), start=1):
            rows.extend(future.result())
            pd.DataFrame(rows).to_csv(
                os.path.join(outdir, "ablation_results_partial.csv"), index=False
            )
            print(f"[eval {index}/{len(futures)}]", flush=True)

    frame = pd.DataFrame(rows)
    frame["separation_violation"] = (
        frame["min_intruder_sep_m"] < 1000.0
    ).astype(int)
    frame.to_csv(os.path.join(outdir, "ablation_results.csv"), index=False)
    metrics = [
        "is_success",
        "is_collision",
        "separation_violation",
        "procedure_compliance",
        "slot_error_steps",
        "min_intruder_sep_m",
        "shield_intervention_rate",
        "mean_shield_adjustment",
    ]
    frame.groupby(
        ["ablation_group", "communication_condition", "variant", "scenario"],
        dropna=False,
    )[metrics].mean().reset_index().to_csv(
        os.path.join(outdir, "ablation_summary.csv"), index=False
    )


if __name__ == "__main__":
    main()
