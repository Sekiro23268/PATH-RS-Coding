from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

try:
    from .baselines import (
        apf_policy,
        astar_policy,
        cc_rrt_star_policy,
        deterministic_constrained_policy,
        mcts_policy,
        orca_inspired_policy,
        risk_aware_mpc_policy,
        rrtstar_policy,
    )
    from .config import EnvConfig, TrainConfig
    from .curriculum import CurriculumAirspaceEnv
    from .environment import CommunicationAwareAirspaceEnv
    from .parameters import private_value
    from .phase_ppo import PhasePPOTrainer, PhasePolicyRuntime
    from .ppo import PPOTrainer
    from .pathrs import PATHRSPolicy
    from .scenarios import build_env_config
    from .td3 import TD3Trainer
except ImportError:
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
    from config import EnvConfig, TrainConfig
    from curriculum import CurriculumAirspaceEnv
    from environment import CommunicationAwareAirspaceEnv
    from parameters import private_value
    from phase_ppo import PhasePPOTrainer, PhasePolicyRuntime
    from ppo import PPOTrainer
    from pathrs import PATHRSPolicy
    from scenarios import build_env_config
    from td3 import TD3Trainer


MAIN_SCENARIOS = [
    "urban_canyon",
    "dense_obstacle",
    "dynamic_conflict",
    "uncertain_prediction",
    "corridor_intersection",
    "vertiport_arrival_departure",
]

COMMUNICATION_SCENARIOS = [
    "dynamic_conflict",
    "corridor_intersection",
    "vertiport_arrival_departure",
]

COMMUNICATION_CONDITIONS = [
    ("ideal", 0, 0.0),
    ("delay_1", 1, 0.0),
    ("delay_3", 3, 0.0),
    ("delay_5", 5, 0.0),
    ("loss_10", 0, 0.10),
    ("loss_20", 0, 0.20),
    ("loss_30", 0, 0.30),
    ("delay_3_loss_20", 3, 0.20),
]


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def train_configs(total_timesteps, seed, device):
    common = dict(
        total_timesteps=total_timesteps,
        num_steps=private_value("train.num_steps", int),
        num_epochs=private_value("train.num_epochs", int),
        minibatch_size=private_value("train.minibatch_size", int),
        batch_size=private_value("train.batch_size", int),
        seed=seed,
        device=device,
        hidden_size=private_value("train.hidden_size", int),
    )
    return TrainConfig(
        **common,
        history_length=private_value("train.history_length", int),
        recurrent_hidden_size=private_value("train.recurrent_hidden_size", int),
        phase_count=4,
        switch_loss_coef=private_value("train.switch_loss_coef"),
    )


def checkpoint_paths(checkpoint_dir, seed):
    return {
        "ppo": os.path.join(checkpoint_dir, f"ppo_seed{seed}.pt"),
        "td3": os.path.join(checkpoint_dir, f"td3_seed{seed}.pt"),
        "paths": os.path.join(checkpoint_dir, f"paths_seed{seed}.pt"),
    }


def train_learned_methods(total_timesteps, seed, outdir, checkpoint_dir, device, reuse_checkpoints):
    ensure_dir(outdir)
    ensure_dir(checkpoint_dir)
    config = train_configs(total_timesteps, seed, device)
    stage_episodes = max(
        private_value("train.curriculum_stage_episodes_min", int),
        total_timesteps
        // private_value("train.curriculum_stage_timestep_divisor", int),
    )
    checkpoints = checkpoint_paths(checkpoint_dir, seed)

    def make_env():
        return CurriculumAirspaceEnv(
            EnvConfig(),
            stage_episodes=stage_episodes,
            base_seed=seed,
            communication_augmentation=True,
        )

    ppo = PPOTrainer(make_env(), config)
    if reuse_checkpoints and os.path.exists(checkpoints["ppo"]):
        ppo.load(checkpoints["ppo"])
    else:
        rows = ppo.train()
        ppo.save(checkpoints["ppo"])
        pd.DataFrame(rows).to_csv(os.path.join(outdir, f"ppo_seed{seed}.csv"), index=False)

    td3 = TD3Trainer(make_env(), config)
    if reuse_checkpoints and os.path.exists(checkpoints["td3"]):
        td3.load(checkpoints["td3"])
    else:
        rows = td3.train()
        td3.save(checkpoints["td3"])
        pd.DataFrame(rows).to_csv(os.path.join(outdir, f"td3_seed{seed}.csv"), index=False)

    paths = PhasePPOTrainer(make_env(), config)
    if reuse_checkpoints and os.path.exists(checkpoints["paths"]):
        paths.load(checkpoints["paths"])
    else:
        rows = paths.train()
        paths.save(checkpoints["paths"])
        pd.DataFrame(rows).to_csv(os.path.join(outdir, f"paths_seed{seed}.csv"), index=False)

    def ppo_factory(env):
        def policy(observation):
            normalized = ppo.obs_rms.normalize(observation)
            tensor = torch.tensor(normalized, dtype=torch.float32, device=ppo.device).unsqueeze(0)
            with torch.no_grad():
                mean = ppo.agent.actor(tensor)
            return torch.tanh(mean).cpu().numpy().flatten().astype(np.float32)
        return policy

    td3_policy = td3.make_policy()

    def td3_factory(env):
        return lambda observation: td3_policy.act(observation)

    def paths_factory(
        env,
        use_hard_shield=True,
        use_phase_heads=True,
        use_phase_control=True,
        use_memory=True,
        use_aoi_margin=True,
    ):
        runtime = PhasePolicyRuntime(
            paths.agent,
            paths.obs_rms,
            config.history_length,
            paths.device,
        )
        wrapped = PATHRSPolicy(
            env,
            runtime,
            use_memory=use_memory,
            use_phase_heads=use_phase_heads,
            use_phase_control=use_phase_control,
            use_hard_shield=use_hard_shield,
            use_aoi_margin=use_aoi_margin,
        )
        return lambda observation: wrapped.act(observation)

    return {
        "PPO": ppo_factory,
        "TD3": td3_factory,
        "PATH-RS": paths_factory,
    }


def method_factories(learned, pilot=False):
    methods = [
        ("A*", lambda env: lambda obs: astar_policy(env, obs)),
        ("Risk-aware MPC", lambda env: lambda obs: risk_aware_mpc_policy(env, obs)),
        ("PPO", learned["PPO"]),
        ("TD3", learned["TD3"]),
        ("PATH-RS", learned["PATH-RS"]),
    ]
    if pilot:
        return methods
    return methods[:2] + [
        ("APF", lambda env: lambda obs: apf_policy(env, obs)),
        ("RRT*", lambda env: lambda obs: rrtstar_policy(env, obs)),
        ("CC-RRT*", lambda env: lambda obs: cc_rrt_star_policy(env, obs)),
        ("ORCA-inspired", lambda env: lambda obs: orca_inspired_policy(env, obs)),
        ("MCTS", lambda env: lambda obs: mcts_policy(env, obs)),
        ("Deterministic Constrained", lambda env: lambda obs: deterministic_constrained_policy(env, obs)),
    ] + methods[2:]


def _episode_procedure_compliance(env, mean_corridor_deviation, last_info):
    has_corridor = bool(env.cfg.corridor_centerline)
    has_gate = env.cfg.terminal_entry_gate is not None
    has_slot = env.cfg.terminal_target_step is not None
    if not (has_corridor or has_gate or has_slot):
        return np.nan

    corridor_ok = (
        not has_corridor
        or (
            np.isfinite(mean_corridor_deviation)
            and mean_corridor_deviation <= env.cfg.procedure_corridor_limit_m
        )
    )
    gate_ok = not has_gate or float(last_info.get("gate_compliant", 0.0)) == 1.0
    slot_ok = not has_slot or float(last_info.get("on_time_arrival", 0.0)) == 1.0
    return float(corridor_ok and gate_ok and slot_ok)


def run_episode(env, policy, seed):
    observation, _ = env.reset(seed=seed)
    done = False
    total_reward = 0.0
    replanning = []
    risks = []
    intruder_separations = []
    risk_clearances = []
    corridor_deviations = []
    communication_ages = []
    packet_receipts = []
    route_length = 0.0
    previous_position = env.pos.copy()
    last_info = {}
    while not done:
        start = time.perf_counter()
        action = np.asarray(policy(observation), dtype=np.float32)
        replanning.append((time.perf_counter() - start) * 1000.0)
        observation, reward, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)
        total_reward += float(reward)
        current_position = np.asarray(info.get("position", env.pos), dtype=np.float32)
        route_length += float(np.linalg.norm(current_position - previous_position))
        previous_position = current_position
        risks.append(float(info.get("risk", 0.0)))
        intruder_separations.append(float(info.get("min_intruder_sep", np.nan)))
        risk_clearances.append(float(info.get("min_risk_source_clearance", np.nan)))
        corridor_deviations.append(float(info.get("corridor_deviation", np.nan)))
        communication_ages.append(float(info.get("communication_aoi_steps", 0.0)))
        packet_receipts.append(float(info.get("packet_received", 1.0)))
        last_info = info
    valid_corridor_deviations = np.asarray(corridor_deviations, dtype=float)
    valid_corridor_deviations = valid_corridor_deviations[
        np.isfinite(valid_corridor_deviations)
    ]
    mean_corridor_deviation = (
        float(valid_corridor_deviations.mean())
        if len(valid_corridor_deviations) else np.nan
    )
    procedure_compliance = _episode_procedure_compliance(
        env, mean_corridor_deviation, last_info
    )
    return {
        "reward": total_reward,
        "steps": int(env.step_count),
        "flight_time_s": float(env.step_count * env.cfg.dt),
        "route_length_km": route_length / 1000.0,
        "is_success": int(last_info.get("is_success", 0)),
        "is_collision": int(last_info.get("is_collision", 0)),
        "reason": last_info.get("reason", "unknown"),
        "mean_risk": float(np.mean(risks)),
        "min_intruder_sep_m": float(np.nanmin(intruder_separations)),
        "min_risk_source_clearance_m": float(np.nanmin(risk_clearances)),
        "mean_corridor_deviation_m": mean_corridor_deviation,
        "gate_compliance": float(last_info.get("gate_compliant", np.nan)),
        "on_time_arrival": float(last_info.get("on_time_arrival", np.nan)),
        "procedure_compliance": procedure_compliance,
        "slot_error_steps": float(last_info.get("slot_error_steps", np.nan)),
        "mean_replan_ms": float(np.mean(replanning)),
        "p95_replan_ms": float(np.percentile(replanning, 95)),
        "emergency_activations": int(last_info.get("emergency_activations", 0)),
        "emergency_steps": int(last_info.get("emergency_steps", 0)),
        "empty_safe_set_events": int(last_info.get("empty_safe_set_events", 0)),
        "learned_candidate_rate": float(
            last_info.get("learned_candidate_steps", 0) / max(env.step_count, 1)
        ),
        "shield_intervention_rate": float(
            last_info.get("shield_interventions", 0) / max(env.step_count, 1)
        ),
        "mean_shield_adjustment": float(
            last_info.get("shield_adjustment_sum", 0.0) / max(env.step_count, 1)
        ),
        "mean_aoi_steps": float(np.mean(communication_ages)),
        "packet_delivery_rate": float(np.mean(packet_receipts)),
    }


def evaluate_suite(learned, scenarios, episodes, train_seed, pilot):
    rows = []
    for scenario in scenarios:
        scenario_index = MAIN_SCENARIOS.index(scenario)
        cfg = build_env_config(EnvConfig(), scenario, "medium")
        for method_name, factory in method_factories(learned, pilot=pilot):
            env = CommunicationAwareAirspaceEnv(cfg, use_pbrs=True, use_fluid=True)
            policy = factory(env)
            for episode in range(episodes):
                eval_seed = 100000 + train_seed * 10000 + scenario_index * 1000 + episode
                result = run_episode(env, policy, eval_seed)
                result.update({
                    "scenario": scenario,
                    "method": method_name,
                    "train_seed": train_seed,
                    "eval_seed": eval_seed,
                    "episode": episode + 1,
                })
                rows.append(result)
    return rows


def evaluate_communication_suite(learned, episodes, train_seed, scenarios=None):
    rows = []
    factory = learned["PATH-RS"]
    selected_scenarios = COMMUNICATION_SCENARIOS if scenarios is None else scenarios
    for scenario in selected_scenarios:
        scenario_index = COMMUNICATION_SCENARIOS.index(scenario)
        for condition_index, (condition, delay_steps, packet_loss) in enumerate(COMMUNICATION_CONDITIONS):
            cfg = build_env_config(EnvConfig(), scenario, "medium")
            cfg.communication_delay_steps = int(delay_steps)
            cfg.packet_loss_rate = float(packet_loss)
            env = CommunicationAwareAirspaceEnv(cfg, use_pbrs=True, use_fluid=True)
            policy = factory(env)
            for episode in range(episodes):
                eval_seed = (
                    700000
                    + train_seed * 10000
                    + scenario_index * 1000
                    + episode
                )
                result = run_episode(env, policy, eval_seed)
                result.update({
                    "scenario": scenario,
                    "communication_condition": condition,
                    "delay_steps": int(delay_steps),
                    "packet_loss_rate": float(packet_loss),
                    "train_seed": train_seed,
                    "eval_seed": eval_seed,
                    "episode": episode + 1,
                })
                rows.append(result)
    return rows


def evaluate_ablation_suite(learned, episodes, train_seed, scenarios=None):
    variants = [
        ("structural", "Full", {}, 0, 0.0, MAIN_SCENARIOS),
        (
            "structural",
            "w/o Temporal Memory",
            {"use_memory": False},
            0,
            0.0,
            MAIN_SCENARIOS,
        ),
        (
            "structural",
            "Shared Policy",
            {"use_phase_heads": False},
            0,
            0.0,
            MAIN_SCENARIOS,
        ),
        (
            "structural",
            "w/o Hard Safety Shield",
            {"use_hard_shield": False},
            0,
            0.0,
            MAIN_SCENARIOS,
        ),
        (
            "communication",
            "Full",
            {},
            3,
            0.20,
            COMMUNICATION_SCENARIOS,
        ),
        (
            "communication",
            "w/o AoI-aware Margin",
            {"use_aoi_margin": False},
            3,
            0.20,
            COMMUNICATION_SCENARIOS,
        ),
    ]
    rows = []
    factory = learned["PATH-RS"]
    selected_scenarios = MAIN_SCENARIOS if scenarios is None else scenarios
    for scenario in selected_scenarios:
        scenario_index = MAIN_SCENARIOS.index(scenario)
        for variant_index, (
            ablation_group,
            variant,
            options,
            delay_steps,
            packet_loss,
            valid_scenarios,
        ) in enumerate(variants):
            if scenario not in valid_scenarios:
                continue
            cfg = build_env_config(EnvConfig(), scenario, "medium")
            cfg.communication_delay_steps = int(delay_steps)
            cfg.packet_loss_rate = float(packet_loss)
            env = CommunicationAwareAirspaceEnv(cfg, use_pbrs=True, use_fluid=True)
            policy = factory(env, **options)
            for episode in range(episodes):
                group_offset = 500000 if ablation_group == "structural" else 600000
                eval_seed = (
                    group_offset
                    + train_seed * 10000
                    + scenario_index * 1000
                    + episode
                )
                result = run_episode(env, policy, eval_seed)
                result.update({
                    "scenario": scenario,
                    "ablation_group": ablation_group,
                    "variant": variant,
                    "communication_condition": (
                        "delay_3_loss_20" if ablation_group == "communication" else "ideal"
                    ),
                    "delay_steps": int(delay_steps),
                    "packet_loss_rate": float(packet_loss),
                    "train_seed": train_seed,
                    "eval_seed": eval_seed,
                    "episode": episode + 1,
                })
                rows.append(result)
    return rows


def summarize_communication(frame):
    metrics = [
        "is_success",
        "is_collision",
        "procedure_compliance",
        "slot_error_steps",
        "min_intruder_sep_m",
        "mean_aoi_steps",
        "packet_delivery_rate",
    ]
    return frame.groupby(
        ["scenario", "communication_condition", "delay_steps", "packet_loss_rate"],
        dropna=False,
    )[metrics].mean().reset_index()


def summarize(frame):
    metrics = [
        "is_success",
        "is_collision",
        "mean_risk",
        "min_intruder_sep_m",
        "procedure_compliance",
        "slot_error_steps",
        "mean_replan_ms",
        "p95_replan_ms",
    ]
    return frame.groupby(["method", "scenario"], dropna=False)[metrics].mean().reset_index()


def parse_int_list(value):
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_str_list(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-timesteps", type=int, default=500000)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seeds", type=str, default="1,2,3,4,5")
    parser.add_argument("--scenarios", type=str, default=",".join(MAIN_SCENARIOS))
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--outdir", type=str, default="../3.Results/paper_suite")
    parser.add_argument("--reuse-checkpoints", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--run-communication", action="store_true")
    parser.add_argument("--communication-episodes", type=int, default=20)
    parser.add_argument("--run-ablation", action="store_true")
    parser.add_argument("--ablation-episodes", type=int, default=20)
    args = parser.parse_args()

    ensure_dir(args.outdir)
    training_dir = os.path.join(args.outdir, "training_logs")
    checkpoint_dir = os.path.join(args.outdir, "checkpoints")
    ensure_dir(training_dir)
    ensure_dir(checkpoint_dir)
    all_rows = []
    communication_rows = []
    ablation_rows = []

    for seed in parse_int_list(args.seeds):
        learned = train_learned_methods(
            args.train_timesteps,
            seed,
            training_dir,
            checkpoint_dir,
            args.device,
            args.reuse_checkpoints,
        )
        all_rows.extend(evaluate_suite(
            learned,
            parse_str_list(args.scenarios),
            args.episodes,
            seed,
            args.pilot,
        ))
        if args.run_communication:
            communication_rows.extend(evaluate_communication_suite(
                learned,
                args.communication_episodes,
                seed,
            ))
            communication_frame = pd.DataFrame(communication_rows)
            communication_frame.to_csv(
                os.path.join(args.outdir, "communication_episode_results_partial.csv"),
                index=False,
            )
        if args.run_ablation:
            ablation_rows.extend(evaluate_ablation_suite(
                learned,
                args.ablation_episodes,
                seed,
            ))
            pd.DataFrame(ablation_rows).to_csv(
                os.path.join(args.outdir, "ablation_episode_results_partial.csv"),
                index=False,
            )
        pd.DataFrame(all_rows).to_csv(os.path.join(args.outdir, "main_episode_results_partial.csv"), index=False)

    frame = pd.DataFrame(all_rows)
    frame.to_csv(os.path.join(args.outdir, "main_episode_results.csv"), index=False)
    summarize(frame).to_csv(os.path.join(args.outdir, "main_summary_by_scenario.csv"), index=False)
    if communication_rows:
        communication_frame = pd.DataFrame(communication_rows)
        communication_frame.to_csv(
            os.path.join(args.outdir, "communication_episode_results.csv"),
            index=False,
        )
        summarize_communication(communication_frame).to_csv(
            os.path.join(args.outdir, "communication_summary.csv"),
            index=False,
        )
    if ablation_rows:
        ablation_frame = pd.DataFrame(ablation_rows)
        ablation_frame.to_csv(
            os.path.join(args.outdir, "ablation_episode_results.csv"),
            index=False,
        )
        summarize_ablation = ablation_frame.groupby(
            [
                "ablation_group",
                "communication_condition",
                "variant",
                "scenario",
            ],
            dropna=False,
        )[[
            "is_success",
            "is_collision",
            "procedure_compliance",
            "slot_error_steps",
            "min_intruder_sep_m",
            "mean_replan_ms",
        ]].mean().reset_index()
        summarize_ablation.to_csv(
            os.path.join(args.outdir, "ablation_summary.csv"),
            index=False,
        )


if __name__ == "__main__":
    main()
