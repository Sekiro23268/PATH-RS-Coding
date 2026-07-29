from __future__ import annotations

import argparse
import hashlib
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from config import EnvConfig
from curriculum import CurriculumAirspaceEnv
from environment import CommunicationAwareAirspaceEnv
from phase_ppo import PhasePPOTrainer, PhasePolicyRuntime
from parameters import private_value
from pathrs import PATHRSPolicy
from run_ablation import GENERATOR_REVISION, _main_full_checkpoint_matches
from run_main import (
    _atomic_csv,
    _atomic_json,
    _prevent_windows_sleep,
    _restore_windows_sleep,
    _source_fingerprint,
)
from train_ablations import (
    _checkpoint_path,
    _configure_worker,
    _variant_config,
)


CONDITIONS = (
    ("ideal", 0, 0.0),
    ("delay_3", 3, 0.0),
    ("loss_20", 0, 0.20),
    ("delay_3_loss_20", 3, 0.20),
)
MODES = ("independent", "cooperative")
MULTI_GENERATOR_REVISION = "matched-crossing"
METRICS = (
    "is_success",
    "is_collision",
    "separation_violation",
    "procedure_compliance",
    "slot_error_steps",
    "minimum_separation_m",
    "makespan_steps",
    "mean_completion_steps",
    "route_length_km_per_agent",
    "mean_replan_ms_per_agent",
    "coordination_overhead_ms_per_agent",
    "mean_aoi_steps",
    "packet_delivery_rate",
)


class ExternalTrafficAirspaceEnv(CommunicationAwareAirspaceEnv):
    """PATH-RS environment whose moving intruders are synchronized externally."""

    def _update_dynamic(self):
        # The multi-aircraft orchestrator advances every aircraft simultaneously.
        return None

    def synchronize_external_traffic(self, traffic):
        if len(traffic) != len(self.dyn_obs_list):
            raise ValueError("External traffic count changed within an episode")
        for obj, state in zip(self.dyn_obs_list, traffic):
            obj["start"] = np.asarray(state["start"], dtype=np.float32).copy()
            obj["end"] = np.asarray(state["end"], dtype=np.float32).copy()
            obj["pos"] = np.asarray(state["pos"], dtype=np.float32).copy()
            obj["true_pos"] = obj["pos"].copy()
            obj["vel"] = np.asarray(state["vel"], dtype=np.float32).copy()
            obj["radius"] = 0.0
            obj["speed"] = float(state["speed"])
        self._refresh_observations()
        return self._obs()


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


def _eval_seed(num_agents, cohort, episode_zero_based):
    return (
        6_000_000
        + int(cohort) * 10000
        + int(num_agents) * 1000
        + int(episode_zero_based)
    )


def _geometry(num_agents, seed):
    rng = np.random.default_rng(seed)
    center = np.array([10000.0, 10000.0], dtype=np.float32)
    rotation = float(rng.uniform(-0.12, 0.12))
    angles = rotation + np.arange(num_agents, dtype=np.float32) * np.pi / num_agents
    directions = np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)
    approach = rng.uniform(6500.0, 7500.0, size=num_agents).astype(np.float32)
    departure = rng.uniform(6500.0, 7500.0, size=num_agents).astype(np.float32)
    starts = center - directions * approach[:, None]
    goals = center + directions * departure[:, None]
    nominal_speeds = rng.uniform(92.0, 108.0, size=num_agents).astype(np.float32)
    eta = approach / nominal_speeds
    order = np.argsort(eta, kind="stable")
    required_gap = int(
        np.ceil(
            private_value("multi_agent.required_gap_factor")
            * private_value("multi_agent.minimum_separation_m")
            / float(np.mean(nominal_speeds))
        )
    )
    slots = np.zeros(num_agents, dtype=np.float32)
    previous = -np.inf
    for agent in order:
        slot = float(np.ceil(eta[agent]))
        if np.isfinite(previous):
            slot = max(slot, previous + required_gap)
        slots[agent] = slot
        previous = slot
    return {
        "center": center,
        "directions": directions,
        "starts": starts,
        "goals": goals,
        "nominal_speeds": nominal_speeds,
        "slots": slots,
        "slot_order": order,
        "required_gap_steps": required_gap,
    }


def _traffic_spec(start, goal, pos, velocity, speed):
    return {
        "start": np.asarray(start, dtype=np.float32).copy(),
        "end": np.asarray(goal, dtype=np.float32).copy(),
        "radius": 0.0,
        "speed": float(speed),
        "phase_offset": 0.0,
        "pos": np.asarray(pos, dtype=np.float32).copy(),
        "true_pos": np.asarray(pos, dtype=np.float32).copy(),
        "vel": np.asarray(velocity, dtype=np.float32).copy(),
    }


def _configure_episode(envs, geometry, delay_steps, packet_loss_rate, eval_seed):
    num_agents = len(envs)
    observations = []
    for agent, env in enumerate(envs):
        cfg = env.cfg
        start = geometry["starts"][agent]
        goal = geometry["goals"][agent]
        cfg.start_override = tuple(float(value) for value in start)
        cfg.goal_override = tuple(float(value) for value in goal)
        cfg.corridor_centerline = [
            tuple(float(value) for value in start),
            tuple(float(value) for value in geometry["center"]),
            tuple(float(value) for value in goal),
        ]
        cfg.uav_speed = float(geometry["nominal_speeds"][agent])
        cfg.communication_delay_steps = int(delay_steps)
        cfg.packet_loss_rate = float(packet_loss_rate)
        cfg.custom_static_nfz = []
        cfg.custom_static_threats = []
        initial_velocity = geometry["directions"] * geometry["nominal_speeds"][:, None]
        cfg.custom_dyn_nfz = [
            _traffic_spec(
                geometry["starts"][other],
                geometry["goals"][other],
                geometry["starts"][other],
                initial_velocity[other],
                geometry["nominal_speeds"][other],
            )
            for other in range(num_agents)
            if other != agent
        ]
        cfg.custom_dyn_threats = []
        observation, _ = env.reset(seed=eval_seed + 1009 * (agent + 1))
        observations.append(observation)
    return observations


def _load_policies(checkpoint_dir, total_timesteps, seed, envs):
    config = _variant_config(total_timesteps, seed, "Full")
    dummy = CurriculumAirspaceEnv(EnvConfig(), base_seed=seed)
    trainer = PhasePPOTrainer(dummy, config)
    trainer.load(_checkpoint_path(checkpoint_dir, "Full", seed))
    policies = []
    for env in envs:
        runtime = PhasePolicyRuntime(
            trainer.agent,
            trainer.obs_rms,
            config.history_length,
            "cpu",
        )
        policies.append(
            PATHRSPolicy(
                env,
                runtime,
                use_memory=True,
                use_phase_heads=True,
                use_phase_control=True,
                use_hard_shield=True,
                use_aoi_margin=True,
            )
        )
    return policies


def _coordinated_action(
    policy,
    action,
    env,
    geometry,
    active_slots,
    observed_crossings,
    agent,
    step,
):
    start = time.perf_counter()
    direction = geometry["directions"][agent]
    remaining = float(
        np.dot(geometry["center"] - env.pos, direction)
    )
    if remaining <= 0.0:
        return action, (time.perf_counter() - start) * 1000.0, False

    rank = int(np.flatnonzero(geometry["slot_order"] == agent)[0])
    predecessor = int(geometry["slot_order"][rank - 1]) if rank > 0 else None
    predecessor_crossing = (
        float(observed_crossings[predecessor])
        if predecessor is not None
        else np.nan
    )
    if predecessor is not None and np.isfinite(predecessor_crossing):
        active_slots[agent] = max(
            float(active_slots[agent]),
            predecessor_crossing + float(geometry["required_gap_steps"]),
        )

    time_to_slot = float(active_slots[agent] - step)
    nominal_speed = float(geometry["nominal_speeds"][agent])
    desired_speed = (
        nominal_speed
        if time_to_slot <= 1.0
        else float(np.clip(remaining / time_to_slot, 0.0, nominal_speed))
    )
    if predecessor is not None and not np.isfinite(predecessor_crossing):
        hold_distance = 1800.0
        approach_horizon = 10.0
        if remaining <= 3000.0:
            hold_speed = max((remaining - hold_distance) / approach_horizon, 0.0)
            desired_speed = min(desired_speed, hold_speed)
    target_command = 2.0 * desired_speed / max(nominal_speed, 1e-6) - 1.0
    candidate = np.asarray(action, dtype=np.float32).copy()
    candidate[2] = min(float(candidate[2]), float(target_command))
    if candidate[2] >= float(action[2]) - 1e-6:
        return action, (time.perf_counter() - start) * 1000.0, False

    metrics = policy._lookahead_metrics(candidate)
    safe = bool(
        metrics["hard_robust_min_sep"] >= env.cfg.min_sep
        and metrics["hard_min_static_clearance"] >= env.cfg.obstacle_clearance
        and metrics["hard_min_boundary_clearance"] >= 800.0
    )
    selected = candidate if safe else np.asarray(action, dtype=np.float32)
    return selected, (time.perf_counter() - start) * 1000.0, safe


def _external_traffic(agent, geometry, positions, velocities):
    return [
        _traffic_spec(
            geometry["starts"][other],
            geometry["goals"][other],
            positions[other],
            velocities[other],
            geometry["nominal_speeds"][other],
        )
        for other in range(len(positions))
        if other != agent
    ]


def _run_multi_episode(
    envs,
    policies,
    mode,
    delay_steps,
    packet_loss_rate,
    eval_seed,
):
    num_agents = len(envs)
    geometry = _geometry(num_agents, eval_seed)
    observations = _configure_episode(
        envs, geometry, delay_steps, packet_loss_rate, eval_seed
    )
    completed = np.zeros(num_agents, dtype=bool)
    max_steps = private_value("multi_agent.max_steps", int)
    completion_steps = np.full(num_agents, max_steps, dtype=np.float32)
    crossing_steps = np.full(num_agents, np.nan, dtype=np.float32)
    route_lengths = np.zeros(num_agents, dtype=np.float64)
    local_failures = np.zeros(num_agents, dtype=bool)
    min_distance = np.inf
    collision = False
    replan_times = []
    coordination_times = []
    coordination_accepts = 0
    coordination_attempts = 0
    communication_ages = []
    packet_receipts = []
    active_slots = geometry["slots"].copy()
    observed_crossings = np.full(num_agents, np.nan, dtype=np.float32)
    coordination_history = []
    coordination_rng = np.random.default_rng(eval_seed + 89021)

    for step in range(max_steps):
        previous_positions = np.stack([env.pos.copy() for env in envs])
        actions = [None] * num_agents
        for agent, (env, policy) in enumerate(zip(envs, policies)):
            if completed[agent] or local_failures[agent]:
                continue
            started = time.perf_counter()
            action = np.asarray(policy.act(observations[agent]), dtype=np.float32)
            replan_times.append((time.perf_counter() - started) * 1000.0)
            if mode == "cooperative":
                coordination_attempts += 1
                action, overhead, accepted = _coordinated_action(
                    policy,
                    action,
                    env,
                    geometry,
                    active_slots,
                    observed_crossings,
                    agent,
                    step,
                )
                coordination_times.append(overhead)
                coordination_accepts += int(accepted)
            else:
                coordination_times.append(0.0)
            actions[agent] = action

        for agent, env in enumerate(envs):
            if actions[agent] is None:
                continue
            _, _, terminated, truncated, info = env.step(actions[agent])
            route_lengths[agent] += float(
                np.linalg.norm(env.pos - previous_positions[agent])
            )
            if bool(info.get("is_success", 0)):
                completed[agent] = True
                completion_steps[agent] = step + 1
            elif terminated or truncated:
                local_failures[agent] = True

        current_positions = np.stack([env.pos.copy() for env in envs])
        velocities = current_positions - previous_positions
        for first in range(num_agents):
            for second in range(first + 1, num_agents):
                distance = float(
                    np.linalg.norm(current_positions[first] - current_positions[second])
                )
                min_distance = min(min_distance, distance)
                if distance < private_value("multi_agent.collision_distance_m"):
                    collision = True

        for agent in range(num_agents):
            previous_progress = float(
                np.dot(
                    previous_positions[agent] - geometry["center"],
                    geometry["directions"][agent],
                )
            )
            current_progress = float(
                np.dot(
                    current_positions[agent] - geometry["center"],
                    geometry["directions"][agent],
                )
            )
            if (
                np.isnan(crossing_steps[agent])
                and previous_progress < 0.0 <= current_progress
            ):
                denominator = current_progress - previous_progress
                fraction = (
                    1.0
                    if denominator <= 1e-6
                    else float(np.clip(-previous_progress / denominator, 0.0, 1.0))
                )
                crossing_steps[agent] = step + fraction

        coordination_history.append((step + 1, crossing_steps.copy()))
        if mode == "cooperative" and coordination_rng.random() >= packet_loss_rate:
            target_step = step + 1 - int(delay_steps)
            eligible = [
                snapshot
                for snapshot_step, snapshot in coordination_history
                if snapshot_step <= target_step
            ]
            if eligible:
                delivered = eligible[-1]
                newly_observed = np.isfinite(delivered)
                observed_crossings[newly_observed] = delivered[newly_observed]

        if collision or np.any(local_failures) or np.all(completed):
            break

        for agent, env in enumerate(envs):
            observations[agent] = env.synchronize_external_traffic(
                _external_traffic(agent, geometry, current_positions, velocities)
            )
            communication_ages.append(float(env.communication_aoi_steps))
            packet_receipts.append(float(env.packet_received))

    crossed = bool(np.all(np.isfinite(crossing_steps)))
    if crossed:
        actual_order = np.argsort(crossing_steps, kind="stable")
        ordered = crossing_steps[actual_order]
        gaps = np.diff(ordered)
        order_ok = bool(np.array_equal(actual_order, geometry["slot_order"]))
        gap_ok = bool(
            len(gaps) == 0
            or np.all(gaps >= geometry["required_gap_steps"] - 1.0)
        )
        gap_tolerance_steps = private_value("multi_agent.gap_tolerance_steps")
        tolerant_gap_ok = bool(
            len(gaps) == 0
            or np.all(
                gaps >= geometry["required_gap_steps"] - gap_tolerance_steps
            )
        )
        absolute_slot_errors = np.abs(crossing_steps - active_slots)
        slot_tolerance_steps = private_value("multi_agent.slot_tolerance_steps")
        slot_ok = bool(np.all(absolute_slot_errors <= slot_tolerance_steps))
        procedure_compliance = int(order_ok and tolerant_gap_ok)
        slot_error = float(np.mean(absolute_slot_errors))
        maximum_slot_error = float(np.max(absolute_slot_errors))
        minimum_crossing_gap = float(np.min(gaps)) if len(gaps) else np.inf
    else:
        order_ok = False
        gap_ok = False
        tolerant_gap_ok = False
        slot_ok = False
        procedure_compliance = 0
        slot_error = np.nan
        maximum_slot_error = np.nan
        minimum_crossing_gap = np.nan

    success = bool(np.all(completed) and not collision and not np.any(local_failures))
    return {
        "is_success": int(success),
        "is_collision": int(collision),
        "separation_violation": int(
            min_distance < private_value("multi_agent.minimum_separation_m")
        ),
        "procedure_compliance": procedure_compliance,
        "slot_error_steps": slot_error,
        "minimum_separation_m": float(min_distance),
        "makespan_steps": int(step + 1),
        "mean_completion_steps": float(np.mean(completion_steps)),
        "agent_success_rate": float(np.mean(completed)),
        "route_length_km_per_agent": float(np.mean(route_lengths) / 1000.0),
        "mean_replan_ms_per_agent": float(np.mean(replan_times)),
        "p95_replan_ms_per_agent": float(np.percentile(replan_times, 95)),
        "coordination_overhead_ms_per_agent": float(np.mean(coordination_times)),
        "coordination_acceptance_rate": float(
            coordination_accepts / max(coordination_attempts, 1)
        ),
        "mean_aoi_steps": float(np.mean(communication_ages)) if communication_ages else 0.0,
        "packet_delivery_rate": float(np.mean(packet_receipts)) if packet_receipts else 1.0,
        "required_gap_steps": int(geometry["required_gap_steps"]),
        "gap_tolerance_steps": private_value("multi_agent.gap_tolerance_steps"),
        "slot_tolerance_steps": private_value("multi_agent.slot_tolerance_steps"),
        "maximum_slot_error_steps": maximum_slot_error,
        "minimum_crossing_gap_steps": minimum_crossing_gap,
        "crossing_order_compliance": int(order_ok),
        "strict_gap_compliance": int(gap_ok),
        "gap_tolerance_compliance": int(tolerant_gap_ok),
        "slot_tolerance_compliance": int(slot_ok),
        "crossed_aircraft": int(np.isfinite(crossing_steps).sum()),
        "local_failure_count": int(local_failures.sum()),
    }


def _evaluation_job(payload):
    _configure_worker()
    num_agents = int(payload["num_agents"])
    envs = []
    for agent in range(num_agents):
        cfg = EnvConfig(
            scenario_name=f"multi_agent_crossing_{num_agents}",
            max_steps=private_value("multi_agent.max_steps", int),
            min_speed_scale=0.0,
            num_static_nfz=0,
            num_static_threats=0,
            num_dyn_nfz=num_agents - 1,
            num_dyn_threats=0,
            # Keep the checkpoint's 37-D observation; the shield still sees all traffic.
            dynamic_context_objects=3,
        )
        # A non-empty placeholder list selects the deterministic custom-layout path.
        cfg.custom_dyn_nfz = [
            _traffic_spec((3000.0, 10000.0), (17000.0, 10000.0),
                          (3000.0, 10000.0), (100.0, 0.0), 100.0)
            for _ in range(num_agents - 1)
        ]
        envs.append(ExternalTrafficAirspaceEnv(cfg, use_pbrs=True, use_fluid=True))
    policies = _load_policies(
        payload["checkpoint_dir"],
        payload["total_timesteps"],
        payload["seed"],
        envs,
    )

    rows = []
    started = time.perf_counter()
    episode_start = int(payload["episode_start"])
    for local_episode in range(int(payload["episodes"])):
        episode = episode_start + local_episode
        eval_seed = _eval_seed(
            payload["num_agents"], payload["eval_cohort"], episode
        )
        result = _run_multi_episode(
            envs,
            policies,
            payload["mode"],
            payload["delay_steps"],
            payload["packet_loss_rate"],
            eval_seed,
        )
        result.update(
            {
                "mode": payload["mode"],
                "num_agents": num_agents,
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
        _slug(payload["mode"]),
        _slug(payload["condition"]),
        (
            f"agents{payload['num_agents']}_seed{payload['seed']}_"
            f"cohort{payload['eval_cohort']}_episodes{first}_{last}.csv"
        ),
    )


def _expected_cell_seeds(payload):
    start = int(payload["episode_start"])
    return {
        _eval_seed(payload["num_agents"], payload["eval_cohort"], episode)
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
        and frame["mode"].eq(payload["mode"]).all()
        and frame["communication_condition"].eq(payload["condition"]).all()
        and frame["num_agents"].eq(int(payload["num_agents"])).all()
        and frame["train_seed"].eq(int(payload["seed"])).all()
    )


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
    return pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)


def _metric_summary(frame, columns):
    return (
        frame.groupby(columns, dropna=False)[list(METRICS)]
        .mean()
        .reset_index()
        .sort_values(columns)
    )


def _paired_results(frame):
    identity = ["num_agents", "train_seed", "eval_cohort", "eval_seed"]
    paired_metrics = METRICS[:11]
    rows = []
    for condition, subset in frame.groupby("communication_condition"):
        baseline = subset[subset["mode"].eq("independent")][
            identity + list(paired_metrics)
        ].rename(columns={metric: f"independent_{metric}" for metric in paired_metrics})
        cooperative = subset[subset["mode"].eq("cooperative")][
            identity + list(paired_metrics)
        ]
        paired = cooperative.merge(
            baseline, on=identity, how="inner", validate="one_to_one"
        )
        paired.insert(0, "communication_condition", condition)
        for metric in paired_metrics:
            paired[f"cooperative_minus_independent_{metric}"] = (
                paired[metric] - paired[f"independent_{metric}"]
            )
        rows.append(paired)
    return pd.concat(rows, ignore_index=True)


def _paired_effect_summary(paired):
    if paired.empty:
        return pd.DataFrame()
    metric_specs = (
        ("is_success", 100.0, "percentage_points", "higher"),
        ("is_collision", 100.0, "percentage_points", "lower"),
        ("separation_violation", 100.0, "percentage_points", "lower"),
        ("procedure_compliance", 100.0, "percentage_points", "higher"),
        ("slot_error_steps", 1.0, "steps", "lower"),
        ("minimum_separation_m", 1.0, "m", "higher"),
        ("makespan_steps", 1.0, "steps", "lower"),
        ("route_length_km_per_agent", 1.0, "km", "lower"),
        ("mean_replan_ms_per_agent", 1.0, "ms", "lower"),
    )
    rows = []
    for (condition, num_agents), subset in paired.groupby(
        ["communication_condition", "num_agents"]
    ):
        for metric, scale, unit, preferred_direction in metric_specs:
            cooperative = pd.to_numeric(subset[metric], errors="coerce")
            independent = pd.to_numeric(
                subset[f"independent_{metric}"], errors="coerce"
            )
            valid = cooperative.notna() & independent.notna()
            if not valid.any():
                continue
            differences = (
                cooperative.loc[valid].to_numpy()
                - independent.loc[valid].to_numpy()
            ) * scale
            material = f"{condition}|{num_agents}|{metric}".encode("utf-8")
            rng = np.random.default_rng(
                int.from_bytes(hashlib.sha256(material).digest()[:8], "little")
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
            half_width = (
                2.7764451051977987
                * float(cohort_means.std(ddof=1))
                / np.sqrt(len(cohort_means))
                if len(cohort_means) >= 2
                else np.nan
            )
            rows.append(
                {
                    "communication_condition": condition,
                    "num_agents": int(num_agents),
                    "metric": metric,
                    "unit": unit,
                    "preferred_direction": preferred_direction,
                    "paired_episode_count": len(differences),
                    "independent_mean": float(independent.loc[valid].mean() * scale),
                    "cooperative_mean": float(cooperative.loc[valid].mean() * scale),
                    "cooperative_minus_independent_mean": float(differences.mean()),
                    "episode_bootstrap_95_low": float(episode_low),
                    "episode_bootstrap_95_high": float(episode_high),
                    "cohort_count": len(cohort_means),
                    "cohort_t_95_low": cohort_mean - half_width,
                    "cohort_t_95_high": cohort_mean + half_width,
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["communication_condition", "num_agents", "metric"]
    )


def _write_outputs(outdir, expected_rows):
    frame = _collect_cells(outdir)
    if frame.empty:
        return frame
    frame = frame.sort_values(
        ["mode", "communication_condition", "num_agents", "eval_cohort", "episode"]
    ).reset_index(drop=True)
    _atomic_csv(frame, os.path.join(outdir, "multi_agent_results.csv"))
    _atomic_csv(
        _metric_summary(
            frame, ["mode", "communication_condition", "num_agents"]
        ),
        os.path.join(outdir, "multi_agent_summary.csv"),
    )
    _atomic_csv(
        _metric_summary(frame, ["mode", "num_agents"]),
        os.path.join(outdir, "multi_agent_summary_by_scale.csv"),
    )
    paired = _paired_results(frame)
    _atomic_csv(paired, os.path.join(outdir, "paired_mode_differences.csv"))
    if len(frame) == expected_rows and not paired.empty:
        _atomic_csv(
            _paired_effect_summary(paired),
            os.path.join(outdir, "paired_effect_summary.csv"),
        )

    mismatch_count = 0
    for (condition, num_agents), subset in frame.groupby(
        ["communication_condition", "num_agents"]
    ):
        independent = set(
            subset.loc[subset["mode"].eq("independent"), "eval_seed"].astype(int)
        )
        cooperative = set(
            subset.loc[subset["mode"].eq("cooperative"), "eval_seed"].astype(int)
        )
        mismatch_count += len(independent.symmetric_difference(cooperative))
    critical = [
        "is_success",
        "is_collision",
        "separation_violation",
        "procedure_compliance",
        "minimum_separation_m",
        "makespan_steps",
    ]
    quality = {
        "rows": len(frame),
        "expected_rows": expected_rows,
        "is_complete": len(frame) == expected_rows,
        "duplicate_mode_condition_scale_seed_rows": int(
            frame.duplicated(
                ["mode", "communication_condition", "num_agents", "eval_seed"]
            ).sum()
        ),
        "paired_mode_seed_symmetric_difference_count": mismatch_count,
        "missing_critical_values": int(frame[critical].isna().sum().sum()),
        "rows_per_cell": {
            "|".join(str(value) for value in key): int(count)
            for key, count in frame.groupby(
                ["mode", "communication_condition", "num_agents"]
            ).size().to_dict().items()
        },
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
    parser.add_argument("--agent-counts", default="2,4,6")
    parser.add_argument("--conditions", default=",".join(item[0] for item in CONDITIONS))
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--eval-chunk-size", type=int, default=5)
    parser.add_argument("--eval-workers", type=int, default=8)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument(
        "--checkpoint-dir",
        default=os.path.join(main_dir, "checkpoints"),
    )
    parser.add_argument(
        "--outdir",
        default=os.path.join(
            project_root, "3.Results", "multi_agent_formal"
        ),
    )
    args = parser.parse_args()

    seeds = [int(value) for value in _parse_csv(args.seeds)]
    cohorts = [int(value) for value in _parse_csv(args.eval_cohorts)]
    agent_counts = [int(value) for value in _parse_csv(args.agent_counts)]
    condition_names = _parse_csv(args.conditions)
    modes = _parse_csv(args.modes)
    if len(seeds) != len(cohorts):
        raise ValueError("--seeds and --eval-cohorts must have the same length")
    if any(value not in (2, 4, 6) for value in agent_counts):
        raise ValueError("--agent-counts supports 2, 4, and 6 aircraft")
    condition_map = {name: (delay, loss) for name, delay, loss in CONDITIONS}
    unknown_conditions = sorted(set(condition_names) - set(condition_map))
    unknown_modes = sorted(set(modes) - set(MODES))
    if unknown_conditions:
        raise ValueError(f"Unknown communication conditions: {unknown_conditions}")
    if unknown_modes:
        raise ValueError(f"Unknown modes: {unknown_modes}")

    outdir = os.path.abspath(args.outdir)
    os.makedirs(outdir, exist_ok=True)
    checkpoint_dir = os.path.abspath(args.checkpoint_dir)
    fingerprint = _source_fingerprint()
    expected_rows = (
        len(modes)
        * len(condition_names)
        * len(agent_counts)
        * len(seeds)
        * args.episodes
    )
    _atomic_json(
        {
            "generator_revision": GENERATOR_REVISION,
            "multi_generator_revision": MULTI_GENERATOR_REVISION,
            "source_fingerprint": fingerprint,
            "train_timesteps": args.train_timesteps,
            "seeds": seeds,
            "eval_cohorts": cohorts,
            "agent_counts": agent_counts,
            "conditions": condition_names,
            "modes": modes,
            "episodes_per_train_seed": args.episodes,
            "episodes_per_mode_condition_scale": len(seeds) * args.episodes,
            "eval_seed_formula": (
                "6000000 + eval_cohort*10000 + num_agents*1000 + episode"
            ),
            "max_steps": private_value("multi_agent.max_steps", int),
            "minimum_separation_m": private_value(
                "multi_agent.minimum_separation_m"
            ),
            "collision_distance_m": private_value(
                "multi_agent.collision_distance_m"
            ),
            "required_gap_factor": private_value(
                "multi_agent.required_gap_factor"
            ),
            "gap_tolerance_steps": private_value(
                "multi_agent.gap_tolerance_steps"
            ),
            "slot_tolerance_steps": private_value(
                "multi_agent.slot_tolerance_steps"
            ),
            "cooperation": (
                "distributed PATH-RS with rolling predecessor crossing slots; "
                "coordination may limit speed only and retains the PATH-RS shield"
            ),
        },
        os.path.join(outdir, "run_manifest.json"),
    )

    sleep_guard = _prevent_windows_sleep()
    try:
        if not args.summarize_only:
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
            for mode in modes:
                for condition in condition_names:
                    delay_steps, packet_loss_rate = condition_map[condition]
                    for num_agents in agent_counts:
                        for seed, cohort in zip(seeds, cohorts):
                            for episode_start in range(0, args.episodes, chunk_size):
                                jobs.append(
                                    {
                                        "mode": mode,
                                        "condition": condition,
                                        "delay_steps": delay_steps,
                                        "packet_loss_rate": packet_loss_rate,
                                        "num_agents": num_agents,
                                        "seed": seed,
                                        "eval_cohort": cohort,
                                        "episode_start": episode_start,
                                        "episodes": min(
                                            chunk_size, args.episodes - episode_start
                                        ),
                                        "total_timesteps": args.train_timesteps,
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
                f"Evaluating {len(pending)} pending multi-aircraft cells "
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
                            pd.DataFrame(result["rows"]),
                            _cell_path(outdir, result),
                        )
                        if index % 5 == 0 or index == len(pending):
                            _write_outputs(outdir, expected_rows)
                        print(
                            f"[eval {index}/{len(pending)}] mode={result['mode']} "
                            f"condition={result['condition']} "
                            f"agents={result['num_agents']} seed={result['seed']} "
                            f"seconds={result['seconds']:.1f}",
                            flush=True,
                        )

        frame = _write_outputs(outdir, expected_rows)
        print(f"Collected {len(frame)} of {expected_rows} expected rows.", flush=True)
    finally:
        _restore_windows_sleep(sleep_guard)


if __name__ == "__main__":
    main()
