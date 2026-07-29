from dataclasses import dataclass, field
import numpy as np

try:
    from .parameters import private_value
except ImportError:
    from parameters import private_value

@dataclass
class EnvConfig:
    scenario_name: str = "default"
    map_size: float = 20000.0
    dt: float = 1.0
    uav_speed: float = 100.0
    max_yaw_rate: float = np.pi / 4
    max_vz: float = 15.0
    max_steps: int = 400
    safe_radius: float = 3000.0
    start_goal_min_dist: float = 14000.0
    num_static_nfz: int = 4
    num_static_threats: int = 2
    num_dyn_nfz: int = 1
    num_dyn_threats: int = 1
    static_nfz_radius_min: float = 1500.0
    static_nfz_radius_max: float = 2200.0
    static_threat_radius_min: float = 2500.0
    static_threat_radius_max: float = 3200.0
    dyn_nfz_radius_min: float = 1200.0
    dyn_nfz_radius_max: float = 1800.0
    dyn_threat_radius_min: float = 2500.0
    dyn_threat_radius_max: float = 3200.0
    dyn_nfz_speed_min: float = 40.0
    dyn_nfz_speed_max: float = 80.0
    dyn_threat_speed_min: float = 50.0
    dyn_threat_speed_max: float = 90.0
    dyn_path_u_min: float = 0.15
    dyn_path_u_max: float = 0.85
    dyn_sweep_min: float = 5000.0
    dyn_sweep_max: float = 8000.0
    obstacle_clearance: float = 1500.0
    prediction_noise_std: float = 0.0
    risk_distance_scale: float = 1000.0
    risk_sigma_scale: float = 1.0
    route_grid_size: int = 40
    shield_feasibility_margin: float = 0.65
    layout_mode: str = "random"
    start_override: tuple[float, float] | None = None
    goal_override: tuple[float, float] | None = None
    custom_static_nfz: list[tuple[float, float, float]] = field(default_factory=list)
    custom_static_threats: list[tuple[float, float, float]] = field(default_factory=list)
    custom_dyn_nfz: list[dict] = field(default_factory=list)
    custom_dyn_threats: list[dict] = field(default_factory=list)
    corridor_centerline: list[tuple[float, float]] = field(default_factory=list)
    terminal_zone: tuple[float, float, float] | None = None
    terminal_entry_gate: tuple[float, float, float] | None = None
    terminal_target_step: int | None = None
    terminal_tolerance_steps: int = 20
    coeff_step: float = -0.05
    coeff_forward: float = 0.5
    coeff_backward: float = -2.0
    coeff_dir: float = 0.05
    coeff_curve: float = -0.08
    coeff_height: float = -0.05
    coeff_threat: float = -10.0
    coeff_collision: float = -150.0
    coeff_goal: float = 150.0
    pbrs_scale: float = 10.0
    gamma: float = 0.99
    goal_tolerance: float = 500.0
    min_sep: float = 1000.0
    risk_threshold: float = 0.15

@dataclass
class TrainConfig:
    total_timesteps: int = 100000
    num_steps: int = field(
        default_factory=lambda: private_value("train.num_steps", int)
    )
    num_epochs: int = field(
        default_factory=lambda: private_value("train.num_epochs", int)
    )
    minibatch_size: int = field(
        default_factory=lambda: private_value("train.minibatch_size", int)
    )
    batch_size: int = field(
        default_factory=lambda: private_value("train.batch_size", int)
    )
    gamma: float = field(
        default_factory=lambda: private_value("train.gamma")
    )
    gae_lambda: float = field(
        default_factory=lambda: private_value("train.gae_lambda")
    )
    clip_coef: float = field(
        default_factory=lambda: private_value("train.clip_coef")
    )
    ent_coef: float = field(
        default_factory=lambda: private_value("train.ent_coef")
    )
    vf_coef: float = field(
        default_factory=lambda: private_value("train.vf_coef")
    )
    max_grad_norm: float = field(
        default_factory=lambda: private_value("train.max_grad_norm")
    )
    lr: float = field(
        default_factory=lambda: private_value("train.learning_rate")
    )
    seed: int = 1
    hidden_size: int = field(
        default_factory=lambda: private_value("train.hidden_size", int)
    )
    device: str = 'cpu'
    learning_starts: int = field(
        default_factory=lambda: private_value("train.learning_starts", int)
    )
    policy_noise: float = field(
        default_factory=lambda: private_value("train.policy_noise")
    )
    noise_clip: float = field(
        default_factory=lambda: private_value("train.noise_clip")
    )
    expl_noise: float = field(
        default_factory=lambda: private_value("train.exploration_noise")
    )
    policy_freq: int = field(
        default_factory=lambda: private_value("train.policy_frequency", int)
    )
    tau: float = field(
        default_factory=lambda: private_value("train.tau")
    )
