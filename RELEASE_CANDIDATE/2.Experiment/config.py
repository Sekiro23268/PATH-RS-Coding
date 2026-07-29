from dataclasses import dataclass, field

try:
    from .base_config import EnvConfig as BaseEnvConfig, TrainConfig as BaseTrainConfig
    from .parameters import private_value
except ImportError:
    from base_config import EnvConfig as BaseEnvConfig, TrainConfig as BaseTrainConfig
    from parameters import private_value


PHASE_NAMES = ("generic", "corridor", "pre_gate", "post_gate")


@dataclass
class EnvConfig(BaseEnvConfig):
    min_speed_scale: float = field(
        default_factory=lambda: private_value("env.min_speed_scale")
    )
    gate_capture_distance: float = field(
        default_factory=lambda: private_value("env.gate_capture_distance")
    )
    communication_delay_steps: int = 0
    packet_loss_rate: float = 0.0
    dynamic_update_interval: int = 1
    max_aoi_steps: int = field(
        default_factory=lambda: private_value("env.max_aoi_steps", int)
    )
    sensor_error_bound: float = field(
        default_factory=lambda: private_value("env.sensor_error_bound")
    )
    relative_speed_bound: float = field(
        default_factory=lambda: private_value("env.relative_speed_bound")
    )
    aoi_velocity_error_bound: float = field(
        default_factory=lambda: private_value("env.aoi_velocity_error_bound")
    )
    max_aoi_uncertainty: float = field(
        default_factory=lambda: private_value("env.max_aoi_uncertainty")
    )
    emergency_trigger_factor: float = field(
        default_factory=lambda: private_value("env.emergency_trigger_factor")
    )
    emergency_release_factor: float = field(
        default_factory=lambda: private_value("env.emergency_release_factor")
    )
    emergency_release_steps: int = field(
        default_factory=lambda: private_value("env.emergency_release_steps", int)
    )
    hard_safety_horizon_steps: int = field(
        default_factory=lambda: private_value("env.hard_safety_horizon_steps", int)
    )
    hard_dynamic_horizon_steps: int = field(
        default_factory=lambda: private_value("env.hard_dynamic_horizon_steps", int)
    )
    corridor_hard_dynamic_horizon_steps: int = field(
        default_factory=lambda: private_value(
            "env.corridor_hard_dynamic_horizon_steps", int
        )
    )
    terminal_hard_dynamic_horizon_steps: int = field(
        default_factory=lambda: private_value(
            "env.terminal_hard_dynamic_horizon_steps", int
        )
    )
    shield_min_sep_factor: float = field(
        default_factory=lambda: private_value("env.shield_min_sep_factor")
    )
    context_history_length: int = field(
        default_factory=lambda: private_value("env.context_history_length", int)
    )
    dynamic_context_objects: int = field(
        default_factory=lambda: private_value("env.dynamic_context_objects", int)
    )
    procedure_reward_scale: float = field(
        default_factory=lambda: private_value("env.procedure_reward_scale")
    )
    corridor_shaping_weight: float = field(
        default_factory=lambda: private_value("env.corridor_shaping_weight")
    )
    gate_shaping_weight: float = field(
        default_factory=lambda: private_value("env.gate_shaping_weight")
    )
    procedure_reward_clip: float = field(
        default_factory=lambda: private_value("env.procedure_reward_clip")
    )
    residual_yaw_scale: float = field(
        default_factory=lambda: private_value("env.residual_yaw_scale")
    )
    residual_vertical_scale: float = field(
        default_factory=lambda: private_value("env.residual_vertical_scale")
    )
    residual_speed_scale: float = field(
        default_factory=lambda: private_value("env.residual_speed_scale")
    )
    procedure_corridor_limit_m: float = field(
        default_factory=lambda: private_value("env.procedure_corridor_limit_m")
    )


@dataclass
class TrainConfig(BaseTrainConfig):
    history_length: int = field(
        default_factory=lambda: private_value("train.history_length", int)
    )
    recurrent_hidden_size: int = field(
        default_factory=lambda: private_value("train.recurrent_hidden_size", int)
    )
    phase_count: int = 4
    switch_loss_coef: float = field(
        default_factory=lambda: private_value("train.switch_loss_coef")
    )
    residual_yaw_scale: float = field(
        default_factory=lambda: private_value("train.residual_yaw_scale")
    )
    residual_vertical_scale: float = field(
        default_factory=lambda: private_value("train.residual_vertical_scale")
    )
    residual_speed_scale: float = field(
        default_factory=lambda: private_value("train.residual_speed_scale")
    )
    shared_policy_head: bool = False
    use_phase_context: bool = True
    phase_aware_control: bool = True
