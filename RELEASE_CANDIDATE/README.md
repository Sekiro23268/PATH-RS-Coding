# PATH-RS Code Structure

The `2.Experiment` directory contains the PATH-RS implementation and experiment workflows.

- `config.py`, `environment.py`, and `scenarios.py` define the PATH-RS configuration, airspace environment, and evaluation scenarios.
- `pathrs.py` implements phase-conditioned reference generation, recurrent policy integration, candidate construction, safety screening, and action ranking.
- `shield_primitives.py`, `strategic.py`, and `baselines.py` provide shielding, route-planning, and baseline-control components.
- `networks.py` and `phase_ppo.py` implement the recurrent phase-conditioned actor-critic model and its training runtime.
- `feedforward_networks.py`, `ppo.py`, and `td3.py` contain the feedforward learning baselines.
- `experiment_suite.py` and `curriculum.py` provide shared training and evaluation utilities.
- `run_main.py`, `run_ablation.py`, `run_structural_ablation.py`, `run_communication.py`, and `run_multi_agent.py` are the main experiment entry points.
- `build_ablation.py` and `analyze_cohort_intervals.py` aggregate experiment outputs and compute cohort-level statistics.
- `tests/test_consistency_contracts.py` checks the principal method-consistency contracts.

`requirements.txt` lists the Python dependencies, and `pathrs_config.template.json` defines the configuration schema.
