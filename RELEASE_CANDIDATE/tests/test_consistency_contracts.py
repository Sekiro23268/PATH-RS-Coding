from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


EXPERIMENT = Path(__file__).resolve().parents[1] / "2.Experiment"
sys.path.insert(0, str(EXPERIMENT))

import experiment_suite
import pathrs
import train_ablations


class ConsistencyContractTests(unittest.TestCase):
    def test_safe_candidates_share_one_ranking_path(self):
        source = inspect.getsource(pathrs.PATHRSPolicy._robust_shield)
        self.assertNotIn("learned_safe", source)
        self.assertNotIn("route_safe", source)
        self.assertNotIn("fast_safe", source)
        self.assertIn("selected = min", source)
        self.assertIn('private_value("shield.rank_weight")', source)

    def test_shared_policy_changes_the_actor_head_only(self):
        base = SimpleNamespace(
            history_length=7,
            shared_policy_head=False,
            use_phase_context=True,
            phase_aware_control=True,
        )
        with patch.object(
            train_ablations, "train_configs", return_value=base
        ):
            config = train_ablations._variant_config(
                1, 1, train_ablations.SHARED_POLICY
            )
        self.assertTrue(config.shared_policy_head)
        self.assertTrue(config.use_phase_context)
        self.assertTrue(config.phase_aware_control)
        self.assertEqual(config.history_length, 7)

    def test_complete_procedure_compliance_is_a_conjunction(self):
        config = SimpleNamespace(
            corridor_centerline=[(0.0, 0.0), (1.0, 1.0)],
            terminal_entry_gate=(1.0, 1.0, 1.0),
            terminal_target_step=10,
            procedure_corridor_limit_m=5.0,
        )
        env = SimpleNamespace(cfg=config)
        compliant = {"gate_compliant": 1.0, "on_time_arrival": 1.0}
        self.assertEqual(
            experiment_suite._episode_procedure_compliance(
                env, 4.0, compliant
            ),
            1.0,
        )
        for deviation, gate, slot in (
            (6.0, 1.0, 1.0),
            (4.0, 0.0, 1.0),
            (4.0, 1.0, 0.0),
        ):
            result = experiment_suite._episode_procedure_compliance(
                env,
                deviation,
                {"gate_compliant": gate, "on_time_arrival": slot},
            )
            self.assertEqual(result, 0.0)


if __name__ == "__main__":
    unittest.main()
