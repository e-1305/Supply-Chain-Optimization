"""Run with: python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from inventory_models import InventoryParameters
from simulation import SimulationConfig, build_policy_for_service_level, simulate_policy

PARAMS = InventoryParameters(
    demand_mean=19.4, demand_std=0.81, lead_time=7,
    holding_cost=1.5, ordering_cost=50, stockout_cost=10, service_level=0.95,
)
POLICY = build_policy_for_service_level(PARAMS, 0.95)


class SimulationTest(unittest.TestCase):
    def test_holding_cost_is_charged_per_year(self):
        r = simulate_policy(PARAMS, POLICY, SimulationConfig(n_scenarios=20))
        self.assertAlmostEqual(r.average_holding_cost, r.average_inventory * 1.5 / 365, places=6)

    def test_n_scenarios_changes_the_estimate(self):
        one = simulate_policy(PARAMS, POLICY, SimulationConfig(n_scenarios=1))
        many = simulate_policy(PARAMS, POLICY, SimulationConfig(n_scenarios=50))
        self.assertNotEqual(one.average_total_cost, many.average_total_cost)

    def test_same_seed_gives_the_same_result(self):
        cfg = SimulationConfig(n_scenarios=10)
        self.assertEqual(simulate_policy(PARAMS, POLICY, cfg), simulate_policy(PARAMS, POLICY, cfg))


if __name__ == "__main__":
    unittest.main()
