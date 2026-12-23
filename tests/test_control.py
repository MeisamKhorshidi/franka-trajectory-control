import unittest

import numpy as np

from control import CONTROLLERS, KP, KD, commanded_torque, configure_torque_actuators, metrics, simulate
from scene import build_model, load_fixture, validate_reference
from trajectory import DT, V_MAX, A_MAX, make_trajectory, quintic


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.paths, _, _ = load_fixture()

    def test_blend_endpoints(self):
        s, ds, dds = quintic(np.array([0., 1.]))
        np.testing.assert_array_equal(s, [0., 1.])
        np.testing.assert_array_equal(ds, [0., 0.])
        np.testing.assert_array_equal(dds, [0., 0.])

    def test_waypoints_and_limits(self):
        for path in self.paths.values():
            ref = make_trajectory(path)
            np.testing.assert_array_equal(ref.q[ref.waypoint_indices], path)
            np.testing.assert_array_equal(ref.dq[ref.waypoint_indices], 0)
            np.testing.assert_array_equal(ref.ddq[ref.waypoint_indices], 0)
            np.testing.assert_allclose(np.diff(ref.t), DT, rtol=0, atol=1e-12)
            self.assertTrue(np.all(np.abs(ref.dq) <= V_MAX + 1e-10))
            self.assertTrue(np.all(np.abs(ref.ddq) <= A_MAX + 1e-10))

    def test_original_reference_duration(self):
        ref = make_trajectory(self.paths["shortcut"])
        self.assertAlmostEqual(ref.t[-1], 4.972)
        self.assertEqual(len(ref.t), 2487)

    def test_stationary_hold(self):
        ref = make_trajectory(self.paths["shortcut"])
        held = ref.with_hold(3.0, DT)
        self.assertEqual(len(held.t), len(ref.t) + 1500)
        np.testing.assert_array_equal(held.q[-1500:], np.repeat(ref.q[-1:], 1500, axis=0))
        np.testing.assert_array_equal(held.dq[-1500:], 0)
        np.testing.assert_array_equal(held.ddq[-1500:], 0)
        np.testing.assert_allclose(np.diff(held.t), DT, rtol=0, atol=1e-12)

    def test_invalid_inputs(self):
        for bad in (np.zeros((2, 7)), np.zeros((2, 6)), np.full((2, 7), np.nan)):
            with self.assertRaises(ValueError):
                make_trajectory(bad)
        for dt in (0, np.nan, -1):
            with self.assertRaises(ValueError):
                make_trajectory(self.paths["shortcut"], dt=dt)


class TorqueTests(unittest.TestCase):
    def test_components(self):
        M = 2*np.eye(7)
        q = dq = np.zeros(7)
        qd = np.full(7, 0.01)
        dqd = np.full(7, 0.02)
        ddqd = np.ones(7)
        bias = np.ones(7)*3
        limits = np.tile([-100, 100], (7, 1))
        pd = KP*qd + KD*dqd
        for mode, expected in zip(CONTROLLERS, (pd, pd+bias, pd+bias+2)):
            raw, tau = commanded_torque(M, bias, q, dq, qd, dqd, ddqd, limits, mode)
            np.testing.assert_allclose(raw, expected)
            np.testing.assert_allclose(tau, expected)

    def test_clipping(self):
        z = np.zeros(7)
        limits = np.tile([-2., 3.], (7, 1))
        raw, tau = commanded_torque(np.eye(7), z, z, z, np.array([1,-1,1,-1,1,-1,1]),
                                    z, z, limits, "pd")
        self.assertTrue(np.all(np.abs(raw) > 3))
        np.testing.assert_array_equal(tau, [3,-2,3,-2,3,-2,3])

    def test_failure_metrics(self):
        paths, _, _ = load_fixture()
        ref = make_trajectory(paths["shortcut"])
        log = {key: np.empty(0) for key in ("t", "q", "ee", "ee_ref", "raw_tau", "tau")}
        row = metrics(log, ref, "contact", 0, len(ref.t))
        self.assertFalse(row["completed"])
        self.assertIsNone(row["ee_rmse_mm"])


class DynamicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths, center, radius = load_fixture()
        cls.model = build_model(center, radius)
        cls.limits = configure_torque_actuators(cls.model)

    def test_reference_validation(self):
        for path in self.paths.values():
            ref = make_trajectory(path)
            spatial, temporal = validate_reference(self.model, path, ref)
            self.assertGreater(spatial, 0)
            self.assertEqual(temporal, len(ref.t))

    def test_feedforward_tracking(self):
        motion = make_trajectory(self.paths["shortcut"])
        ref = motion.with_hold(3.0, DT)
        log, failure, steps = simulate(self.model, ref, self.limits, "pd_bias_ff")
        self.assertEqual(failure, "")
        self.assertEqual(steps, len(ref.t)-1)
        np.testing.assert_allclose(log["t"], ref.t, atol=1e-8, rtol=0)
        self.assertTrue(np.all(log["tau"] >= self.limits[:, 0]))
        self.assertTrue(np.all(log["tau"] <= self.limits[:, 1]))
        row = metrics(log, ref, failure, steps, len(motion.t))
        self.assertTrue(row["completed"])
        self.assertLess(row["ee_rmse_mm"], 3.0)


if __name__ == "__main__":
    unittest.main()
