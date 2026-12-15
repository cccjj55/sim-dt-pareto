import unittest

import mujoco
import numpy as np

from bench.accuracy import CART_POLE_XML, DT_REF, DT_SWEEP, rollout


class Sampling(unittest.TestCase):
    def test_same_grid_with_initial_and_final_state(self):
        model = mujoco.MjModel.from_xml_string(CART_POLE_XML)
        for dt in (DT_REF, *DT_SWEEP):
            model.opt.timestep = dt
            grid, states, steps = rollout(mujoco, model, 0.5, 0.01)
            np.testing.assert_allclose(grid, np.linspace(0, .5, 51), atol=1e-12, rtol=0)
            np.testing.assert_array_equal(states[0], np.zeros(4))
            self.assertEqual(states.shape, (51, 4))
            self.assertEqual(steps, round(.5 / dt))
            self.assertTrue(np.isfinite(states).all())

    def test_reject_partial_intervals_and_invalid_stride(self):
        model = mujoco.MjModel.from_xml_string(CART_POLE_XML)
        for duration, sample in [(.055, .01), (.1, .005), (.1, .001), (1., 0.), (0., .01)]:
            with self.assertRaises(ValueError):
                rollout(mujoco, model, duration, sample)
