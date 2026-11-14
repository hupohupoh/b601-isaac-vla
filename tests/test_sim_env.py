import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from b601_vla.sim_env import B601MuJoCoEnv

class SimulationTests(unittest.TestCase):
    def test_box_in_plate_without_any_grasp_is_not_task_success(self):
        env=B601MuJoCoEnv(render=False)
        env.reset(seed=0)
        base=env.data.geom('plate_base').xpos
        env.data.qpos[env.box_adr:env.box_adr+3]=[base[0],base[1],base[2]+env.model.geom('plate_base').size[1]+env.model.geom('purple_box_geom').size[2]]
        env.max_z=.2  # Even a prior bounce above the lift threshold is insufficient.
        for _ in range(90):env.step(env.initial_state)
        self.assertFalse(env.check_success())
        env.close()

    def test_control_clock_and_invalid_action(self):
        env = B601MuJoCoEnv(render=False)
        env.reset(seed=0)
        for _ in range(30): env.step(env.initial_state)
        self.assertAlmostEqual(env.data.time, 1.0, places=3)
        with self.assertRaises(ValueError): env.step(np.full(7,np.nan))
        self.assertFalse(env.check_success())
        env.close()

    def test_seed_reset_is_reproducible_and_measured_state_is_seven_dimensional(self):
        env = B601MuJoCoEnv(render=False, jitter=.005)
        a,_=env.reset(seed=12);pos=env.data.xpos[env.box_id].copy()
        env.reset(seed=12)
        np.testing.assert_allclose(pos,env.data.xpos[env.box_id])
        self.assertEqual(a['observation.state'].shape,(7,))
        self.assertFalse(env.check_success())
        env.close()
