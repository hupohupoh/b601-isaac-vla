import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from b601_vla.sim_env import B601MuJoCoEnv

class OfficialActuationTests(unittest.TestCase):
    def test_reference_velocity_acceleration_and_total_torque_are_bounded(self):
        e=B601MuJoCoEnv(render=False,actuation_profile='seeed_official')
        e.reset(seed=0);goal=e.initial_state.copy();goal[0]+=.3
        for _ in range(180):_,_,_,_,info=e.step(goal)
        self.assertLessEqual(info['max_reference_velocity_rad_s'],.200001)
        self.assertLessEqual(info['max_reference_acceleration_rad_s2'],.200001)
        self.assertLess(info['max_actual_velocity_rad_s'],1.)
        self.assertTrue(np.all(np.abs(e.data.qfrc_actuator[e.dadr]) <= np.array([18,18,18,7,7,7])+1e-6))
        self.assertLess(abs(e.data.qpos[e.qadr[0]]-goal[0]),.02)
        self.assertTrue(np.all(e.data.qfrc_applied==0))
        e.close()

    def test_reset_reinitializes_trajectory_from_feedback(self):
        e=B601MuJoCoEnv(render=False,actuation_profile='seeed_official')
        e.step(e.initial_state+np.array([.3,0,0,0,0,0,0]))
        obs,_=e.reset(seed=0)
        np.testing.assert_allclose(e.motion.input.current_position[:6],obs['observation.state'][:6],atol=1e-6)
        self.assertEqual(e.info()['max_actual_velocity_rad_s'],0)
        e.close()
