import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import mujoco
import numpy as np
import pytest

from g1_env import G1WalkEnv


def test_gym_contract_and_deterministic_reset():
    env = G1WalkEnv()
    try:
        check_env(env, skip_render_check=True)
        first, _ = env.reset(seed=8)
        env.step(np.ones(29, dtype=np.float32))
        second, _ = env.reset(seed=8)
        np.testing.assert_array_equal(first, second)
    finally:
        env.close()


def test_fall_termination_and_position_control_limits():
    env = G1WalkEnv()
    try:
        env.reset(seed=1)
        env.data.qpos[2] = 0.3
        mujoco.mj_forward(env.model, env.data)
        _, reward, terminated, _, _ = env.step(np.zeros(29, dtype=np.float32))
        assert terminated and np.isfinite(reward)
        assert np.all(env.data.ctrl >= env.model.actuator_ctrlrange[:, 0])
        assert np.all(env.data.ctrl <= env.model.actuator_ctrlrange[:, 1])
        with pytest.raises(ValueError):
            env.step(np.full(29, np.nan))
    finally:
        env.close()


def test_episode_time_limit():
    env = gym.make("g1_env:UnitreeG1Walk-v0", max_episode_steps=1)
    try:
        env.reset(seed=0)
        assert env.step(np.zeros(29, dtype=np.float32))[3]
    finally:
        env.close()
