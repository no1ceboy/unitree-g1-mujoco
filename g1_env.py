"""Small, inspectable G1 locomotion task using Menagerie's position actuators."""
import os
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np


class G1WalkEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, render_mode=None, width=640, height=480, target_speed=0.5,
                 action_scale=0.25):
        super().__init__()
        model_dir = Path(os.environ.get("G1_MODEL_DIR", Path(__file__).parent /
                                        "vendor/mujoco_menagerie/unitree_g1"))
        if not (model_dir / "scene.xml").exists():
            raise FileNotFoundError("G1 model missing. Run: python scripts/fetch_model.py")
        self.model = mujoco.MjModel.from_xml_path(str(model_dir / "scene.xml"))
        self.model.opt.timestep = 0.002
        self.data = mujoco.MjData(self.model)
        self.frame_skip = 10
        self.dt = self.model.opt.timestep * self.frame_skip
        self.render_mode, self.width, self.height = render_mode, width, height
        self.renderer = None
        self.target_speed = target_speed
        self.action_scale = action_scale
        self.stand_key = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "stand")
        if self.stand_key < 0 or self.model.nu != 29:
            raise ValueError("Expected the pinned G1 29-joint model with a stand keyframe")
        self.home_ctrl = self.model.key_ctrl[self.stand_key].copy()
        self.joint_ids = self.model.actuator_trnid[:, 0]
        self.qpos_ids = self.model.jnt_qposadr[self.joint_ids]
        self.dof_ids = self.model.jnt_dofadr[self.joint_ids]
        self.pelvis = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.previous_action = np.zeros(self.model.nu, dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (self.model.nu,), dtype=np.float32)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.stand_key)
        mujoco.mj_forward(self.model, self.data)
        self.observation_space = spaces.Box(-np.inf, np.inf, self._obs().shape, dtype=np.float32)

    def _obs(self):
        rotation = self.data.xmat[self.pelvis].reshape(3, 3)
        return np.concatenate((self.data.qpos[2:3], rotation.T @ np.array([0., 0., -1.]),
                               rotation.T @ self.data.qvel[:3], self.data.qvel[3:6],
                               self.data.qpos[self.qpos_ids] - self.home_ctrl,
                               self.data.qvel[self.dof_ids], self.previous_action,
                               [self.target_speed])).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.stand_key)
        self.data.qpos[self.qpos_ids] += self.np_random.uniform(-0.01, 0.01, self.model.nu)
        self.data.qvel[:] = self.np_random.uniform(-0.01, 0.01, self.model.nv)
        self.previous_action.fill(0)
        mujoco.mj_forward(self.model, self.data)
        return self._obs(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError("Action must be a finite vector of length 29")
        action = np.clip(action, -1, 1)
        self.data.ctrl[:] = np.clip(self.home_ctrl + self.action_scale * action,
                                    self.model.actuator_ctrlrange[:, 0],
                                    self.model.actuator_ctrlrange[:, 1])
        before_x = self.data.qpos[0]
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        mujoco.mj_forward(self.model, self.data)
        velocity = (self.data.qpos[0] - before_x) / self.dt
        upright = float(self.data.xmat[self.pelvis].reshape(3, 3)[2, 2])
        height = float(self.data.qpos[2])
        healthy = 0.5 < height < 1.1 and upright > 0.5
        terms = {
            "alive": 1.0 if healthy else 0.0,
            "velocity_tracking": 2.0 * np.exp(-((velocity - self.target_speed) ** 2) / 0.25),
            "upright": 0.5 * upright,
            "lateral_cost": -0.2 * float(self.data.qvel[1] ** 2),
            "action_rate_cost": -0.02 * float(np.square(action - self.previous_action).sum()),
            "pose_cost": -0.02 * float(np.square(self.data.qpos[self.qpos_ids] - self.home_ctrl).sum()),
            "fall_cost": -5.0 if not healthy else 0.0,
        }
        self.previous_action = action.copy()
        obs = self._obs()
        if not np.isfinite(obs).all():
            raise FloatingPointError("Non-finite MuJoCo state")
        info = {"x_velocity": float(velocity), "height": height, "upright": upright,
                "reward_terms": {k: float(v) for k, v in terms.items()}}
        return obs, float(sum(terms.values())), not healthy, False, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        camera.trackbodyid = self.pelvis
        camera.distance, camera.azimuth, camera.elevation = 2.5, 135, -15
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


if "UnitreeG1Walk-v0" not in gym.registry:
    gym.register("UnitreeG1Walk-v0", entry_point="g1_env:G1WalkEnv", max_episode_steps=1000)
