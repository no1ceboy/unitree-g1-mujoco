"""G1 visual navigation with Unitree's pretrained 12-DOF walking controller.

Controller observations/PD gains follow unitree_rl_gym's BSD-3-Clause deployer.
The matching upstream model has a fixed upper body, unlike our 29-DOF PPO task.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "vendor/unitree_rl_gym"
REVISION = "276801e46c5d433564f24658bac64f254b7d2d4b"
HOME = np.array([-.1, 0, 0, .3, -.2, 0] * 2)
KP = np.array([100, 100, 100, 150, 40, 40] * 2)
KD = np.array([2, 2, 2, 4, 2, 2] * 2)
COMMAND_SCALE = np.array([.5, .25, .8], dtype=np.float32)
COLORS = ("red", "blue")


def gravity(q):
    w, x, y, z = q
    return np.array([2*(-z*x+w*y), -2*(z*y+w*x), 1-2*(w*w+z*z)])


class Navigation:
    def __init__(self, render=False):
        torch.set_num_threads(1)
        folder = UPSTREAM / "resources/robots/g1_description"
        tree = ET.parse(folder / "g1_12dof.xml")
        root = tree.getroot()
        root.find("compiler").set("meshdir", str(folder / "meshes"))
        ET.SubElement(root, "option", timestep="0.002")
        visual = ET.SubElement(root, "visual")
        ET.SubElement(visual, "global", offwidth="640", offheight="480")
        world = root.find("worldbody")
        ET.SubElement(world, "light", pos="0 0 5", dir="0 0 -1", directional="true")
        ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 .1", rgba=".35 .4 .45 1")
        for color, rgba in zip(COLORS, ("1 .05 .05 1", ".05 .15 1 1")):
            body = ET.SubElement(world, "body", name=color, mocap="true", pos="2 0 .3")
            ET.SubElement(body, "geom", type="cylinder", size=".14 .3", rgba=rgba, contype="0", conaffinity="0")
        # Camera looks along body +X: image right=-Y, image up=+Z.
        ET.SubElement(world.find("body"), "camera", name="ego", pos=".15 0 .5",
                      xyaxes="0 -1 0 .25 0 1", fovy="85")
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.controller = torch.jit.load(str(UPSTREAM / "deploy/pre_train/g1/motion.pt"), map_location="cpu").eval()
        self.renderer = mujoco.Renderer(self.model, height=224, width=224) if render else None
        self.reset(0)

    def reset(self, seed, target=None):
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[7:] = HOME
        # Both colors appear on both sides across episodes; instruction determines goal.
        goals = np.array([[rng.uniform(1.7, 2.5), rng.uniform(.5, 1.0)],
                          [rng.uniform(1.7, 2.5), rng.uniform(-1.0, -.5)]])
        if rng.random() < .5:
            goals = goals[::-1].copy()
        self.goals = goals
        self.target = int(rng.integers(2)) if target is None else target
        for i, color in enumerate(COLORS):
            self.data.mocap_pos[self.model.body(color).mocapid[0]] = [*goals[i], .3]
        self.action = np.zeros(12)
        self.target_q = HOME.copy()
        self.ticks = 0
        self.held = 0
        self.success = False
        mujoco.mj_forward(self.model, self.data)
        # Settle into the pretrained controller before exposing observations.
        self.advance(np.zeros(3), seconds=.5)

    @property
    def instruction(self):
        return f"Walk to the {COLORS[self.target]} marker and stop."

    @property
    def yaw(self):
        w, x, y, z = self.data.qpos[3:7]
        return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))

    @property
    def distance(self):
        return float(np.linalg.norm(self.goals[self.target] - self.data.qpos[:2]))

    @property
    def fallen(self):
        return bool(self.data.qpos[2] < .45 or gravity(self.data.qpos[3:7])[2] > -.5)

    def state(self):
        # No target positions, absolute position, or target identity in proprioception.
        return np.concatenate([self.data.qvel[:3], self.data.qvel[3:6]*.25,
                               gravity(self.data.qpos[3:7]), self.data.qpos[7:]-HOME,
                               self.data.qvel[6:]*.05]).astype(np.float32)[:32]

    def teacher(self):
        delta = self.goals[self.target] - self.data.qpos[:2]
        heading = np.arctan2(delta[1], delta[0]) - self.yaw
        heading = np.arctan2(np.sin(heading), np.cos(heading))
        if self.distance < .35:
            return np.zeros(3, dtype=np.float32)
        return np.array([min(.5, .8*(self.distance-.3))*max(0, np.cos(heading)),
                         0, np.clip(1.5*heading, -.8, .8)], dtype=np.float32)

    @torch.inference_mode()
    def advance(self, command, seconds=.2):
        command = np.clip(np.asarray(command), -COMMAND_SCALE, COMMAND_SCALE)
        for _ in range(round(seconds/.002)):
            if self.ticks % 10 == 0:
                phase = 2*np.pi*self.data.time/.8
                obs = np.concatenate([self.data.qvel[3:6]*.25, gravity(self.data.qpos[3:7]),
                                      command*np.array([2, 2, .25]), self.data.qpos[7:]-HOME,
                                      self.data.qvel[6:]*.05, self.action, [np.sin(phase), np.cos(phase)]])
                self.action = self.controller(torch.from_numpy(obs.astype(np.float32))[None]).numpy()[0]
                self.target_q = HOME + .25*self.action
            self.data.ctrl[:] = (self.target_q-self.data.qpos[7:])*KP-self.data.qvel[6:]*KD
            mujoco.mj_step(self.model, self.data)
            self.ticks += 1
        self.held = self.held+1 if self.distance < .4 and np.linalg.norm(self.data.qvel[:2]) < .25 else 0
        self.success = self.success or self.held >= 5

    def image(self):
        self.renderer.update_scene(self.data, camera="ego")
        return self.renderer.render().copy()

    def overview(self):
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [1, 0, .55]
        camera.distance, camera.azimuth, camera.elevation = 4.5, 135, -25
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render().copy()


if __name__ == "__main__":
    env = Navigation()
    for seed in range(10):
        env.reset(seed)
        for step in range(100):
            env.advance(env.teacher())
            if env.fallen or env.success:
                break
        print(seed, {"success": env.success, "fallen": env.fallen,
                     "distance": round(env.distance, 3), "seconds": round(env.data.time, 1)}, flush=True)
