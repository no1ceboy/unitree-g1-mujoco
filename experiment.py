"""Train, evaluate and render a reproducible MuJoCo humanoid experiment."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time

# Must precede MuJoCo imports. Kaggle CPU uses software offscreen rendering.
if platform.system() == "Linux":
    os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def validate(config):
    for key in ("total_timesteps", "n_envs", "n_steps", "batch_size", "n_epochs",
                "checkpoint_freq", "eval_episodes", "video_steps"):
        if not isinstance(config[key], int) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if config["batch_size"] <= 1:
        raise ValueError("batch_size must be greater than one")
    if config["n_envs"] * config["n_steps"] % config["batch_size"]:
        raise ValueError("batch_size must divide n_envs * n_steps")


def evaluate(model, stats_path, config):
    """Fixed held-out seeds; raw rewards and frozen observation statistics."""
    vec = VecNormalize.load(str(stats_path), make_vec_env(config["env_id"], n_envs=1))
    vec.training = False
    vec.norm_reward = False
    episodes = []
    try:
        for index in range(config["eval_episodes"]):
            seed = config["seed"] + 10000 + index
            vec.seed(seed)
            obs = vec.reset()
            reward_sum, length, displacement = 0.0, 0, 0.0
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, rewards, dones, infos = vec.step(action)
                reward_sum += float(rewards[0])
                length += 1
                displacement += float(infos[0].get("x_velocity", 0)) * vec.get_attr("dt")[0]
                if dones[0]:
                    break
            episodes.append({"seed": seed, "return": reward_sum, "length": length,
                             "forward_distance_m": displacement})
    finally:
        vec.close()
    return {"episodes": episodes,
            "mean_return": float(np.mean([e["return"] for e in episodes])),
            "mean_length": float(np.mean([e["length"] for e in episodes])),
            "mean_forward_distance_m": float(np.mean([e["forward_distance_m"] for e in episodes]))}


def record(model, stats_path, config, output, random_policy=False):
    """Capture states, then render in a process that does not import PyTorch."""
    env = gym.make(config["env_id"])
    normalizer = None
    if not random_policy:
        normalizer = VecNormalize.load(str(stats_path), make_vec_env(config["env_id"], n_envs=1))
        normalizer.training = False
        normalizer.norm_reward = False
    seed = config["seed"] + 20000
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    resets = 0
    states = {"qpos": [], "qvel": [], "ctrl": []}
    try:
        for _ in range(config["video_steps"]):
            for name in states:
                states[name].append(getattr(env.unwrapped.data, name).copy())
            if random_policy:
                action = env.action_space.sample()
            else:
                action, _ = model.predict(normalizer.normalize_obs(obs), deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                resets += 1
                obs, _ = env.reset(seed=seed + resets)
    finally:
        env.close()
        if normalizer is not None:
            normalizer.close()
    state_path = Path(output).with_suffix(".npz")
    np.savez_compressed(state_path, **states)
    subprocess.run([os.sys.executable, str(Path(__file__).with_name("render_rollout.py")),
                    "--states", str(state_path), "--output", str(output)], check=True)
    return {"frames": config["video_steps"], "episode_resets": resets,
            "fps": env.metadata["render_fps"], "first_seed": seed}


def plot_learning(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    data = pd.read_csv(output / "logs" / "progress.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    if "rollout/ep_rew_mean" in data:
        ax.plot(data["time/total_timesteps"], data["rollout/ep_rew_mean"])
    ax.set(xlabel="Environment steps", ylabel="Training episode return",
           title="Unitree G1 PPO — training performance")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "learning_curve.png", dpi=160)
    plt.close(fig)


def train(config, output, resume=None):
    validate(config)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Output directory must be empty; choose a new run directory")
    torch.set_num_threads(1)
    write_json(output / "config.json", config)
    source_root = Path(__file__).resolve().parent
    shutil.copy2(source_root / "model-lock.json", output / "model-lock.json")
    versions = {name: importlib.metadata.version(name) for name in
                ("gymnasium", "mujoco", "stable-baselines3", "torch", "numpy", "imageio")}
    write_json(output / "runtime.json", {"versions": versions, "python": platform.python_version(),
                                       "platform": platform.platform(), "resume": resume})
    (output / "requirements-freeze.txt").write_text(
        subprocess.check_output([os.sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    vec = make_vec_env(config["env_id"], n_envs=config["n_envs"], seed=config["seed"],
                       monitor_dir=str(output / "monitor"),
                       vec_env_cls=SubprocVecEnv if config["n_envs"] > 1 else DummyVecEnv)
    if resume:
        resume_dir = Path(resume)
        old_config = json.loads((resume_dir / "config.json").read_text(encoding="utf-8"))
        for key in ("env_id", "n_envs", "n_steps", "batch_size", "n_epochs", "learning_rate",
                    "gamma", "gae_lambda", "net_arch"):
            if old_config[key] != config[key]:
                vec.close()
                raise ValueError(f"Resume requires matching {key}")
        vec = VecNormalize.load(str(resume_dir / "vecnormalize.pkl"), vec)
        vec.training = True
        model = PPO.load(str(resume_dir / "model.zip"), env=vec, device=config["device"])
    else:
        vec = VecNormalize(vec, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=config["gamma"])
        model = PPO("MlpPolicy", vec, seed=config["seed"], device=config["device"], verbose=1,
                    n_steps=config["n_steps"], batch_size=config["batch_size"],
                    n_epochs=config["n_epochs"], learning_rate=config["learning_rate"],
                    gamma=config["gamma"], gae_lambda=config["gae_lambda"],
                    policy_kwargs={"net_arch": config["net_arch"]})
    model.set_logger(configure(str(output / "logs"), ["stdout", "csv"]))
    callback = CheckpointCallback(save_freq=max(config["checkpoint_freq"] // config["n_envs"], 1),
                                  save_path=str(output / "checkpoints"), name_prefix="ppo",
                                  save_vecnormalize=True)
    started = time.monotonic()
    initial_steps = model.num_timesteps
    try:
        model.learn(total_timesteps=config["total_timesteps"], callback=callback,
                    reset_num_timesteps=resume is None)
        model.save(str(output / "model.zip"))
        vec.save(str(output / "vecnormalize.pkl"))
    finally:
        vec.close()
    training_seconds = time.monotonic() - started
    # Reload the saved pair to verify that exported artifacts can run independently.
    model = PPO.load(str(output / "model.zip"), device="cpu")
    metrics = evaluate(model, output / "vecnormalize.pkl", config)
    metrics.update({"training_seconds": training_seconds, "total_timesteps": model.num_timesteps,
                    "new_timesteps": model.num_timesteps - initial_steps,
                    "environment": config["env_id"],
                    "note": ("A smoke run checks the pipeline; it is not a trained walking demonstration."
                             if config["total_timesteps"] < 100000 else
                             "Long locomotion run; inspect video and per-seed metrics before treating this as a stable gait." )})
    write_json(output / "metrics.json", metrics)
    plot_learning(output)
    videos = {}
    for name, random_policy in (("random_baseline", True), ("policy_demo", False)):
        print(f"Rendering {name}.mp4 ...", flush=True)
        videos[name] = record(model, output / "vecnormalize.pkl", config,
                              output / f"{name}.mp4", random_policy=random_policy)
    write_json(output / "videos.json", videos)
    (output / "demo.html").write_text('''<!doctype html><html lang="en"><meta charset="utf-8">
<title>Unitree G1 MuJoCo experiment</title><style>body{font:17px system-ui;max-width:960px;
margin:40px auto;background:#101622;color:#eee}video,img{width:100%;border-radius:12px}
a{color:#82cfff}</style><h1>Unitree G1 MuJoCo experiment</h1>
<p>Videos reset after falls or episode time limits. A short smoke run does not demonstrate learned walking.</p>
<h2>Random baseline</h2><video controls loop src="random_baseline.mp4"></video>
<h2>PPO policy</h2><video controls loop src="policy_demo.mp4"></video>
<h2>Training curve</h2><img src="learning_curve.png" alt="Training reward curve">
<p><a href="metrics.json">Evaluation metrics</a> · <a href="config.json">Configuration</a></p></html>
''', encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Demo: {output.resolve() / 'demo.html'}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/smoke.json")
    parser.add_argument("--output", default="runs/smoke")
    parser.add_argument("--steps", type=int, help="Override total additional training steps")
    parser.add_argument("--resume", help="Previous run containing model.zip, vecnormalize.pkl, config.json")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.steps is not None:
        config["total_timesteps"] = args.steps
    train(config, args.output, args.resume)


if __name__ == "__main__":
    main()
