# Unitree G1 · MuJoCo experiments

A small repository for experimenting with **Unitree G1 locomotion**, training PPO on Kaggle, and downloading an MP4 demo with the policy and evaluation results.

**New: [SmolVLA navigation pilot](vla/README.md)** — camera + language commands, pretrained Unitree walking controller, flow-matching fine-tuning on Kaggle GPUs, held-out evaluation and ablations. This separate experiment uses the controller's matching 12-DOF G1 model. Its results must be checked after the cloud run finishes.

**Inference study:** [Paired language probe and speed sweep notebook](https://www.kaggle.com/code/no1ceboy/unitree-g1-smolvla-inference-lab) reuses the trained checkpoint, compares red/blue commands on identical inputs and noise, and sweeps 10/5/3/1 flow steps. It logs both marker distances, commanded motion, input/model timing, and robot motion while the prior command is held during simulated inference delay.

The robot is the **29-joint G1** from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1), pinned in `model-lock.json`. This is a custom learning baseline, not a pretrained walking controller. A smoke run validates the pipeline and usually shows standing or falling. Even the longer profile needs evaluation and tuning before claiming a walking gait.

**Verified on Kaggle:** [notebook version 2](https://www.kaggle.com/code/no1ceboy/unitree-g1-mujoco-experiment?scriptVersionId=0) completed on 2026-09-05 using Python 3.12.13 and CPU PyTorch 2.10.0. The 4,096-step smoke run produced two 12-second MP4s and the complete `g1-demo.zip` bundle. Three evaluation episodes each lasted 1,000 steps, with mean forward distance 0.00136 m: the policy remains standing, rather than walking. End-to-end notebook execution took about 10 minutes, dominated by software rendering. Local environment tests, checkpoint continuation, notebook validation and downloaded archive/video checks also passed.

## Run on Kaggle

1. Upload [`notebooks/unitree_g1_kaggle.ipynb`](notebooks/unitree_g1_kaggle.ipynb) into a new Kaggle notebook.
2. Enable **Internet** and select **CPU / no accelerator**.
3. Run all cells with `PROFILE = 'smoke'` first. For a longer experiment, use a fresh session and `PROFILE = 'walk'`.
4. Download **g1-demo.zip** from the Output tab. Extract it and open `demo.html`, or play `policy_demo.mp4` directly.

No dataset or GitHub authentication is needed: the notebook embeds the experiment source. Internet is needed for Python packages and the pinned robot assets. This implementation uses native CPU MuJoCo and a small MLP; it does not accelerate simulation on the GPU. SB3 also [recommends CPU for MLP PPO](https://stable-baselines3.readthedocs.io/en/v2.7.1/modules/ppo.html).

| Profile | Steps | Environments | Purpose |
| --- | ---: | ---: | --- |
| smoke | 4,096 | 2 | Check training, reload, evaluation, rendering |
| walk | 5,000,000 | 4 | Initial locomotion experiment; no success guarantee |

The actual step count rounds up to complete PPO rollouts. Runtime depends on available CPUs; use smoke-run throughput to estimate the longer run. `STEPS` in the notebook overrides the budget.

## Local setup

Python 3.11 recommended. From the repo root:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/fetch_model.py
python experiment.py --config configs/smoke.json --output runs/smoke
```

On headless Linux, install `libosmesa6` and `libgl1`; the script selects `MUJOCO_GL=osmesa` before imports. Rendering replays captured simulation states in a separate process without PyTorch, avoiding OSMesa/PyTorch library conflicts. You can instead set `MUJOCO_GL=egl` on a machine with working EGL drivers. Windows uses MuJoCo's default OpenGL backend.

```bash
python experiment.py --config configs/walk.json --output runs/walk
python experiment.py --config configs/walk.json --steps 1000000 --resume runs/walk --output runs/walk-continued
```

Always use a new output directory. Resume restores the policy, optimizer and observation/reward normalization, but not simulator or random-generator state; it is not bitwise continuation. The configuration must match the original run's architecture and PPO settings. `--steps` means additional steps when resuming.

## Submit and retrieve from the CLI

Install `python -m pip install kaggle`. Set up credentials following the [official Kaggle docs](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md#authentication): save a generated token to `~/.kaggle/access_token`, or legacy credentials to `~/.kaggle/kaggle.json`. On this Windows account, `~` is `C:\Users\Minh`. Keep credentials outside this repo.

```bash
python scripts/kaggle_run.py push --user YOUR_USERNAME --profile smoke
python scripts/kaggle_run.py status --user YOUR_USERNAME
python scripts/kaggle_run.py output --user YOUR_USERNAME
```

The helper creates a **private** notebook. `push` submits a run, `status` checks it, and `output` downloads results into `runs/kaggle/`. Wait for the run to complete before downloading. Use `--slug unitree-g1-walk --profile walk` for a separate longer run. `prepare` generates the upload files without submitting anything.

## Experiment details

The policy outputs 29 normalized offsets around Menagerie's standing pose. Offsets are scaled by 0.25 radians, clipped to actuator target limits and applied to the model's position actuators. Physics runs at 500 Hz; the policy runs at 50 Hz. Observations contain pelvis height, projected gravity, base velocities, joint offsets and velocities, previous actions and target speed (98 values).

The reward combines survival, forward-speed tracking, upright posture, and penalties for lateral motion, abrupt actions, pose deviation and falls. An episode ends when pelvis height leaves 0.5–1.1 m, upright alignment falls below 0.5, or 1,000 control steps elapse. Edit `g1_env.py` for reward and controller experiments, and `configs/*.json` for PPO settings. Evaluation uses held-out seeds, deterministic actions, frozen observation normalization and raw rewards. Forward distance and episode length help distinguish staying upright from moving forward.

This is a simulation experiment with a fixed speed and terrain. It does not include domain randomization, push recovery training or a hardware deployment interface. For large parallel G1 training on GPUs, [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) is a useful next step.

## Outputs

| File | Contents |
| --- | --- |
| `policy_demo.mp4`, `random_baseline.mp4` | Policy and random-action rollouts; reset after falls/time limits |
| `policy_demo.npz`, `random_baseline.npz` | Captured states used to render the videos |
| `model.zip`, `vecnormalize.pkl` | Policy and matching normalization state; keep together |
| `metrics.json` | Held-out returns, lengths, forward distance and runtime |
| `learning_curve.png`, `logs/progress.csv` | Training rewards and PPO diagnostics |
| `checkpoints/` | Periodic policies and corresponding normalization snapshots |
| `config.json`, `runtime.json`, `requirements-freeze.txt` | Run settings and software versions |
| `videos.json`, `demo.html` | Video seeds/reset counts and a local demo page |

To recover a periodic checkpoint, copy its `ppo_<steps>_steps.zip` as `model.zip` and its matching `ppo_vecnormalize_<steps>_steps.pkl` as `vecnormalize.pkl` into a new recovery directory, alongside the run's `config.json`. Pass that directory to `--resume`.

## Development

```bash
python -m pip install pytest nbformat
python -m pytest -q
python scripts/build_notebook.py
```

Regenerate the notebook after editing source or configs. Models and downloaded outputs are ignored by Git. Robot files retain the upstream BSD-3-Clause license in the fetched `unitree_g1/LICENSE` file.

To render saved states again without retraining:

```bash
python render_rollout.py --states runs/smoke/policy_demo.npz --output runs/smoke/policy_demo.mp4
```
