# SmolVLA G1 navigation pilot

Cloud notebook: https://www.kaggle.com/code/no1ceboy/unitree-g1-smolvla-baseline

This experiment uses the pretrained `lerobot/smolvla_base` vision-language-action model and fine-tunes its **flow-matching action expert**. It predicts normalized `(forward velocity, lateral velocity, yaw rate)` commands from a 224-pixel RGB camera, language instruction, and proprioception. Unitree's pretrained controller executes these commands at 50 Hz with 500 Hz physics. The high-level policy replans at 5 Hz in simulation; measured inference latency determines whether actual real-time execution is feasible.

The matching Unitree G1 model has **12 controlled leg joints and a fixed upper body**. It is a separate environment from the repository's 29-joint PPO experiment. It does not require physical robot hardware. This pilot does not implement the proposed diffusion-head comparison yet.

## Experiment

- Task: walk to the red or blue marker and stop. Both marker positions and color placement vary; language specifies the target.
- Teacher: privileged geometric navigator plus the pretrained walking controller. Local check: 10/10 successful layouts, no falls. The cloud collection refuses to train if teacher success is below 90%.
- Data: 160 episodes, seeds 0–159. Only successful demonstrations are used; chunks are clamped at episode ends.
- Training: 3,000 updates, batch size 4, frozen VLM, trainable action expert and state/action projections. FP16 autocast on a T4. State normalization is fitted to training data only.
- Evaluation: 12 new layouts, seeds 10000–10011. Oracle, trained SmolVLA, swapped-language ablation, and blank-image ablation use the same layouts and goals.
- Success: within 0.4 m and horizontal base speed below 0.25 m/s for five high-level observations. Falls and remaining distance are also reported.

This is one training seed and a small evaluation set, not a benchmark claim. The teacher is a privileged upper bound. Swapped-language and blank-image ablations test sensitivity; they are not separately trained baselines. A later fair diffusion-vs-flow comparison should share data, frozen backbone, action representation, training budget, and evaluation layouts.

## Outputs on Kaggle

`smolvla-results/` contains demonstrations, teacher metrics/video, environment versions, model provenance, training loss, saved trainable weights, normalization, evaluation metrics, and videos. Files appear as their stages finish. `status.json` and `error.txt` distinguish completion from failure; a submitted/running notebook does not establish that training succeeded.

`trained_expert.pt` saves trainable tensors every 500 steps and at completion. Reconstruct with `policy_config/`, the frozen SmolVLA checkpoint at the revision recorded in `provenance.json`, then load `trainable_state_dict` with `strict=False`. Use the saved normalization before inference. This is an inference checkpoint; optimizer state is not saved for exact training continuation.

## Recovery and preflight

The original run was cancelled after collection. Its logs do not establish the cancellation cause. All 160 teacher episodes succeeded without falls, and the recovered archive contains 5,258 frames. These demonstrations are now preserved in the private Kaggle dataset `no1ceboy/g1-navigation-demonstrations` and mounted as input to subsequent runs.

The new preflight exposed four integration errors: a missing `pyserial` dependency in LeRobot's transitive hardware imports, an incorrect config-loading call, a 224px input incompatible with the vision connector's spatial merging, and BF16 checkpoint weights incompatible with this FP16 gradient-scaling path. The notebook now installs the required import dependencies, tests the SmolVLA import, and disables unused TensorFlow/Flax backends. Checkpoint configs are loaded through `PreTrainedConfig` so the registered `type` field is decoded correctly. The original 224px camera images are resized to 256px for the model (16px patches with 4x spatial merging). FP32 master weights are used with FP16 autocast, and the saved trainable checkpoint is reloaded before evaluation. Stage messages and periodic stack traces help locate future stalls.

Run `python scripts/build_vla_notebook.py --preflight-only` to package a two-update diagnostic run with three-step rollouts. Those shortened rollouts test execution only: their success rates are not task-performance results. Without this flag, the notebook completes the preflight and then starts the original full training budget. Outputs are separated into `smolvla-results/preflight/` and `smolvla-results/training/`. A preflight checkpoint is not the trained baseline.

Kaggle version 7 completed the diagnostic: finite training loss, successful checkpoint save/reload, all four evaluation modes, and video export. Its three regular SmolVLA inference calls averaged about 401 ms on a T4; this tiny sample includes startup effects and is not a steady-state benchmark. Version 8 additionally logs actual optimizer updates, starts gradient scaling conservatively, and refuses to continue if all preflight updates were skipped. It runs the full 3,000-update experiment after preflight passes.

The paired instruction and speed analysis is a separate notebook at https://www.kaggle.com/code/no1ceboy/unitree-g1-smolvla-inference-lab. It loads the saved trained checkpoint from the private dataset `no1ceboy/g1-smolvla-trained-artifacts`, then runs a same-scene/same-noise red-versus-blue action comparison and 10/5/3/1 flow-step timing and closed-loop sweeps. Each rollout layout tests both requested colors. Timeline output records both marker distances and commands. During measured observation-to-command delay, the simulated robot continues its previous command; each returned command runs for 0.2 simulated seconds. This approximates real-time lag without a concurrent real-time simulator. The source training run has 12 evaluation layouts; the new sweep uses six paired layouts per requested color to bound GPU time.

The completed inference lab outputs are downloaded under `runs/inference-lab/inference-results/`. Open `README.md` there for a file guide, `speed_behavior_summary.png` for a latency/behavior plot, and `paired_commands.csv` for a spreadsheet-friendly red/blue command comparison. Main finding: with the image, robot state, and flow noise fixed, changing red to blue changed the first predicted command by only 0.0030 L2 on average across 12 scenes. The policy is barely language-sensitive on this test. Median model latency fell from 332 ms at 10 flow steps to 191 ms at 5, 132 ms at 3, and 78 ms at 1. Rendered camera capture itself took about 303–309 ms, so median image-to-command latency remained 386 ms even at one flow step. In the 12 paired rollouts per setting, 10 steps succeeded 3 times; 5, 3, and 1 step succeeded zero times. These small-sample results show a speed/behavior tradeoff, not a reliable faster policy.

Regenerate the local analysis after downloading results with `python scripts/summarize_inference_lab.py runs/inference-lab/inference-results`.

## Submit and retrieve

From the repository root in PowerShell, with Kaggle credentials already configured:

```powershell
.venv/Scripts/python.exe scripts/build_vla_notebook.py
.venv/Scripts/kaggle.exe kernels push -p dist/kaggle-vla --accelerator NvidiaTeslaT4 --timeout 21600
.venv/Scripts/kaggle.exe kernels status no1ceboy/unitree-g1-smolvla-baseline
$env:PYTHONUTF8='1'
.venv/Scripts/kaggle.exe kernels output no1ceboy/unitree-g1-smolvla-baseline -p runs/smolvla --page-size 200 --force
```

After submission, Kaggle runs independently of this computer. The six-hour timeout bounds the run; actual duration depends on allocation and throughput. Version 1 stopped during sparse checkout; version 2 fixes that setup issue. Check live status before resubmitting to avoid duplicate work.

Robot assets/controller are fetched from Unitree's pinned BSD-3-Clause repository; its license is included in cloud outputs. SmolVLA weights are fetched from Hugging Face, and their resolved revision is recorded. No credentials are embedded in the notebook.
