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
