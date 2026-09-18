"""Self-contained SmolVLA navigation pilot; all durable outputs go to --output."""
import argparse
import json
import random
import time
import traceback
import faulthandler
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

from navigation import Navigation, COMMAND_SCALE, COLORS, REVISION


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def frame(env, label):
    canvas = Image.fromarray(np.concatenate([env.overview(), env.image()], axis=1))
    ImageDraw.Draw(canvas).text((6, 6), label, fill="white", stroke_width=1, stroke_fill="black")
    return np.array(canvas)


def collect(env, count, output):
    images, states, actions, targets, ends = [], [], [], [], []
    reports = []
    writer = imageio.get_writer(output / "teacher_demo.mp4", fps=5)
    for episode in range(count):
        env.reset(episode)
        local = []
        for step in range(70):
            command = env.teacher()
            local.append((env.image(), env.state(), command/COMMAND_SCALE, env.target))
            if episode < 4:
                writer.append_data(frame(env, "TEACHER: " + env.instruction))
            env.advance(command)
            if env.fallen or env.success:
                break
        reports.append({"seed": episode, "success": env.success, "fallen": env.fallen, "distance": env.distance})
        if env.success:
            # Include stationary observations to teach stopping; never cross episode boundaries.
            for _ in range(5):
                local.append((env.image(), env.state(), np.zeros(3, np.float32), env.target))
                env.advance(np.zeros(3))
            for im, st, ac, ta in local:
                images.append(im); states.append(st); actions.append(ac); targets.append(ta)
            ends.extend([len(images)-1]*len(local))
        if episode % 10 == 0:
            print(f"Collected {episode+1}/{count} episodes, {len(images)} frames", flush=True)
    writer.close()
    save_json(output / "teacher_metrics.json", reports)
    if np.mean([r["success"] for r in reports]) < .9:
        raise RuntimeError("Teacher success below 90%; refusing to train on unreliable demonstrations")
    data = dict(images=np.array(images), states=np.array(states), actions=np.array(actions, dtype=np.float32),
                targets=np.array(targets), ends=np.array(ends))
    np.savez_compressed(output / "demonstrations.npz", **data)
    return data


def train_and_evaluate(env, data, args, output):
    print("STAGE: importing Hugging Face and LeRobot", flush=True)
    from huggingface_hub import model_info, snapshot_download
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.utils.constants import OBS_STATE, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK

    if not torch.cuda.is_available():
        raise RuntimeError("GPU is required for this training run")
    model_id = "lerobot/smolvla_base"
    print("STAGE: resolving pretrained checkpoint", flush=True)
    revision = model_info(model_id).sha
    checkpoint = snapshot_download(model_id, revision=revision, allow_patterns=["*.json", "*.safetensors"])
    print("STAGE: constructing policy and loading weights", flush=True)
    # Dispatch through the registered base config so the checkpoint's `type` field is decoded.
    config = PreTrainedConfig.from_pretrained(checkpoint)
    if not isinstance(config, SmolVLAConfig):
        raise TypeError(f"Expected a SmolVLA checkpoint, got {type(config).__name__}")
    config.input_features = {OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(32,)),
                             "observation.images.ego": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224))}
    config.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(3,))}
    config.device = "cuda"
    config.chunk_size = 8
    config.n_action_steps = 1
    config.num_steps = 10
    # SmolVLM uses 16-pixel patches and 4x spatial merging: patch grid must divide by four.
    # Keep the collected 224px images, but resize model inputs to a supported 256px grid.
    config.resize_imgs_with_padding = (256, 256)
    config.load_vlm_weights = False  # The complete SmolVLA checkpoint supplies pretrained VLM weights.
    # The checkpoint includes BF16 tensors. GradScaler needs FP32 master weights
    # when training under FP16 autocast on Kaggle's T4 GPUs.
    policy = SmolVLAPolicy.from_pretrained(checkpoint, config=config).cuda().float()
    print("STAGE: policy loaded", flush=True)
    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    prompts = [f"Walk to the {color} marker and stop." for color in COLORS]
    tokens = tokenizer(prompts, padding="max_length", max_length=48, truncation=True, return_tensors="pt")
    mean = data["states"].mean(0)
    std = np.maximum(data["states"].std(0), .05)
    np.savez(output / "normalization.npz", mean=mean, std=std, command_scale=COMMAND_SCALE)
    save_json(output / "provenance.json", {"smolvla_id": model_id, "smolvla_revision": revision,
              "unitree_revision": REVISION, "lerobot": "0.4.3", "gpu": torch.cuda.get_device_name(),
              "args": vars(args), "train_seeds": [0, args.episodes-1], "test_seeds": [10000, 10000+args.eval_episodes-1],
              "task": "12-DOF fixed-upper-body G1 visual navigation; velocity-command actions at 5 Hz",
              "action_normalization": "divide physical commands by [.5,.25,.8]; clamp at inference",
              "preprocessing": "RGB [0,1], internal SmolVLA [-1,1]; proprio train mean/std",
              "limitations": "Single training seed and 12 held-out layouts: pilot, not a benchmark"})
    def batch(images, states, targets):
        return {"observation.images.ego": torch.from_numpy(np.asarray(images).copy()).permute(0, 3, 1, 2).cuda().float()/255,
                OBS_STATE: torch.from_numpy(((np.asarray(states)-mean)/std).astype(np.float32)).cuda(),
                OBS_LANGUAGE_TOKENS: tokens["input_ids"][targets].cuda(),
                OBS_LANGUAGE_ATTENTION_MASK: tokens["attention_mask"][targets].cuda().bool()}

    params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    rng = np.random.default_rng(42)
    history = []
    start = time.monotonic()
    def checkpoint_save(step):
        # Save every trained tensor and buffers; frozen base is recoverable from recorded revision.
        names = {name for name, p in policy.named_parameters() if p.requires_grad}
        state = {name: tensor.detach().cpu() for name, tensor in policy.state_dict().items() if name in names}
        torch.save({"step": step, "trainable_state_dict": state, "base_revision": revision}, output / "trained_expert.pt")
        config.save_pretrained(output / "policy_config")
        save_json(output / "training.json", history)

    print("STAGE: training", flush=True)
    for step in range(1, args.steps+1):
        policy.train()
        indices = rng.integers(len(data["images"]), size=args.batch_size)
        b = batch(data["images"][indices], data["states"][indices], data["targets"][indices])
        chunk_indices = np.minimum(indices[:, None]+np.arange(8), data["ends"][indices, None])
        b["action"] = torch.from_numpy(data["actions"][chunk_indices]).cuda()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss, _ = policy(b)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss at step {step}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 10)
        scaler.step(optimizer)
        scaler.update()
        if step == 1 or step % 50 == 0 or step == args.steps:
            applied_updates = max((int(s["step"].item()) for s in optimizer.state.values() if "step" in s), default=0)
            row = {"step": step, "optimizer_updates": applied_updates, "loss": loss.item(),
                   "elapsed_seconds": time.monotonic()-start}
            history.append(row)
            print(row, flush=True)
        if step % 500 == 0:
            checkpoint_save(step)
    if not optimizer.state:
        raise RuntimeError("No optimizer update was applied; mixed-precision gradients may have overflowed")
    checkpoint_save(args.steps)
    saved = torch.load(output / "trained_expert.pt", map_location="cpu", weights_only=True)
    missing, unexpected = policy.load_state_dict(saved["trainable_state_dict"], strict=False)
    trainable_names = {name for name, p in policy.named_parameters() if p.requires_grad}
    if unexpected or trainable_names.intersection(missing):
        raise RuntimeError("Trainable checkpoint failed reload validation")
    del saved
    print("STAGE: trainable checkpoint reload verified", flush=True)
    policy.eval()
    print("STAGE: evaluation", flush=True)

    results = []
    for mode in ("oracle", "smolvla", "smolvla_swapped_language", "smolvla_blank_image"):
        writer = imageio.get_writer(output / f"{mode}_demo.mp4", fps=5)
        for episode in range(args.eval_episodes):
            env.reset(10000+episode)
            initial_distance = env.distance
            latencies = []
            torch.manual_seed(10000+episode)
            for step in range(args.eval_horizon):
                if mode == "oracle":
                    command = env.teacher()
                else:
                    im = env.image()
                    if mode.endswith("blank_image"):
                        im = np.zeros_like(im)
                    target = 1-env.target if mode.endswith("swapped_language") else env.target
                    b = batch(im[None], env.state()[None], np.array([target]))
                    torch.cuda.synchronize()
                    t = time.monotonic()
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                        predicted = policy.predict_action_chunk(b)[0, 0].float().cpu().numpy()
                    latencies.append(time.monotonic()-t)
                    command = np.clip(predicted, -1, 1)*COMMAND_SCALE
                if episode < 2:
                    writer.append_data(frame(env, mode + ": " + COLORS[env.target]))
                env.advance(command)
                if env.success or env.fallen:
                    break
            row = {"mode": mode, "seed": 10000+episode, "target": COLORS[env.target],
                   "success": env.success, "fallen": env.fallen, "distance": env.distance,
                   "progress_m": initial_distance-env.distance, "duration_s": env.data.time,
                   "inference_ms": 1000*float(np.mean(latencies)) if latencies else None}
            results.append(row)
            save_json(output / "evaluation.json", results)
            print(row, flush=True)
        writer.close()
    summary = {mode: {"success_rate": float(np.mean([r["success"] for r in results if r["mode"] == mode])),
                      "fall_rate": float(np.mean([r["fallen"] for r in results if r["mode"] == mode]))}
               for mode in sorted({r["mode"] for r in results})}
    save_json(output / "summary.json", summary)
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="/kaggle/working/smolvla-results")
    parser.add_argument("--episodes", type=int, default=160)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--data", help="Reuse a saved demonstrations.npz instead of collecting again")
    parser.add_argument("--eval-episodes", type=int, default=12)
    parser.add_argument("--eval-horizon", type=int, default=70)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42); np.random.seed(42); random.seed(42)
    faulthandler.enable()
    faulthandler.dump_traceback_later(300, repeat=True)
    try:
        print("STAGE: creating simulation", flush=True)
        env = Navigation(render=True)
        if args.data:
            print(f"STAGE: loading demonstrations from {args.data}", flush=True)
            with np.load(args.data, allow_pickle=False) as saved:
                data = {name: saved[name] for name in saved.files}
            print(f"Loaded {len(data['images'])} demonstration frames", flush=True)
        else:
            data = collect(env, args.episodes, output)
        train_and_evaluate(env, data, args, output)
        save_json(output / "status.json", {"status": "complete"})
    except Exception:
        (output / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        save_json(output / "status.json", {"status": "failed; inspect error.txt"})
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
        if "env" in locals() and env.renderer is not None:
            env.renderer.close()


if __name__ == "__main__":
    main()
