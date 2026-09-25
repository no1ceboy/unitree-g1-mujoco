"""Paired language probe and latency/behavior sweep for the trained G1 SmolVLA."""
import argparse
import json
import time
import traceback
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

from navigation import Navigation, COMMAND_SCALE, COLORS, REVISION as UNITREE_REVISION

FLOW_STEPS = (10, 5, 3, 1)
CONTROL_SECONDS = 0.2


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def load_policy(artifact_dir):
    from huggingface_hub import snapshot_download
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    artifact_dir = Path(artifact_dir)
    provenance = json.loads((artifact_dir / "provenance.json").read_text(encoding="utf-8"))
    model_id, revision = provenance["smolvla_id"], provenance["smolvla_revision"]
    base = snapshot_download(model_id, revision=revision, allow_patterns=["*.json", "*.safetensors"])
    config_dir = artifact_dir / "policy_config" if (artifact_dir / "policy_config").is_dir() else artifact_dir
    config = PreTrainedConfig.from_pretrained(config_dir)
    if not isinstance(config, SmolVLAConfig):
        raise TypeError(f"Expected SmolVLA config, received {type(config).__name__}")
    config.device = "cuda"
    config.load_vlm_weights = False
    policy = SmolVLAPolicy.from_pretrained(base, config=config).cuda().float()
    saved = torch.load(artifact_dir / "trained_expert.pt", map_location="cpu", weights_only=True)
    missing, unexpected = policy.load_state_dict(saved["trainable_state_dict"], strict=False)
    trainable = {name for name, parameter in policy.named_parameters() if parameter.requires_grad}
    if unexpected or trainable.intersection(missing):
        raise RuntimeError("Trained SmolVLA checkpoint did not load completely")
    policy.eval()
    stats = np.load(artifact_dir / "normalization.npz")
    norm = {key: stats[key] for key in stats.files}
    return policy, norm, provenance


class InferenceExperiment:
    def __init__(self, env, policy, norm):
        self.env, self.policy, self.norm = env, policy, norm
        self.device = torch.device("cuda")
        tokenizer = policy.model.vlm_with_expert.processor.tokenizer
        prompts = [f"Walk to the {color} marker and stop." for color in COLORS]
        self.tokens = tokenizer(prompts, padding="max_length", max_length=48,
                                truncation=True, return_tensors="pt")
        self.state_key = "observation.state"
        self.image_key = "observation.images.ego"
        self.lang_key = "observation.language.tokens"
        self.mask_key = "observation.language.attention_mask"

    def prepare(self, image, state, target):
        return {
            self.image_key: torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)[None].to(self.device).float()/255,
            self.state_key: torch.from_numpy(((state-self.norm["mean"])/self.norm["std"]).astype(np.float32))[None].to(self.device),
            self.lang_key: self.tokens["input_ids"][target:target+1].to(self.device),
            self.mask_key: self.tokens["attention_mask"][target:target+1].to(self.device).bool(),
        }

    def predict(self, batch, noise, flow_steps):
        self.policy.config.num_steps = int(flow_steps)
        self.policy.reset()
        start = time.perf_counter()
        gpu_start, gpu_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        gpu_start.record()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            actions = self.policy.predict_action_chunk(batch, noise=noise)[0].float()
        gpu_end.record()
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter()-start)*1000
        gpu_ms = gpu_start.elapsed_time(gpu_end)
        normalized_chunk = actions.cpu().numpy()
        command = np.clip(normalized_chunk[0], -1, 1)*COMMAND_SCALE
        return normalized_chunk, command.astype(np.float32), wall_ms, gpu_ms

    def noise(self, seed, step=0):
        generator = torch.Generator(device="cuda").manual_seed(int(seed)*1009+int(step)*9176+123)
        shape = (1, self.policy.config.chunk_size, self.policy.config.max_action_dim)
        return torch.randn(shape, generator=generator, device=self.device)


def image_panel(env, requested, mode, flow_steps, tick, command, latency_ms):
    image = np.concatenate([env.overview(), env.image()], axis=1)
    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas)
    text = (f"REQUEST: {COLORS[requested]} | Original goal: {COLORS[env.target]} | {mode} | flow={flow_steps}\n"
            f"d red={np.linalg.norm(env.goals[0]-env.data.qpos[:2]):.2f}m  "
            f"d blue={np.linalg.norm(env.goals[1]-env.data.qpos[:2]):.2f}m\n"
            f"command vx={command[0]:+.2f} vy={command[1]:+.2f} yaw={command[2]:+.2f} | prediction={latency_ms:.0f}ms")
    draw.rectangle((0, 0, canvas.width, 47), fill=(0, 0, 0))
    draw.multiline_text((5, 3), text, fill="white", spacing=0)
    return np.asarray(canvas)


def common_noise_probe(experiment, seeds, output):
    env, policy = experiment.env, experiment.policy
    rows = []
    for seed in seeds:
        env.reset(seed, target=0)
        image, state = env.image(), env.state()
        noise = experiment.noise(seed, 0)
        per_prompt = {}
        for requested, color in enumerate(COLORS):
            batch = experiment.prepare(image, state, requested)
            normalized, command, wall_ms, gpu_ms = experiment.predict(batch, noise, 10)
            per_prompt[color] = {"first_normalized_action": normalized[0].tolist(),
                                 "first_command": command.tolist(), "action_chunk_normalized": normalized.tolist(),
                                 "prediction_wall_ms": wall_ms, "prediction_gpu_ms": gpu_ms}
        red, blue = per_prompt["red"]["first_command"], per_prompt["blue"]["first_command"]
        delta = np.asarray(red)-np.asarray(blue)
        rows.append({"seed": seed, "scene_red_xy": env.goals[0].tolist(), "scene_blue_xy": env.goals[1].tolist(),
                     "same_camera_and_state": True, "same_flow_noise": True, "flow_steps": 10,
                     "by_instruction": per_prompt, "red_minus_blue_command": delta.tolist(),
                     "red_blue_command_l2_delta": float(np.linalg.norm(delta)),
                     "red_blue_action_chunk_l2_delta": float(np.linalg.norm(np.asarray(per_prompt["red"]["action_chunk_normalized"])-np.asarray(per_prompt["blue"]["action_chunk_normalized"])))})
        if seed == seeds[0]:
            imageio.imwrite(output / "paired_probe_red_input.png", image)
    save_json(output / "paired_language_probe.json", rows)
    return rows


def benchmark_latency(experiment, seed, repeats, output):
    env = experiment.env
    env.reset(seed, target=0)
    image, state = env.image(), env.state()
    records = []
    for steps in FLOW_STEPS:
        target = 0
        prep = experiment.prepare(image, state, target)
        noise = experiment.noise(seed, 1)
        for _ in range(2):
            experiment.predict(prep, noise, steps)
        samples = []
        for repeat in range(repeats):
            tick = time.perf_counter()
            actual_image = env.image()
            image_ms = (time.perf_counter()-tick)*1000
            tick = time.perf_counter()
            batch = experiment.prepare(actual_image, state, target)
            prepare_ms = (time.perf_counter()-tick)*1000
            normalized, command, wall_ms, gpu_ms = experiment.predict(batch, noise, steps)
            samples.append({"image_render_ms": image_ms, "input_prepare_and_transfer_ms": prepare_ms,
                            "model_wall_ms": wall_ms, "model_gpu_ms": gpu_ms,
                            "observation_to_command_ms": image_ms+prepare_ms+wall_ms,
                            "first_command": command.tolist(), "repeat": repeat})
        records.append({"flow_steps": steps, "warmup_calls": 2, "samples": samples,
                        "median_model_wall_ms": float(np.median([x["model_wall_ms"] for x in samples])),
                        "p95_model_wall_ms": float(np.percentile([x["model_wall_ms"] for x in samples], 95)),
                        "median_observation_to_command_ms": float(np.median([x["observation_to_command_ms"] for x in samples])),
                        "p95_observation_to_command_ms": float(np.percentile([x["observation_to_command_ms"] for x in samples], 95)),
                        "median_model_gpu_ms": float(np.median([x["model_gpu_ms"] for x in samples]))})
    save_json(output / "latency_benchmark.json", records)
    return records


def advance_and_measure_hold(env, command, seconds, hold_seconds):
    """Simulate an executed command in 20ms slices and measure continuous goal dwell."""
    remaining = max(0.0, float(seconds))
    while remaining > 1e-9:
        dt = min(0.02, remaining)
        env.advance(command, seconds=dt)
        if env.distance < 0.4 and np.linalg.norm(env.data.qvel[:2]) < 0.25:
            hold_seconds += dt
        else:
            hold_seconds = 0.0
        remaining -= dt
    return hold_seconds


def rollout_sweep(experiment, seeds, output, horizon_seconds, video_seeds):
    env, policy = experiment.env, experiment.policy
    episode_rows, summary_rows = [], []
    timeline_path = output / "speed_sweep_timeline.jsonl"
    with timeline_path.open("w", encoding="utf-8") as timeline:
        for flow_steps in FLOW_STEPS:
            writer = imageio.get_writer(output / f"speed_{flow_steps}_steps_demo.mp4", fps=5)
            mode_rows = []
            for seed in seeds:
                for requested, requested_color in enumerate(COLORS):
                    env.reset(seed, target=requested)
                    initial_red = float(np.linalg.norm(env.goals[0]-env.data.qpos[:2]))
                    initial_blue = float(np.linalg.norm(env.goals[1]-env.data.qpos[:2]))
                    initial_requested = (initial_red, initial_blue)[requested]
                    initial_other = (initial_blue, initial_red)[requested]
                    prior_command = np.zeros(3, dtype=np.float32)
                    hold_seconds = 0.0
                    inference_wall, inference_gpu, observation_wall = [], [], []
                    episode_start = float(env.data.time)
                    first_video = seed in video_seeds
                    tick_index = 0
                    while float(env.data.time)-episode_start < horizon_seconds:
                        if env.fallen:
                            break
                        t = time.perf_counter()
                        image = env.image()
                        image_ms = (time.perf_counter()-t)*1000
                        state = env.state()
                        batch_start = time.perf_counter()
                        batch = experiment.prepare(image, state, requested)
                        prep_ms = (time.perf_counter()-batch_start)*1000
                        noise = experiment.noise(seed, tick_index)
                        predicted_chunk, command, wall_ms, gpu_ms = experiment.predict(batch, noise, flow_steps)
                        total_ms = image_ms+prep_ms+wall_ms
                        inference_wall.append(wall_ms); inference_gpu.append(gpu_ms); observation_wall.append(total_ms)

                        # During model compute the real robot keeps executing the previous command.
                        # Replay that delay in simulated time, then apply the newly returned action.
                        hold_seconds = advance_and_measure_hold(env, prior_command, total_ms/1000, hold_seconds)
                        if not env.fallen:
                            hold_seconds = advance_and_measure_hold(env, command, CONTROL_SECONDS, hold_seconds)
                        prior_command = command
                        distance_red = float(np.linalg.norm(env.goals[0]-env.data.qpos[:2]))
                        distance_blue = float(np.linalg.norm(env.goals[1]-env.data.qpos[:2]))
                        distance_requested, distance_other = ((distance_red, distance_blue) if requested == 0
                                                               else (distance_blue, distance_red))
                        speed = float(np.linalg.norm(env.data.qvel[:2]))
                        success = hold_seconds >= 1.0
                        row = {"flow_steps": flow_steps, "seed": seed, "requested_color": requested_color,
                               "ground_truth_original_target": COLORS[env.target], "tick": tick_index,
                               "sim_time_s": float(env.data.time), "instruction": f"Walk to the {requested_color} marker and stop.",
                               "command_forward_mps": float(command[0]), "command_lateral_mps": float(command[1]),
                               "predicted_action_chunk_normalized": predicted_chunk.tolist(),
                               "command_yaw_rps": float(command[2]), "distance_red_m": distance_red,
                               "distance_blue_m": distance_blue, "distance_requested_m": distance_requested,
                               "distance_other_m": distance_other, "base_speed_mps": speed,
                               "image_render_ms": image_ms, "input_prepare_and_transfer_ms": prep_ms,
                               "model_wall_ms": wall_ms, "model_gpu_ms": gpu_ms,
                               "observation_to_command_ms": total_ms,
                               "simulated_previous_command_delay_s": total_ms/1000,
                               "within_goal_hold_s": hold_seconds, "success": success, "fallen": env.fallen}
                        timeline.write(json.dumps(row)+"\n")
                        if first_video and tick_index % 2 == 0:
                            writer.append_data(image_panel(env, requested, requested_color, flow_steps,
                                                           tick_index, command, wall_ms))
                        tick_index += 1
                        if success or env.fallen:
                            break
                    distance_red = float(np.linalg.norm(env.goals[0]-env.data.qpos[:2]))
                    distance_blue = float(np.linalg.norm(env.goals[1]-env.data.qpos[:2]))
                    distance_requested, distance_other = ((distance_red, distance_blue) if requested == 0
                                                           else (distance_blue, distance_red))
                    episode = {"flow_steps": flow_steps, "seed": seed, "requested_color": requested_color,
                               "success": bool(hold_seconds >= 1.0), "fallen": bool(env.fallen),
                               "final_distance_requested_m": distance_requested,
                               "final_distance_other_m": distance_other,
                               "initial_distance_requested_m": initial_requested,
                               "initial_distance_other_m": initial_other,
                               "progress_to_requested_m": initial_requested-distance_requested,
                               "progress_to_other_m": initial_other-distance_other,
                               "simulated_duration_s": float(env.data.time)-episode_start,
                               "decision_count": tick_index,
                               "mean_prediction_wall_ms": float(np.mean(inference_wall)) if inference_wall else None,
                               "p95_prediction_wall_ms": float(np.percentile(inference_wall, 95)) if inference_wall else None,
                               "mean_prediction_gpu_ms": float(np.mean(inference_gpu)) if inference_gpu else None,
                               "mean_observation_to_command_ms": float(np.mean(observation_wall)) if observation_wall else None,
                               "effective_prediction_hz": 1000/float(np.mean(inference_wall)) if inference_wall else None,
                               "max_control_budget_ms": CONTROL_SECONDS*1000}
                    episode_rows.append(episode); mode_rows.append(episode)
                    save_json(output / "speed_sweep_episodes.json", episode_rows)
                    print(json.dumps(episode), flush=True)
            writer.close()
            summary_rows.append({"flow_steps": flow_steps, "episodes": len(mode_rows),
                                 "successes": sum(row["success"] for row in mode_rows),
                                 "success_rate": float(np.mean([row["success"] for row in mode_rows])),
                                 "falls": sum(row["fallen"] for row in mode_rows),
                                 "mean_final_distance_to_instruction_m": float(np.mean([row["final_distance_requested_m"] for row in mode_rows])),
                                 "mean_progress_to_instruction_m": float(np.mean([row["progress_to_requested_m"] for row in mode_rows])),
                                 "mean_progress_to_other_m": float(np.mean([row["progress_to_other_m"] for row in mode_rows])),
                                 "mean_prediction_wall_ms": float(np.mean([row["mean_prediction_wall_ms"] for row in mode_rows])),
                                 "p95_prediction_wall_ms": float(np.percentile([row["mean_prediction_wall_ms"] for row in mode_rows],95)),
                                 "mean_observation_to_command_ms": float(np.mean([row["mean_observation_to_command_ms"] for row in mode_rows])),
                                 "p95_observation_to_command_ms": float(np.percentile([row["mean_observation_to_command_ms"] for row in mode_rows],95)),
                                 "mean_gpu_ms": float(np.mean([row["mean_prediction_gpu_ms"] for row in mode_rows])),
                                 "mean_effective_prediction_hz": float(np.mean([row["effective_prediction_hz"] for row in mode_rows])),
                                 "mean_effective_observation_hz": float(np.mean([1000/row["mean_observation_to_command_ms"] for row in mode_rows]))})
            save_json(output / "speed_sweep_summary.json", summary_rows)
    return episode_rows, summary_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", required=True)
    parser.add_argument("--output", default="/kaggle/working/inference-results")
    parser.add_argument("--probe-seeds", type=int, default=12)
    parser.add_argument("--rollout-seeds", type=int, default=6)
    parser.add_argument("--rollout-seconds", type=float, default=12)
    parser.add_argument("--latency-repeats", type=int, default=12)
    args = parser.parse_args()
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    error_file = output / "error.txt"
    error_file.unlink(missing_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(7); np.random.seed(7)
    try:
        print("STAGE: load matching G1 and pretrained SmolVLA base", flush=True)
        env = Navigation(render=True)
        policy, norm, provenance = load_policy(args.artifacts)
        experiment = InferenceExperiment(env, policy, norm)
        metadata = {"experiment": "paired language intervention + inference step speed/behavior sweep",
                    "source_checkpoint_step": 3000, "base_model_revision": provenance["smolvla_revision"],
                    "unitree_revision": UNITREE_REVISION, "gpu": torch.cuda.get_device_name(),
                    "flow_steps": list(FLOW_STEPS), "matched_noise": True,
                    "paired_probe_seeds": list(range(10000,10000+args.probe_seeds)),
                    "rollout_seeds": list(range(20000,20000+args.rollout_seeds)),
                    "both_requested_colors_tested_per_layout": True,
                    "closed_loop_latency_model": "previous command held during measured observation-to-command latency; returned command then applied for 0.2 simulated seconds",
                    "success": "within 0.4m and base speed below 0.25m/s continuously for 1 simulated second",
                    "inference_latency_measurement": "model wall/GPU and observation render+prepare+model; excludes rendering overlay and physics integration",
                    "limitations": "One checkpoint/training seed, six rollout layouts per color; offline simulated-delay approximation"}
        save_json(output / "experiment.json", metadata)
        print("STAGE: paired language intervention", flush=True)
        common_noise_probe(experiment, list(range(10000,10000+args.probe_seeds)), output)
        print("STAGE: static inference latency benchmark", flush=True)
        benchmark_latency(experiment, 30000, args.latency_repeats, output)
        print("STAGE: delayed closed-loop behavior sweep", flush=True)
        rollout_sweep(experiment, list(range(20000,20000+args.rollout_seeds)), output, args.rollout_seconds,
                      video_seeds={20000})
        save_json(output / "status.json", {"status": "complete"})
        error_file.unlink(missing_ok=True)
    except Exception:
        error_file.write_text(traceback.format_exc(), encoding="utf-8")
        save_json(output/"status.json", {"status": "failed; inspect error.txt"})
        raise
    finally:
        if "env" in locals() and env.renderer is not None:
            env.renderer.close()


if __name__ == "__main__":
    main()
