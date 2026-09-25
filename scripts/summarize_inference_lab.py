"""Summarize the Kaggle SmolVLA inference lab and plot latency/behavior tradeoffs."""
import argparse
import json
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path, help="Downloaded inference-results directory")
    args = parser.parse_args()
    root = args.results
    latency = read_json(root / "latency_benchmark.json")
    paired = read_json(root / "paired_language_probe.json")
    rollouts = read_json(root / "speed_sweep_episodes.json")
    summaries = read_json(root / "speed_sweep_summary.json")
    language = {
        "scene_count": len(paired),
        "same_image_state_and_flow_noise": True,
        "mean_first_command_l2_delta": float(np.mean([row["red_blue_command_l2_delta"] for row in paired])),
        "median_first_command_l2_delta": float(np.median([row["red_blue_command_l2_delta"] for row in paired])),
        "mean_full_chunk_normalized_l2_delta": float(np.mean([row["red_blue_action_chunk_l2_delta"] for row in paired])),
        "mean_absolute_red_minus_blue_first_command_by_dimension": np.mean([
            np.abs(row["red_minus_blue_command"]) for row in paired
        ], axis=0).tolist(),
        "command_dimensions": ["forward_mps", "lateral_mps", "yaw_rps"],
    }
    with (root / "paired_commands.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["seed", "red_first_vx_mps", "red_first_vy_mps", "red_first_yaw_rps",
                  "blue_first_vx_mps", "blue_first_vy_mps", "blue_first_yaw_rps",
                  "command_l2_delta", "action_chunk_normalized_l2_delta"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in paired:
            red = row["by_instruction"]["red"]["first_command"]
            blue = row["by_instruction"]["blue"]["first_command"]
            writer.writerow({"seed": row["seed"], **{key: value for key, value in zip(fields[1:4], red)},
                             **{key: value for key, value in zip(fields[4:7], blue)},
                             "command_l2_delta": row["red_blue_command_l2_delta"],
                             "action_chunk_normalized_l2_delta": row["red_blue_action_chunk_l2_delta"]})
    speed = []
    for overall, measured in zip(summaries, latency):
        group = [row for row in rollouts if row["flow_steps"] == overall["flow_steps"]]
        margins = [row["progress_to_requested_m"] - row["progress_to_other_m"] for row in group]
        speed.append({
            "flow_steps": overall["flow_steps"],
            "episodes": overall["episodes"],
            "successes": overall["successes"],
            "falls": overall["falls"],
            "success_rate": overall["success_rate"],
            "median_image_render_ms": float(np.median([sample["image_render_ms"] for sample in measured["samples"]])),
            "median_model_ms": measured["median_model_wall_ms"],
            "p95_model_ms": measured["p95_model_wall_ms"],
            "median_observation_to_command_ms": measured["median_observation_to_command_ms"],
            "p95_observation_to_command_ms": measured["p95_observation_to_command_ms"],
            "mean_progress_to_requested_m": overall["mean_progress_to_instruction_m"],
            "mean_progress_to_other_m": overall["mean_progress_to_other_m"],
            "mean_requested_minus_other_progress_m": float(np.mean(margins)),
            "episodes_progressed_more_to_requested": int(sum(value > 0 for value in margins)),
        })
    report = {
        "status": read_json(root / "status.json")["status"],
        "checkpoint_step": read_json(root / "experiment.json")["source_checkpoint_step"],
        "gpu": read_json(root / "experiment.json")["gpu"],
        "language_probe": language,
        "speed_behavior": speed,
        "interpretation": [
            "The first predicted command changes very little when only red/blue language changes, under matched image, state, and flow noise.",
            "Fewer flow steps reduce model inference time substantially; rendered MuJoCo camera capture remains a large end-to-end cost in this Kaggle setup.",
            "Progress toward the requested and other marker is similar. This checkpoint does not yet show reliable color-conditioned navigation.",
            "The rollout sample has six layouts with each color requested (12 trials per setting), one model checkpoint, and one training seed.",
        ],
    }
    (root / "analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    flow = [row["flow_steps"] for row in speed]
    x = np.arange(len(flow))
    fig, (lat_ax, behavior_ax) = plt.subplots(2, 1, figsize=(9.2, 7.1), constrained_layout=True)
    lat_ax.plot(x, [row["median_image_render_ms"] for row in speed], "o-", label="Camera rendering")
    lat_ax.plot(x, [row["median_model_ms"] for row in speed], "o-", label="SmolVLA prediction")
    lat_ax.plot(x, [row["median_observation_to_command_ms"] for row in speed], "o-", label="Image to command")
    lat_ax.axhline(200, color="black", linestyle="--", linewidth=1, label="200 ms model budget")
    lat_ax.set_xticks(x, [str(n) for n in flow])
    lat_ax.set_xlabel("Flow-matching steps per prediction")
    lat_ax.set_ylabel("Median latency (ms)")
    lat_ax.set_title("Less flow computation speeds the model; simulator rendering remains costly")
    lat_ax.legend(ncol=2, fontsize=8)
    lat_ax.grid(axis="y", alpha=.25)

    width = .36
    desired = [row["mean_progress_to_requested_m"] for row in speed]
    other = [row["mean_progress_to_other_m"] for row in speed]
    behavior_ax.bar(x-width/2, desired, width, label="Progress toward requested marker")
    behavior_ax.bar(x+width/2, other, width, label="Progress toward other marker")
    for i, row in enumerate(speed):
        behavior_ax.text(i-width/2, desired[i]+.025, f"{row['successes']}/{row['episodes']} success", ha="center", va="bottom", fontsize=8)
    behavior_ax.set_xticks(x, [str(n) for n in flow])
    behavior_ax.set_xlabel("Flow-matching steps per prediction")
    behavior_ax.set_ylabel("Mean progress over 12 paired trials (m)")
    behavior_ax.set_title(f"Prompt sensitivity probe: mean red/blue first-command change = {language['mean_first_command_l2_delta']:.4f}")
    behavior_ax.legend(fontsize=8)
    behavior_ax.grid(axis="y", alpha=.25)
    fig.savefig(root / "speed_behavior_summary.png", dpi=170)
    plt.close(fig)

    readme = """# SmolVLA inference lab results

Start with `speed_behavior_summary.png` and the four `speed_*_steps_demo.mp4` videos. Each video shows the requested color, both marker distances, predicted velocity command, flow steps, and model latency.

`paired_language_probe.json` records, for 12 fixed scenes, the first command and all eight predicted commands for red and blue using the same image, proprioception, and flow noise. `paired_commands.csv` is the compact spreadsheet version. `red_blue_command_l2_delta` measures the first-command change in physical units; `red_blue_action_chunk_l2_delta` measures the whole chunk in normalized units.

`latency_benchmark.json` has repeated static-scene timings split into rendering, input preparation, model wall time, model GPU time, and total observation-to-command. The 200 ms budget applies to getting a model decision into the control loop. MuJoCo camera rendering is simulator overhead here; a physical camera has a different capture path.

`speed_sweep_summary.json` aggregates 12 trials per setting: six test layouts, with red and blue each requested. `speed_sweep_episodes.json` contains per-episode results. `speed_sweep_timeline.jsonl` contains each step's requested and other-marker distances, command, speed, observation/model timing, and simulated inference delay.

Progress means initial distance minus final distance, so positive values mean the robot got closer. The requested-versus-other progress difference is a useful rough preference check. Success additionally requires stopping within 0.4 m and below 0.25 m/s continuously for one simulated second. The small evaluation set and single training seed make these pilot results.

Run `python scripts/summarize_inference_lab.py runs/inference-lab/inference-results` from the repository root to regenerate `analysis.json` and the plot after downloading results.
"""
    (root / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
