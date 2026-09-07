"""Prepare, submit, check, or download a private Kaggle experiment."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "push", "status", "output"])
    parser.add_argument("--user", required=True)
    parser.add_argument("--slug", default="unitree-g1-mujoco-experiment")
    parser.add_argument("--profile", choices=["smoke", "walk"], default="smoke")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.user) or not re.fullmatch(r"[a-z0-9-]+", args.slug):
        parser.error("Invalid Kaggle username or slug")
    kernel = f"{args.user}/{args.slug}"
    stage = ROOT / "dist/kaggle"
    if args.action in ("prepare", "push"):
        subprocess.run([sys.executable, str(ROOT / "scripts/build_notebook.py"), "--profile", args.profile], check=True)
        stage.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "notebooks/unitree_g1_kaggle.ipynb", stage)
        metadata = {"id": kernel, "title": args.slug.replace("-", " ").title(), "code_file": "unitree_g1_kaggle.ipynb",
                    "language": "python", "kernel_type": "notebook", "is_private": True,
                    "enable_gpu": False, "enable_internet": True, "dataset_sources": [],
                    "competition_sources": [], "kernel_sources": []}
        (stage / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        if args.action == "prepare":
            print(stage)
            return
    executable = Path(sys.executable).parent / ("kaggle.exe" if sys.platform == "win32" else "kaggle")
    cli = str(executable) if executable.exists() else shutil.which("kaggle")
    if not cli:
        parser.error("Install the CLI first: python -m pip install kaggle")
    if args.action == "push":
        command = [cli, "kernels", "push", "-p", str(stage)]
    elif args.action == "status":
        command = [cli, "kernels", "status", kernel]
    else:
        command = [cli, "kernels", "output", kernel, "-p", str(ROOT / "runs/kaggle"),
                   "--file-pattern", r"^(g1-results/|g1-demo\.zip$)", "--page-size", "200", "--force"]
    subprocess.run(command, check=True, env={**os.environ, "PYTHONUTF8": "1"})


if __name__ == "__main__":
    main()
