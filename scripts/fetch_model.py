"""Fetch only Unitree G1 assets at the revision recorded in model-lock.json."""
import json
from pathlib import Path
import subprocess


def main():
    root = Path(__file__).resolve().parents[1]
    lock = json.loads((root / "model-lock.json").read_text(encoding="utf-8"))
    destination = root / "vendor/mujoco_menagerie"
    if not destination.exists():
        destination.mkdir(parents=True)
        subprocess.run(["git", "init", str(destination)], check=True)
        subprocess.run(["git", "-C", str(destination), "remote", "add", "origin", lock["repository"]], check=True)
    def git(*args):
        return subprocess.run(["git", "-C", str(destination), *args], check=True)
    git("sparse-checkout", "set", "unitree_g1")
    git("fetch", "--depth", "1", "--filter=blob:none", "origin", lock["revision"])
    git("checkout", "--detach", "FETCH_HEAD")
    print(f"G1 assets ready: {destination / 'unitree_g1'}")


if __name__ == "__main__":
    main()
