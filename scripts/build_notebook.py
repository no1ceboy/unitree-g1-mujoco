"""Build a self-contained Kaggle notebook directly from the repository sources."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(profile="smoke"):
    cells = []
    def cell(kind, source):
        value = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
        if kind == "code":
            value.update(execution_count=None, outputs=[])
        cells.append(value)
    cell("markdown", "# Unitree G1 in MuJoCo\n\nPPO locomotion experiment. Enable **Internet**; select **CPU / no accelerator**. "
         "The smoke profile verifies training and MP4 export; it does not learn a walking gait. "
         "Switch PROFILE to `walk` for a longer experiment. The notebook embeds the repo source, "
         "so it also works when the GitHub repo is private. Robot assets are fetched from a pinned Menagerie revision.")
    cell("code", "import os, sys, subprocess, json\nfrom pathlib import Path\n"
         "os.environ['MUJOCO_GL'] = 'osmesa'\nos.environ['OMP_NUM_THREADS'] = '1'\n"
         "subprocess.run(['apt-get', 'update', '-qq'], check=True)\n"
         "subprocess.run(['apt-get', 'install', '-y', '-qq', 'libosmesa6', 'libgl1', 'git'], check=True)\n"
         "ROOT = Path('/tmp/g1-repo')\nROOT.mkdir(parents=True, exist_ok=True)\n")
    files = {name: (ROOT / name).read_text(encoding="utf-8") for name in
             ("experiment.py", "g1_env.py", "render_rollout.py", "requirements.txt", "model-lock.json",
              "scripts/fetch_model.py", "configs/smoke.json", "configs/walk.json")}
    cell("code", "# Generated from repository sources; regenerate using scripts/build_notebook.py.\n"
         f"FILES = {files!r}\n"
         "for name, source in FILES.items():\n"
         "    destination = ROOT / name\n    destination.parent.mkdir(parents=True, exist_ok=True)\n"
         "    destination.write_text(source, encoding='utf-8')\n"
         "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(ROOT / 'requirements.txt')], check=True)\n"
         "subprocess.run([sys.executable, 'scripts/fetch_model.py'], cwd=ROOT, check=True)")
    cell("code", f"PROFILE = {profile!r}  # 'smoke' or 'walk'\n"
         "STEPS = None  # Optional override, e.g. 1_000_000\n"
         "RESUME = None  # Optional prior run directory mounted under /kaggle/input\n"
         "OUTPUT = Path('/kaggle/working/g1-results')\n"
         "command = [sys.executable, '-u', 'experiment.py', '--config', f'configs/{PROFILE}.json', '--output', str(OUTPUT)]\n"
         "if STEPS is not None: command += ['--steps', str(STEPS)]\n"
         "if RESUME is not None: command += ['--resume', RESUME]\n"
         "subprocess.run(command, cwd=ROOT, check=True)")
    cell("code", "from IPython.display import Video, display, Image\n"
         "display(Video(str(OUTPUT / 'random_baseline.mp4'), embed=True))\n"
         "display(Video(str(OUTPUT / 'policy_demo.mp4'), embed=True))\n"
         "display(Image(filename=str(OUTPUT / 'learning_curve.png')))\n"
         "print((OUTPUT / 'metrics.json').read_text())")
    cell("code", "import shutil\n"
         "archive = shutil.make_archive('/kaggle/working/g1-demo', 'zip', OUTPUT)\n"
         "print('Download g1-demo.zip from the notebook Output tab:', archive)")
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python", "version": "3.11.0"}}, "nbformat": 4, "nbformat_minor": 4}
    destination = ROOT / "notebooks/unitree_g1_kaggle.ipynb"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["smoke", "walk"], default="smoke")
    print(build(parser.parse_args().profile))
