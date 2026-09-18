"""Build the private GPU Kaggle run from local sources, without credentials."""
import json
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--preflight-only", action="store_true")
args = parser.parse_args()
cells = []
def cell(kind, source):
    value = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        value.update(execution_count=None, outputs=[])
    cells.append(value)

cell("markdown", "# G1 SmolVLA navigation pilot\n\nPretrained Unitree walking controller + SmolVLA flow matching. "
     "Camera and language select red/blue goals. Fixed upper body, 12 controlled leg joints. "
     "160 teacher episodes, 3000 training updates, 12 held-out layouts and two ablations. "
     "Private GPU run; continues on Kaggle when the submitting computer shuts down. "
     "This is a pilot, not evidence of general humanoid control. See output metrics for actual performance.")
files = {name: (ROOT / name).read_text(encoding="utf-8") for name in ("vla/navigation.py", "vla/run.py")}
cell("code", "import os, sys, subprocess, json, traceback\nfrom pathlib import Path\n"
     "os.environ.update(MUJOCO_GL='egl', OMP_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false', HF_HUB_DISABLE_XET='1', USE_TF='0', USE_FLAX='0', HF_HUB_DOWNLOAD_TIMEOUT='120')\n"
     "ROOT = Path('/tmp/g1-vla')\nROOT.mkdir(exist_ok=True)\n"
     f"FILES = {files!r}\n"
     "for name, source in FILES.items():\n    path=ROOT/name\n    path.parent.mkdir(parents=True, exist_ok=True)\n    path.write_text(source)\n"
     "OUTPUT=Path('/kaggle/working/smolvla-results')\nOUTPUT.mkdir(exist_ok=True)\n"
     "subprocess.run(['nvidia-smi'], check=True)\n")
cell("code", "# Install only simulation/model dependencies; retain Kaggle's working CUDA torch stack.\n"
     "subprocess.run([sys.executable,'-m','pip','install','-q','lerobot==0.4.3','--no-deps'], check=True)\n"
     "subprocess.run([sys.executable,'-m','pip','install','-q','mujoco==3.3.7','transformers==4.57.1',"
     "'huggingface-hub==0.35.3','accelerate>=1.10,<2','draccus==0.10.0','einops>=0.8,<0.9',"
     "'diffusers==0.35.1','safetensors>=0.4.3,<1','num2words==0.5.14','imageio[ffmpeg]',"
     "'deepdiff>=7,<9','termcolor','gymnasium>=1.1,<2','pyserial==3.5','jsonlines==4.0.0','av>=15,<16','datasets>=4,<4.2'],check=True)\n"
     "subprocess.run([sys.executable,'-c','from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy; print(\"SmolVLA import OK\")'],check=True)\n"
     "vendor=ROOT/'vendor/unitree_rl_gym'\nvendor.parent.mkdir(exist_ok=True)\n"
     "subprocess.run(['git','clone','--filter=blob:none','--sparse','https://github.com/unitreerobotics/unitree_rl_gym.git',str(vendor)],check=True)\n"
     "subprocess.run(['git','-C',str(vendor),'checkout','276801e46c5d433564f24658bac64f254b7d2d4b'],check=True)\n"
     "subprocess.run(['git','-C',str(vendor),'sparse-checkout','set','--cone','deploy/pre_train/g1','resources/robots/g1_description'],check=True)\n"
     "(OUTPUT/'UNITREE_LICENSE.txt').write_text(subprocess.check_output(['git','-C',str(vendor),'show','HEAD:LICENSE'],text=True))\n"
     "(OUTPUT/'environment.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))\n")
cell("code", "# A subprocess isolates notebook imports from the simulation/GL/CUDA runtime.\n"
     "data_files=list(Path('/kaggle/input').rglob('demonstrations.npz'))\n"
     "assert len(data_files)==1, f'Expected one demonstration archive, found {data_files}'\n"
     "def run_stage(name, extra):\n"
     "    destination=OUTPUT/name\n    destination.mkdir(exist_ok=True)\n"
     "    with (destination/'run.log').open('w') as log:\n"
     "        process=subprocess.Popen([sys.executable,'-u','vla/run.py','--output',str(destination),'--data',str(data_files[0])]+extra,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)\n"
     "        for line in process.stdout:\n            print(line,end='',flush=True); log.write(line); log.flush()\n"
     "        return process.wait()\n"
     "result=run_stage('preflight',['--steps','2','--eval-episodes','1','--eval-horizon','3'])\n"
     "assert result==0, 'Preflight failed: inspect preflight/run.log and error.txt'\n"
     f"PREFLIGHT_ONLY={args.preflight_only!r}\n"
     "if not PREFLIGHT_ONLY: result=run_stage('training',[])\n"
     "OUTPUT=OUTPUT/('preflight' if PREFLIGHT_ONLY else 'training')\n"
     "print('Exit code:',result)\n"
     "if result: print((OUTPUT/'error.txt').read_text() if (OUTPUT/'error.txt').exists() else 'See run.log')\n")
cell("code", "from IPython.display import Video, display\n"
     "for name in ['teacher_demo.mp4','smolvla_demo.mp4']:\n"
     "    if (OUTPUT/name).exists(): display(Video(str(OUTPUT/name),embed=True))\n"
     "if (OUTPUT/'summary.json').exists(): print((OUTPUT/'summary.json').read_text())\n"
     "assert result == 0, 'Experiment failed; saved outputs and run.log remain available.'\n")
notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 4}
name = "unitree_g1_smolvla.ipynb"
(ROOT / "notebooks" / name).write_text(json.dumps(notebook, indent=1)+"\n", encoding="utf-8")
stage = ROOT / "dist/kaggle-vla"
stage.mkdir(parents=True, exist_ok=True)
(stage/name).write_text(json.dumps(notebook), encoding="utf-8")
(stage / "kernel-metadata.json").write_text(json.dumps({
    "id": "no1ceboy/unitree-g1-smolvla-baseline", "title": "Unitree G1 Smolvla Baseline", "code_file": name,
    "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
    "enable_internet": True, "dataset_sources": ["no1ceboy/g1-navigation-demonstrations"], "competition_sources": [], "kernel_sources": []}), encoding="utf-8")
print(stage)
