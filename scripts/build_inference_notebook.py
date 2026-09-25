"""Package the paired-language and inference-speed study as a private Kaggle GPU notebook."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []


def add_cell(kind, source):
    cell = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


add_cell("markdown", "# SmolVLA inference lab: language sensitivity and speed\n\n"
         "Loads the trained 3,000-update checkpoint; it does not retrain. The paired probe holds the scene, "
         "camera, robot state and flow noise fixed while changing red/blue instructions. A four-point flow-step "
         "sweep measures latency and closed-loop navigation with both colors requested in each layout. During "
         "measured inference delay the previous walking command continues in simulation. Outputs include "
         "per-step commands and distances to both markers, timing breakdowns and videos with both robot and camera views.")
files = {name: (ROOT / name).read_text(encoding="utf-8") for name in
         ("vla/navigation.py", "vla/inference_lab.py")}
add_cell("code", "import os, sys, subprocess, json\nfrom pathlib import Path\n"
         "os.environ.update(MUJOCO_GL='egl', OMP_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false', HF_HUB_DISABLE_XET='1', USE_TF='0', USE_FLAX='0', HF_HUB_DOWNLOAD_TIMEOUT='120')\n"
         "ROOT=Path('/tmp/g1-inference-lab'); ROOT.mkdir(exist_ok=True)\n"
         f"FILES={files!r}\n"
         "for name,source in FILES.items():\n p=ROOT/name; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(source)\n"
         "OUTPUT=Path('/kaggle/working/inference-results'); OUTPUT.mkdir(exist_ok=True)\n"
         "checkpoints=list(Path('/kaggle/input').rglob('trained_expert.pt'))\n"
         "print('Mounted Kaggle inputs:', [str(p) for p in Path('/kaggle/input').iterdir()])\n"
         "assert len(checkpoints)==1, f'Expected one trained checkpoint, found {checkpoints}'\n"
         "ARTIFACTS=checkpoints[0].parent\n"
         "subprocess.run(['nvidia-smi'],check=True)\n")
add_cell("code", "subprocess.run([sys.executable,'-m','pip','install','-q','lerobot==0.4.3','--no-deps'],check=True)\n"
         "subprocess.run([sys.executable,'-m','pip','install','-q','mujoco==3.3.7','transformers==4.57.1',"
         "'huggingface-hub==0.35.3','accelerate>=1.10,<2','draccus==0.10.0','einops>=0.8,<0.9',"
         "'diffusers==0.35.1','safetensors>=0.4.3,<1','num2words==0.5.14','imageio[ffmpeg]',"
         "'deepdiff>=7,<9','termcolor','gymnasium>=1.1,<2','pyserial==3.5','jsonlines==4.0.0','av>=15,<16','datasets>=4,<4.2'],check=True)\n"
         "subprocess.run([sys.executable,'-c','from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy; print(\"SmolVLA import OK\")'],check=True)\n"
         "vendor=ROOT/'vendor/unitree_rl_gym'; vendor.parent.mkdir(exist_ok=True)\n"
         "subprocess.run(['git','clone','--filter=blob:none','--sparse','https://github.com/unitreerobotics/unitree_rl_gym.git',str(vendor)],check=True)\n"
         "subprocess.run(['git','-C',str(vendor),'checkout','276801e46c5d433564f24658bac64f254b7d2d4b'],check=True)\n"
         "subprocess.run(['git','-C',str(vendor),'sparse-checkout','set','--cone','deploy/pre_train/g1','resources/robots/g1_description'],check=True)\n"
         "(OUTPUT/'environment.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))\n")
add_cell("code", "command=[sys.executable,'-u','vla/inference_lab.py','--artifacts',str(ARTIFACTS),'--output',str(OUTPUT)]\n"
         "with (OUTPUT/'run.log').open('w') as log:\n"
         " process=subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)\n"
         " for line in process.stdout:\n  print(line,end='',flush=True); log.write(line); log.flush()\n"
         " result=process.wait()\n"
         "print('Exit code:',result)\n"
         "if result and (OUTPUT/'error.txt').exists(): print((OUTPUT/'error.txt').read_text())\n"
         "assert result==0, 'Inference study failed; inspect error.txt and run.log.'")
add_cell("code", "from IPython.display import Video, display\n"
         "print((OUTPUT/'speed_sweep_summary.json').read_text())\n"
         "for steps in [10,5,3,1]:\n display(Video(str(OUTPUT/f'speed_{steps}_steps_demo.mp4'),embed=True))")
notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 4}
filename = "unitree_g1_smolvla_inference_lab.ipynb"
(ROOT / "notebooks" / filename).write_text(json.dumps(notebook, indent=1)+"\n", encoding="utf-8")
stage = ROOT / "dist/kaggle-inference-lab"
stage.mkdir(parents=True, exist_ok=True)
(stage / filename).write_text(json.dumps(notebook), encoding="utf-8")
(stage / "kernel-metadata.json").write_text(json.dumps({
    "id": "no1ceboy/unitree-g1-smolvla-inference-lab", "title": "Unitree G1 Smolvla Inference Lab",
    "code_file": filename, "language": "python", "kernel_type": "notebook", "is_private": True,
    "enable_gpu": True, "enable_internet": True, "dataset_sources": ["no1ceboy/g1-smolvla-trained-artifacts"],
    "competition_sources": [], "kernel_sources": []}), encoding="utf-8")
print(stage)
