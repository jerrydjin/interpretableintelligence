"""Run ``ii gripper-scale`` (RoboJEPA, 22M to 8B) on Modal, billed to your own Modal account.

    modal run scripts/modal_robojepa.py::prep --models 22m,300m,2b     # CPU: checkpoints onto the Volume
    modal run scripts/modal_robojepa.py::scale --max-clips 6           # GPU trial
    modal run scripts/modal_robojepa.py::scale                         # GPU: all clips

Uses the clips ``scripts/modal_vjepa2ac.py::prep`` wrote (100 DROID clips with arm poses, Volume ``ii-vjepa2ac``).
The checkpoints keep only the weights ``ii`` reads. Encoded frames are kept in ``results/<name>/`` on the Volume, so
more checkpoints on the same clips skip the encoder. ``II_MODAL_MINUTES`` (default 15) is the hard GPU timeout.
RoboJEPA's code and weights are Meta's, CC BY-NC-SA 4.0.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
VOL = "/vol"
CLIPS = f"{VOL}/clips/droid-h2"
WEIGHTS = f"{VOL}/robojepa"
RESULTS = f"{VOL}/results"
CODE = "/opt/robo_jepa"
VJEPA2 = "/opt/vjepa2"
ROBOJEPA_COMMIT = "f93106f5f4a451fd526d51778aa8ab7c852eb824"
VJEPA2_COMMIT = "204698b45b3712590f06245fbfba32d3be539812"
GPU = os.environ.get("II_MODAL_GPU", "A10G")
MINUTES = float(os.environ.get("II_MODAL_MINUTES", "15"))

volume = modal.Volume.from_name("ii-vjepa2ac", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch==2.7.1", "torchvision==0.22.1", "einops", "timm", "scipy")
    .run_commands(
        f"git clone -q https://github.com/facebookresearch/robo_jepa.git {CODE} && cd {CODE} && git checkout -q {ROBOJEPA_COMMIT}",
        f"git clone -q https://github.com/facebookresearch/vjepa2.git {VJEPA2} && cd {VJEPA2} && git checkout -q {VJEPA2_COMMIT}",
    )
    .add_local_dir(
        str(REPO),
        "/repo",
        copy=True,
        ignore=[".git", ".venv", "runs", "clips", "node_modules", "demo-site", "demo-data", "target", "**/__pycache__"],
    )
    .run_commands("pip install -q /repo")
)
app = modal.App("ii-robojepa", image=image)


@app.function(volumes={VOL: volume}, timeout=2400, cpu=2, memory=16384, max_containers=4)
def fetch_weights(url: str, name: str, key: str) -> dict:
    """Download one of Meta's checkpoints and keep only ``key`` (drops optimizer state and unused networks)."""
    import urllib.request

    import torch

    dest = Path(WEIGHTS, name)
    if dest.is_file():
        return {"name": name, "bytes": dest.stat().st_size, "cached": True}
    t0 = time.time()
    raw = f"/tmp/{name}"
    urllib.request.urlretrieve(url, raw)
    state = torch.load(raw, map_location="cpu", mmap=True, weights_only=False)
    keys = sorted(state)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    torch.save({key: {k: v.clone() for k, v in state[key].items()}}, part)
    part.rename(dest)
    volume.commit()
    return {"name": name, "raw_bytes": os.path.getsize(raw), "bytes": dest.stat().st_size, "keys": keys, "seconds": time.time() - t0}


@app.function(volumes={VOL: volume}, gpu=GPU, timeout=int(MINUTES * 60), cpu=2, memory=24576)
def scale_job(models: str, name: str, max_clips: int, control: str) -> dict:
    t0 = time.time()
    out = Path(RESULTS, name)
    latents = Path(RESULTS, "gripper-scale-latents", f"{max_clips or 'all'}.safetensors")
    cmd = ["ii", "gripper-scale", "--clips", CLIPS, "--out", str(out), "--models", models, "--code-dir", CODE, "--vjepa2-dir", VJEPA2,
           "--weights", WEIGHTS, "--latents", str(latents), "--control", control]
    if max_clips:
        cmd += ["--max-clips", str(max_clips)]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    volume.commit()
    result = json.loads((out / "gripper_scale.json").read_text())
    result["wall_s"] = time.time() - t0
    return result


@app.local_entrypoint()
def prep(models: str = "22m,300m,2b") -> None:
    from interpretableintelligence.adapters.robojepa import model as rj

    jobs = [(rj.ENCODER_URL, rj.ENCODER_URL.rsplit("/", 1)[-1], "target_encoder")]
    jobs += [(rj.checkpoint_url(*p), rj.checkpoint_name(*p), "predictor") for p in map(rj.parse_checkpoint, models.split(","))]
    for row in fetch_weights.starmap(jobs):
        print(json.dumps(row))


@app.local_entrypoint()
def scale(models: str = "22m,300m,2b", name: str = "gripper-scale", max_clips: int = 0, control: str = "300m", dest: str = ".") -> None:
    result = scale_job.remote(models, name, max_clips, control)
    Path(dest, f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print("verdict", result["verdict"], "in", round(result["wall_s"]), "s; wrote", Path(dest, f"{name}.json"))
