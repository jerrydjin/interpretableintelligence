"""Run ``ii action-circuit`` on Meta's DINO-WM Push-T model on a Modal T4, billed to your own Modal account.

    modal run scripts/modal_action_circuit.py::smoke              # T4, 15-min cap: 12 episodes, small transcoders
    modal run --detach scripts/modal_action_circuit.py::run       # T4, 1-hour cap: the pre-registered run
    modal run scripts/modal_action_circuit.py::fetch              # print results, save them locally

The model's code is jepa-wms at ``JEPAWMS_COMMIT``; its checkpoint and DINOv2 encoder download to the
Volume ``ii-vjepa2ac`` on first use. Push-T episodes are simulated inside the job with jepa-wms' own
simulator, so nothing is uploaded. Each function has a hard timeout, which caps the bill at about
0.6 USD per T4 hour at Modal's list price.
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
RESULTS = f"{VOL}/results/action-circuit"
JEPAWMS = "/opt/jepa-wms"
JEPAWMS_COMMIT = "13cf1d9c7e476f53c17714d2e0f1dc239a883ce0"
GPU = os.environ.get("II_MODAL_GPU", "T4")
HOURS = float(os.environ.get("II_MODAL_HOURS", "1"))

volume = modal.Volume.from_name("ii-vjepa2ac", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch==2.7.1", "torchvision==0.22.1", "pillow", "einops", "timm", "tensordict", "omegaconf", "pyyaml",
                 "ruamel.yaml", "matplotlib", "tqdm", "huggingface_hub", "lpips", "scipy", "decord", "h5py", "pandas",
                 "opencv-python-headless", "pymunk<7", "pygame", "shapely", "scikit-image", "gym")
    .run_commands(
        f"git clone -q https://github.com/facebookresearch/jepa-wms.git {JEPAWMS}",
        f"cd {JEPAWMS} && git checkout -q {JEPAWMS_COMMIT}",
    )
    .add_local_dir(
        str(REPO),
        "/repo",
        copy=True,
        ignore=[".git", ".venv", "runs", "clips", "node_modules", "demo-site", "demo-data", "target", "**/__pycache__"],
    )
    .run_commands("pip install -q /repo")
    .env({"HF_HOME": f"{VOL}/hf", "TORCH_HOME": f"{VOL}/torch", "JEPAWM_HOME": "/opt", "JEPAWM_LOGS": "/tmp/jepawm-logs",
          "JEPAWM_CKPT": "/tmp/jepawm-ckpt", "JEPAWM_DSET": "/tmp/jepawm-dset", "JEPAWM_OSSCKPT": "/tmp/jepawm-oss",
          "SDL_VIDEODRIVER": "dummy"})
)
app = modal.App("ii-action-circuit", image=image)


def _drop_heads() -> None:
    """The Push-T configs also load pixel and state decoders (one from a training-log path that is not
    published). The circuit test reads only the encoder and predictor, so drop the heads."""
    import glob

    import yaml

    def drop(d):
        if isinstance(d, dict):
            d.pop("heads_cfg", None)
            for v in d.values():
                drop(v)

    for p in glob.glob(f"{JEPAWMS}/configs/evals/simu_env_planning/pt/*/*.yaml"):
        cfg = yaml.safe_load(Path(p).read_text())
        drop(cfg)
        Path(p).write_text(yaml.safe_dump(cfg, sort_keys=False))


def _run(tag: str, *extra: str) -> dict:
    _drop_heads()
    dest = f"{RESULTS}/{tag}"
    cmd = ["ii", "action-circuit", "--out", dest, "--code-dir", JEPAWMS, *extra]
    print("$", " ".join(cmd), flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(proc.stdout[-20000:], flush=True)
    volume.commit()
    if proc.returncode:
        raise RuntimeError(f"action-circuit failed ({proc.returncode})")
    out = json.loads(Path(dest, "action_circuit.json").read_text())
    out["wall_s"] = time.time() - t0
    Path(dest, "action_circuit.json").write_text(json.dumps(out, indent=2))
    volume.commit()
    return out


@app.function(volumes={VOL: volume}, gpu=GPU, timeout=900, memory=32768)
def smoke_job() -> dict:
    return _run("smoke", "--episodes", "12", "--steps", "6", "--width", "512", "--k", "16", "--tc-steps", "200",
                "--max-tokens", "40000", "--random-sets", "4")


@app.function(volumes={VOL: volume}, gpu=GPU, timeout=int(HOURS * 3600), memory=49152)
def full_job() -> dict:
    return _run("full")


@app.function(volumes={VOL: volume}, timeout=300)
def read_job() -> dict:
    root = Path(RESULTS)
    return {d.name: json.loads((d / "action_circuit.json").read_text())
            for d in sorted(root.glob("*")) if (d / "action_circuit.json").exists()} if root.exists() else {}


def _report(results: dict) -> None:
    dest = Path(os.environ.get("II_CIRCUIT_LOCAL", "action-circuit-results"))
    dest.mkdir(parents=True, exist_ok=True)
    for name, r in results.items():
        (dest / f"{name}.json").write_text(json.dumps(r, indent=2) + "\n")
        print(f"{name}: verdict {r['verdict']} ({r['why']})  wall_s {r.get('wall_s')}")


@app.local_entrypoint()
def smoke() -> None:
    _report({"smoke": smoke_job.remote()})


@app.local_entrypoint()
def run() -> None:
    full_job.spawn()
    print("spawned action-circuit; fetch with ::fetch")


@app.local_entrypoint()
def fetch() -> None:
    _report(read_job.remote())
