"""RoboJEPA (Meta, arXiv 2610.10515) behind the same interface as V-JEPA 2-AC.

RoboJEPA is eight action-conditioned predictors, 22M to 8B parameters, trained on one frozen V-JEPA 2.1
ViT-G/384 encoder, each released with the checkpoints saved during training. On DROID it takes the same
7-D pose and 7-D action as V-JEPA 2-AC (``franka`` embodiment, gripper 0 open to 1 closed), zero-padded to
64, but one step is 0.8 s instead of 0.25 s and frames are 240 x 320 (the whole frame resized, not cropped).

Code and weights are Meta's (CC BY-NC-SA 4.0) and are not a dependency: the predictor is imported from a
checkout of github.com/facebookresearch/robo_jepa (``ROBOJEPA_COMMIT``) and the encoder architecture from a
checkout of github.com/facebookresearch/vjepa2. Both checkouts have top-level ``app`` and ``src`` packages, so
each is imported on its own and then removed from ``sys.modules``.
"""

from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from interpretableintelligence.adapters.vjepa2ac.model import IMAGENET_MEAN, IMAGENET_STD, ACWorldModel

ROBOJEPA_REPO = "https://github.com/facebookresearch/robo_jepa"
ROBOJEPA_COMMIT = "f93106f5f4a451fd526d51778aa8ab7c852eb824"
WEIGHTS = "https://dl.fbaipublicfiles.com/robojepa/wm"
# Meta's released files name the predictor ``model``.
PREDICTOR_KEYS = ("predictor", "model")
ENCODER_KEYS = ("target_encoder",)
ENCODER_URL = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitG_384.pt"
ENCODER_NAME = "vjepa2_1_vit_gigantic_384"
FRAME = (240, 320)
PATCH = 16
STEP_S = 0.8  # one model step: 12 frames of 15 fps DROID video
EMBODIMENT = "franka"
# The checkpoint the paper uses for its real-robot results, in thousands of training steps.
FINAL_STEP = {"22m": 150, "50m": 120, "100m": 150, "300m": 300, "1b": 300, "2b": 450, "4b": 300, "8b": 300}
PARAMS = {"22m": 22e6, "50m": 50e6, "100m": 100e6, "300m": 300e6, "1b": 1e9, "2b": 2e9, "4b": 4e9, "8b": 8e9}


def parse_checkpoint(name: str) -> tuple[str, int]:
    """``"2b"`` or ``"2b@50"`` to ``(size, step in thousands)``; the default step is ``FINAL_STEP``."""
    size, _, step = name.strip().lower().partition("@")
    if size not in FINAL_STEP:
        raise ValueError(f"unknown RoboJEPA size {size!r}; choose from {', '.join(FINAL_STEP)}")
    if step and not step.isdigit():
        raise ValueError(f"bad checkpoint {name!r}; write it as {size}@{FINAL_STEP[size]} (thousands of steps)")
    return size, int(step) if step else FINAL_STEP[size]


def checkpoint_name(size: str, step: int) -> str:
    return f"cooldown_{size}_{step}k.pth.tar"


def checkpoint_url(size: str, step: int) -> str:
    return f"{WEIGHTS}/wm-{size}/{checkpoint_name(size, step)}"


@contextmanager
def _checkout(path: Path | str):
    """Import from one of Meta's checkouts, hiding any other ``app``/``src`` package before and after."""

    def clash(name: str) -> bool:
        return name.split(".")[0] in ("app", "src", "evals")

    path = str(Path(path).resolve())
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if clash(k)}
    sys.path.insert(0, path)
    try:
        yield
    finally:
        sys.path.remove(path)
        for k in [k for k in sys.modules if clash(k)]:
            del sys.modules[k]
        sys.modules.update(saved)


def preprocess(frames: np.ndarray, size: tuple[int, int] = FRAME) -> torch.Tensor:
    """``[N, H, W, 3]`` uint8 frames to ``[N, 3, 1, h, w]``: the whole frame resized, one frame per image."""
    x = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=size, mode="bilinear", align_corners=False) / 255.0
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return ((x - mean) / std).unsqueeze(2)


@dataclass
class RoboJepaModel(ACWorldModel):
    """One RoboJEPA predictor (and optionally the shared encoder). Latents are ``[300, 1664]`` per frame.

    ``encoder`` may be None when the latents were computed before, which is how one encoding pass serves
    every size. ``view`` is the camera id (0 left, 1 right, 2 wrist)."""

    frame: tuple[int, int] = FRAME
    view: int = 0
    embodiment: int = 0
    io_dim: int = 64

    @property
    def grid(self) -> tuple[int, int]:
        return (self.frame[0] // self.patch, self.frame[1] // self.patch)

    def _autocast(self):
        """Half-precision weights still need autocast: Meta's rotary attention computes queries and keys in float32."""
        return torch.autocast(self.device.type, dtype=self.dtype if self.dtype != torch.float32 else None,
                              enabled=self.dtype != torch.float32)

    @torch.inference_mode()
    def encode_frames(self, frames: np.ndarray, prev: np.ndarray | None = None) -> torch.Tensor:
        if self.encoder is None:
            raise ValueError("this RoboJEPA model was loaded without its encoder")
        out = []
        for i in range(0, len(frames), self.encode_batch):
            weights = next(self.encoder.parameters(), None)
            x = preprocess(frames[i : i + self.encode_batch], self.frame).to(self.device)
            if weights is not None:
                x = x.to(weights.dtype)
            with self._autocast():
                h = self.encoder(x)
            out.append(F.layer_norm(h.float(), (h.shape[-1],)).cpu())
        return torch.cat(out)

    def _forward(self, z: torch.Tensor, actions: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """``z [B, P, D]``, ``actions`` and ``states [B, 7]``, all on the device, to the next latent ``[B, P, D]``."""
        b = len(z)
        h, w = self.grid
        pad = (0, self.io_dim - actions.shape[-1])
        dtype = next(self.predictor.parameters()).dtype
        with self._autocast():
            y = self.predictor(
                z.reshape(b, 1, 1, h, w, -1).to(dtype),
                F.pad(actions, pad).unsqueeze(1).to(dtype),
                states=F.pad(states, pad).unsqueeze(1).to(dtype),
                view_map=torch.full((b, 1), self.view, dtype=torch.long, device=self.device),
                embodiment_ids=torch.full((b,), self.embodiment, dtype=torch.long, device=self.device),
            )[0]
        return y[:, -1].reshape(b, h * w, -1).float()

    @torch.inference_mode()
    def predict_next(self, z: torch.Tensor, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        if z.dim() != 3:
            raise ValueError("RoboJEPA is run from one context frame here: z must be [B, P, D]")
        out = []
        for i in range(0, len(z), self.predict_batch):
            sl = slice(i, i + self.predict_batch)
            out.append(self._forward(z[sl].to(self.device).float(), actions[sl].to(self.device).float(),
                                     states[sl].to(self.device).float()).cpu())
        return torch.cat(out)

    @torch.inference_mode()
    def energy(self, z: torch.Tensor, state: torch.Tensor, goal: torch.Tensor, actions: torch.Tensor, *,
               per_token: bool = False) -> torch.Tensor:
        zd = z.to(self.device).float().unsqueeze(0)
        gd = goal.to(self.device).float().unsqueeze(0)
        sd = state.to(self.device).float().view(1, -1)
        out = []
        for i in range(0, len(actions), self.predict_batch):
            ab = actions[i : i + self.predict_batch].to(self.device).float()
            n = len(ab)
            cost = (self._forward(zd.expand(n, -1, -1), ab, sd.expand(n, -1)) - gd).abs().mean(dim=-1)
            out.append((cost if per_token else cost.mean(dim=-1)).cpu())
        return torch.cat(out)


def _strip(sd: dict) -> dict:
    return {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}


def load_encoder(device: torch.device | str, *, vjepa2_dir: Path | str, checkpoint: Path | str,
                 dtype: torch.dtype = torch.float32) -> nn.Module:
    """The frozen V-JEPA 2.1 ViT-G/384 encoder every RoboJEPA size shares."""
    with _checkout(vjepa2_dir), _built_in(dtype):
        encoder, _ = torch.hub.load(str(vjepa2_dir), ENCODER_NAME, source="local", pretrained=False, verbose=False)
    state = torch.load(str(checkpoint), map_location="cpu", mmap=True, weights_only=False)
    encoder.load_state_dict(_strip(state["target_encoder"]), strict=True)
    return encoder.to(device=device, dtype=dtype).eval()


def fetch_weights(url: str, dest: Path, keys: tuple[str, ...], say=print) -> Path:
    """Download one of Meta's checkpoints to ``dest`` and keep only the first of ``keys`` it has (drops optimizer state
    and unused networks)."""
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = dest.with_name(dest.name + ".download")
    part = dest.with_name(dest.name + ".part")
    try:
        say(f"     downloading {url}")
        torch.hub.download_url_to_file(url, str(raw), progress=False)
        state = torch.load(str(raw), map_location="cpu", mmap=True, weights_only=False)
        key = next((k for k in keys if k in state), None)
        if key is None:
            raise ValueError(f"{url} has none of {', '.join(keys)}, only {', '.join(map(str, state))}")
        torch.save({key: {k: v.clone() for k, v in state[key].items()}}, part)
        del state
        part.rename(dest)
    finally:
        raw.unlink(missing_ok=True)
        part.unlink(missing_ok=True)
    say(f"     kept {dest.stat().st_size / 1e9:.1f} GB in {dest}")
    return dest


def _weight_dtype(device: torch.device) -> torch.dtype:
    """Half precision on Apple GPUs, where the 1.8B encoder and the 2B predictor in float32 are 7 to 8 GB each."""
    return torch.float16 if device.type == "mps" else torch.float32


@contextmanager
def _built_in(dtype: torch.dtype):
    """Create modules directly in ``dtype``: building the 1.8B encoder in float32 first would need twice the memory."""
    before = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(before)


def encoder_only(device: torch.device | str, *, vjepa2_dir: Path | str, checkpoint: Path | str) -> RoboJepaModel:
    """The shared encoder with no predictor, to encode frames once. bfloat16 autocast on a GPU, as in Meta's eval."""
    device = torch.device(device)
    return RoboJepaModel(encoder=load_encoder(device, vjepa2_dir=vjepa2_dir, checkpoint=checkpoint, dtype=_weight_dtype(device)), predictor=nn.Identity(),
                         device=device, dtype=torch.bfloat16 if device.type == "cuda" else _weight_dtype(device), name="robojepa-encoder")


def load_predictor(size: str, step: int, device: torch.device | str, *, code_dir: Path | str,
                   checkpoint: Path | str | None = None, random_predictor: bool = False, seed: int = 0,
                   encoder: nn.Module | None = None, config: dict | None = None,
                   dtype: torch.dtype | None = None) -> RoboJepaModel:
    """One predictor from Meta's checkout at ``code_dir``. ``random_predictor`` keeps the seeded initialisation."""
    device = torch.device(device)
    if config is None:
        config = json.loads(Path(code_dir, "configs", "released", f"wm-{size}", "config.json").read_text())
    config = {k: v for k, v in config.items() if k != "encoder_version"}
    config |= {"attn_impl": "sdpa", "use_activation_checkpointing": False}
    if not config.get("encoder_layernorm", True):
        raise ValueError("this RoboJEPA config was trained without the encoder layer norm")
    config.setdefault("encoder_layernorm", True)
    dtype = _weight_dtype(device) if dtype is None else dtype
    with _checkout(code_dir), _built_in(dtype):
        from app.robo_jepa.robo_jepa.models.predictor import vit_predictor  # type: ignore[import-not-found]

        torch.manual_seed(seed)
        predictor = vit_predictor(**config)
    if not random_predictor:
        if checkpoint is None:
            raise ValueError("load_predictor needs a checkpoint (or random_predictor=True)")
        state = torch.load(str(checkpoint), map_location="cpu", mmap=True, weights_only=False)
        weights = next(state[k] for k in PREDICTOR_KEYS if k in state)
        missing, unexpected = predictor.load_state_dict(_strip(weights), strict=False)
        # Meta loads with strict=False. Fixed position tables may differ; a missing weight must not pass silently.
        trainable = {n for n, p in predictor.named_parameters() if p.requires_grad}
        lost = sorted(trainable & set(missing))
        if lost or unexpected:
            raise ValueError(f"checkpoint does not fit wm-{size}: missing {lost[:5]}, unexpected {list(unexpected)[:5]}")
    predictor.to(device=device, dtype=dtype).eval()
    name = f"robojepa-{size}@{step}k" + ("-random" if random_predictor else "")
    return RoboJepaModel(
        encoder=encoder, predictor=predictor, device=device, dtype=dtype, name=name,
        embodiment=list(config["embodiment_list"]).index(EMBODIMENT), io_dim=int(config["action_dim"]),
        frame=(config["grid_height"] * PATCH, config["grid_width"] * PATCH),
        info={"size": size, "step_k": step, "random_predictor": random_predictor,
              "parameters": int(sum(p.numel() for p in predictor.parameters()))},
    )
