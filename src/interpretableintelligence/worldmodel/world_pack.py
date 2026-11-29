"""``ii export-world``: a static pack for the playground's robot tab (V-JEPA 2-AC on DROID clips).

The tab lets a visitor pick a DROID frame and see which SAE features of V-JEPA 2-AC's predictor light
up on which patches (the predictor's guess of the next moment, under the action the robot really
took), each feature shown by crops of the DROID frames where it fires most. The visitor can then press
an action button (``action_buttons.buttons``: stay, six moves, close and open gripper, plus what the
robot really did) and see where the guess changes against "stay", and which features change most.

Everything is worked out here, ahead of time, so the page is static: the model is several GB and has
no place in a browser. The SAE is read from ``--sae`` (for example the one ``ii action-buttons``
trained), so its feature ids match that check, whose verdict on these buttons was ``all_alike``.

Pack layout (``out``):

- ``pack.json``: model, grid, buttons, clips with their frame list, and every feature the tab shows
  (its gallery peak and up to ``N_CROPS`` crops), and ``always_on``, the features lit on nearly every frame.
- ``clips/<clip_id>.json``: per frame, ``lit`` (top features with a per-patch map, 0-255 against the
  feature's gallery peak) and ``buttons`` (per button: the per-patch change map, 0-255 against the
  largest change on that frame, its mean size, and the top features by mean change).
- ``frames/<clip_id>-<t>.jpg`` and ``crops/<feature>-<i>.jpg``.

Exploration only, never evidence; nothing here is a finding.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from interpretableintelligence import sae_batchtopk as sb
from interpretableintelligence.adapters.vjepa2ac.model import ACWorldModel, poses_to_diff
from interpretableintelligence.worldmodel.action_buttons import _token_latents, buttons
from interpretableintelligence.worldmodel.action_effects import Trajectory
from interpretableintelligence.worldmodel.gripper_sae import _blocks

FORMAT = "ii-world-pack"
VERSION = 1
N_LIT = 12
N_TOP = 5
N_CROPS = 3
CROP_PX = 96
FRAME_W = 480
ALWAYS_ON = 0.9
LABELS = {
    "real": "What it really did",
    "forward": "Forward",
    "back": "Back",
    "left": "Left",
    "right": "Right",
    "up": "Up",
    "down": "Down",
    "close": "Close gripper",
    "open": "Open gripper",
}


def _jpeg(image: np.ndarray, path: Path, *, width: int | None = None) -> None:
    """Write ``image`` (``[H, W, 3]`` uint8) as a JPEG through PyAV (already a dependency), ``width`` px wide."""
    import av

    h, w = image.shape[:2]
    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="rgb24")
    if width and width != w:
        frame = frame.reformat(width=width, height=max(1, round(h * width / w)))
    path.parent.mkdir(parents=True, exist_ok=True)
    out = av.open(str(path), "w", format="image2")
    try:
        stream = out.add_stream("mjpeg")
        stream.width, stream.height, stream.pix_fmt = frame.width, frame.height, "yuvj420p"
        stream.options = {"q:v": "4"}
        for packet in stream.encode(frame.reformat(format="yuvj420p")):
            out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    finally:
        out.close()


def crop_square(frame: np.ndarray, patch: int, grid: tuple[int, int], *, frac: float = 0.42) -> np.ndarray:
    """A square crop of ``frame`` centred on ``patch`` of the model's (squashed) grid, side ``frac`` of its height."""
    h, w = frame.shape[:2]
    gh, gw = grid
    row, col = divmod(int(patch), gw)
    cy, cx = (row + 0.5) * h / gh, (col + 0.5) * w / gw
    side = max(8, int(round(frac * h)))
    y0 = int(np.clip(round(cy - side / 2), 0, h - side))
    x0 = int(np.clip(round(cx - side / 2), 0, w - side))
    return frame[y0 : y0 + side, x0 : x0 + side]


def always_on(frames: list[dict], share: float = ALWAYS_ON) -> list[int]:
    """Features in the ``lit`` list of at least ``share`` of ``frames``: on everywhere, so they say little
    about any one frame. The page lists them apart."""
    from collections import Counter

    counts = Counter(item["id"] for fr in frames for item in fr["lit"])
    return sorted(i for i, c in counts.items() if frames and c / len(frames) >= share)


def _q(values: np.ndarray, scale: float) -> list[int]:
    if scale <= 0:
        return [0] * len(values)
    return np.clip(np.round(np.asarray(values, dtype=np.float64) / scale * 255), 0, 255).astype(int).tolist()


def _rows(model: ACWorldModel, tr: Trajectory, z: torch.Tensor, t: int, layer: int, w: dict, acts: np.ndarray):
    k = len(acts)
    return _token_latents(model, z[t].unsqueeze(0).expand(k, -1, -1), np.repeat(tr.states[t : t + 1], k, axis=0), acts, layer, w)


def run_world_pack(model: ACWorldModel, tab: list[Trajectory], gallery: list[Trajectory], sae_dir: Path, out_dir: Path, *,
                   layer: int | None = None, stride: int = 2, gallery_stride: int = 2, say=print) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    layer = len(_blocks(model)) if layer is None else layer
    sae_dir = Path(sae_dir)
    w = {key: v.to(model.device) for key, v in sb.load_tensors(sae_dir / "weights.safetensors").items()}
    grid = model.grid
    table = buttons()
    names = list(table)  # "stay" first
    pressed = [n for n in names if n != "stay"] + ["real"]

    clips_meta, clip_frames, used = [], {}, set()
    for tr in tab:
        z = model.encode_frames(tr.frames)
        real_acts = poses_to_diff(tr.states)
        frames = []
        for t in range(0, len(tr.states) - 1, stride):
            acts = np.concatenate([np.stack([table[n] for n in names]), real_acts[t : t + 1]]).astype(np.float32)
            h, f = _rows(model, tr, z, t, layer, w, acts)
            f_real = f[-1].numpy()  # [P, M]
            score = f_real.sum(0)
            lit_ids = [int(i) for i in np.argsort(-score)[:N_LIT] if score[i] > 0]
            lit = [{"id": i, "score": float(score[i]), "map": f_real[:, i]} for i in lit_ids]
            change = (h[1:] - h[:1]).norm(dim=-1).numpy()  # [buttons + real, P]
            v = f.mean(1).numpy()
            per_button = {}
            for j, name in enumerate(pressed):
                d = v[j + 1] - v[0]
                top = [int(i) for i in np.argsort(-np.abs(d))[:N_TOP]]
                per_button[name] = {"size": float(change[j].mean()), "map": change[j], "top": [[i, round(float(d[i]), 4)] for i in top]}
                used.update(top)
            used.update(lit_ids)
            img = f"frames/{tr.clip_id}-{t:03d}.jpg"
            _jpeg(tr.frames[t], out_dir / img, width=FRAME_W)
            frames.append({"t": t, "img": img, "lit": lit, "buttons": per_button,
                           "real_action": [round(float(x), 4) for x in real_acts[t]]})
        clip_frames[tr.clip_id] = frames
        clips_meta.append({"id": tr.clip_id, "episode": tr.episode, "task": tr.task, "file": f"clips/{tr.clip_id}.json",
                           "frames": [{"t": fr["t"], "img": fr["img"]} for fr in frames]})
        say(f"     tab clip {tr.clip_id}: {len(frames)} frames")

    ids = sorted(used)
    idx = torch.tensor(ids, dtype=torch.long)
    best: dict[int, list[tuple[float, int, int, int]]] = {i: [] for i in ids}  # value, gallery index, t, patch
    for g, tr in enumerate(gallery):
        z = model.encode_frames(tr.frames)
        real_acts = poses_to_diff(tr.states)
        ts = list(range(0, len(real_acts), gallery_stride))
        for s in range(0, len(ts), model.predict_batch):
            sel = ts[s : s + model.predict_batch]
            _, f = _token_latents(model, z[sel], tr.states[sel], real_acts[sel], layer, w)
            f = f[..., idx]  # [B, P, U]
            peak, patch = f.max(1)  # [B, U]
            for b, t in enumerate(sel):
                for u, i in enumerate(ids):
                    val = float(peak[b, u])
                    if val <= 0:
                        continue
                    lst = best[i]
                    same = [k for k, e in enumerate(lst) if e[1] == g]
                    if same:
                        if val > lst[same[0]][0]:
                            lst[same[0]] = (val, g, t, int(patch[b, u]))
                    else:
                        lst.append((val, g, t, int(patch[b, u])))
                    lst.sort(key=lambda e: -e[0])
                    del lst[N_CROPS:]
        say(f"     gallery clip {g + 1}/{len(gallery)} {tr.clip_id}")

    features = {}
    for i in ids:
        crops = []
        for c, (val, g, t, p) in enumerate(best[i]):
            src = f"crops/{i}-{c}.jpg"
            _jpeg(crop_square(gallery[g].frames[t], p, grid), out_dir / src, width=CROP_PX)
            crops.append({"src": src, "clip": gallery[g].clip_id, "t": t})
        features[str(i)] = {"max": best[i][0][0] if best[i] else 0.0, "crops": crops}

    for clip_id, frames in clip_frames.items():
        for fr in frames:
            for item in fr["lit"]:
                peak = features[str(item["id"])]["max"] or float(np.max(item["map"]))
                item["peak"] = round(float(np.max(item["map"])) / peak, 3) if peak > 0 else 0.0
                item["score"] = round(item["score"], 3)
                item["map"] = _q(item["map"], peak)
            top = max(float(np.max(b["map"])) for b in fr["buttons"].values())
            for b in fr["buttons"].values():
                b["map"] = _q(b["map"], top)
                b["size"] = round(b["size"], 4)
        (out_dir / "clips").mkdir(exist_ok=True)
        (out_dir / "clips" / f"{clip_id}.json").write_text(json.dumps({"frames": frames}, separators=(",", ":")) + "\n")

    sae_config = {}
    if (sae_dir / "config.json").is_file():
        sae_config = json.loads((sae_dir / "config.json").read_text())
    pack = {
        "format": FORMAT,
        "version": VERSION,
        "title": "V-JEPA 2-AC on DROID robot clips",
        "model": {"name": model.name, "layer": layer, "n_layers": len(_blocks(model)), "grid": {"h": grid[0], "w": grid[1]},
                  "info": model.info},
        "sae": {"n_latents": int(w["W_dec"].shape[0]), "k": sae_config.get("k"), "source": str(sae_dir)},
        "buttons": [{"id": n, "label": LABELS[n], "action": [round(float(x), 4) for x in table[n]] if n in table else None}
                    for n in ["real"] + pressed[:-1]],
        "clips": clips_meta,
        "features": features,
        "always_on": always_on([fr for frames in clip_frames.values() for fr in frames]),
        "stride": stride,
        "fps": 4,
        "credit": "Clips from DROID (Khazatsky et al.), CC BY 4.0, via the lerobot/droid_100 dataset.",
    }
    (out_dir / "pack.json").write_text(json.dumps(pack, separators=(",", ":")) + "\n")
    return pack
