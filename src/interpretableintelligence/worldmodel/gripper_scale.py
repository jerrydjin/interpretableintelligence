"""``ii gripper-scale``: when does a robot world model start to see its own gripper?

``ii gripper-probe`` found V-JEPA 2-AC's goal score blind to the gripper: at moments where the gripper opens or
closes and the arm stays still, it preferred the right command 54% of the time. RoboJEPA is the same kind of
model at eight sizes on one frozen encoder, and its paper reports that models of 2B parameters or more keep the
gripper closed after a grasp. Because the encoder is shared, a difference between sizes comes from the predictor.

This runs ``ii gripper-probe``'s own events (same clips, same rule, same commands) through several RoboJEPA
checkpoints. Every frame is encoded once and the latents are reused. Per event it scores, at the real arm step,
the right gripper command, the wrong one and none. Per clip it also scores one large arm move against its
reverse: a model that gets the arm wrong too is broken or badly fed, not blind to the gripper.

Verdict, fixed before any real run, on ``prefers_correct`` with 95% intervals from resampling episodes, between
the smallest and the largest checkpoint: ``broken`` when the largest does not get the arm right (lower end at or
below 0.5); ``emerges`` when the largest has a lower end of at least ``SEES`` (0.65), the smallest does not, and
the paired difference has a lower end above 0; ``all_see`` when both reach it; ``blind`` when the largest has an
upper end below ``SEES``; ``mixed`` otherwise.

``notices`` is a second question with its own rule: does the largest model find the right gripper command better
than no gripper command, more often than the smallest does? It was written down on Dec 26 2026, after the first run
(119 events on ``droid_100``) suggested it, so it only counts on other episodes (``ii get-clips --new-episodes``).
Closings and openings count equally, so always answering "close" scores 0.5. ``yes`` needs all of these lower ends:
the largest above 0.5 for the right command against none and against the wrong one, and the paired difference in the
first above 0; ``broken`` when the largest gets the arm wrong or an untrained control passes 0.5; else ``unclear``.

Offline, on recorded video; never a finding.
"""

from __future__ import annotations

import gc
import hashlib
import json
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from interpretableintelligence.adapters.vjepa2ac.model import ACWorldModel, poses_to_diff
from interpretableintelligence.worldmodel.action_effects import Trajectory
from interpretableintelligence.worldmodel.gripper_probe import find_events
from interpretableintelligence.worldmodel.plan_probe import GRIP_MAX, MAXNORM, _boot

SCHEMA = "gripper-scale/v1"
SEES = 0.65
MIN_ARM_M = 0.05  # an arm move worth scoring, over one model step
MAX_ARM_GRIP = 0.05  # with the gripper left alone
N_BOOT = 2000


def arm_moves(states: np.ndarray, gap: int) -> list[tuple[int, int]]:
    """The largest arm move of a trajectory over ``gap`` ticks with the gripper still, if it is large enough."""
    if len(states) <= gap:
        return []
    dist = np.linalg.norm(states[gap:, :3] - states[:-gap, :3], axis=1)
    grip = np.abs(states[gap:, 6] - states[:-gap, 6])
    dist = np.where(grip <= MAX_ARM_GRIP, dist, 0.0)
    t = int(np.argmax(dist))
    return [(t, t + gap)] if dist[t] >= MIN_ARM_M else []


def collect(trajectories: list[Trajectory], *, arm_gap: int) -> list[dict]:
    """The gripper events and arm moves to score, without any model."""
    items = []
    for i, tr in enumerate(trajectories):
        for kind, pairs in (("gripper", find_events(tr.states)), ("arm", arm_moves(tr.states, arm_gap))):
            items += [{"kind": kind, "traj": i, "clip_id": tr.clip_id, "episode": tr.episode, "before": b, "after": a}
                      for b, a in pairs]
    return items


def encode(model: ACWorldModel, trajectories: list[Trajectory], items: list[dict]) -> dict[tuple[int, int], torch.Tensor]:
    """Latents of every frame the items use, each encoded once."""
    keys = sorted({(it["traj"], it[k]) for it in items for k in ("before", "after")})
    if not keys:
        return {}
    z = model.encode_frames(np.stack([trajectories[i].frames[t] for i, t in keys]))
    return dict(zip(keys, z, strict=True))


def fingerprint(trajectories: list[Trajectory], items: list[dict]) -> str:
    """Identifies the exact frames behind a latent cache, so a cache from other clips is never reused."""
    h = hashlib.sha256()
    for i, t in sorted({(it["traj"], it[k]) for it in items for k in ("before", "after")}):
        h.update(f"{i}:{t}:{trajectories[i].clip_id}".encode())
        h.update(np.ascontiguousarray(trajectories[i].frames[t]).tobytes())
    return h.hexdigest()


def save_latents(path: Path, latents: dict, key: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({f"{i}:{t}": z.contiguous() for (i, t), z in latents.items()}, str(path), metadata={"frames": key})


def read_latents(path: Path, key: str) -> dict:
    with safe_open(str(path), framework="pt") as f:
        if (f.metadata() or {}).get("frames") != key:
            raise ValueError(f"{path} holds latents of other frames; delete it or pass another --latents file")
        return {tuple(int(x) for x in k.split(":")): f.get_tensor(k) for k in f.keys()}


def commands(kind: str, s0: np.ndarray, s1: np.ndarray) -> np.ndarray:
    """``[3, 7]``: the right command, the wrong one, and the one that leaves this part alone."""
    cand = np.zeros((3, 7), dtype=np.float32)
    if kind == "arm":
        real = poses_to_diff(np.stack([s0, s1]))[0]
        cand[0, :6] = real[:6]
        cand[1, :6] = -real[:6]
        return cand
    sign = 1.0 if s1[6] > s0[6] else -1.0
    cand[:, :3] = np.clip(s1[:3] - s0[:3], -MAXNORM, MAXNORM)
    cand[0, 6] = sign * GRIP_MAX
    cand[1, 6] = -sign * GRIP_MAX
    return cand


def score(model: ACWorldModel, trajectories: list[Trajectory], items: list[dict], latents: dict) -> list[dict]:
    records = []
    for it in items:
        states = trajectories[it["traj"]].states
        s0, s1 = states[it["before"]], states[it["after"]]
        z0, z1 = latents[(it["traj"], it["before"])], latents[(it["traj"], it["after"])]
        right, wrong, none = model.energy(z0, torch.from_numpy(s0), z1, torch.from_numpy(commands(it["kind"], s0, s1))).tolist()
        records.append({**{k: it[k] for k in ("kind", "clip_id", "episode", "before", "after")},
                        "closing": bool(s1[6] > s0[6]), "e_right": right, "e_wrong": wrong, "e_none": none,
                        "copy": float((z0 - z1).abs().mean()), "prefers_correct": right < wrong, "beats_none": right < none,
                        "gap_rel": (wrong - right) / none if none else float("nan")})
    return records


def _free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _mean(key: str) -> Callable[[list[dict]], float]:
    return lambda rs: float(np.mean([r[key] for r in rs])) if rs else float("nan")


def summarize(records: list[dict], *, n_boot: int, seed: int) -> dict:
    out = {}
    for kind in ("gripper", "arm"):
        rs = [r for r in records if r["kind"] == kind]
        out[kind] = {"n": len(rs), "episodes": len({r["episode"] for r in rs}),
                     **{k: _boot(rs, _mean(k), n_boot=n_boot, seed=seed) for k in ("prefers_correct", "beats_none", "gap_rel")},
                     "beats_copy": float(np.mean([r["e_right"] < r["copy"] for r in rs])) if rs else float("nan")}
    grip = [r for r in records if r["kind"] == "gripper"]
    out["gripper"]["closing"] = _mean("prefers_correct")([r for r in grip if r["closing"]])
    out["gripper"]["opening"] = _mean("prefers_correct")([r for r in grip if not r["closing"]])
    return out


def paired(small: list[dict], large: list[dict], *, n_boot: int, seed: int) -> dict:
    """``prefers_correct`` of ``large`` minus ``small`` on the same gripper events."""
    rows = [{"episode": a["episode"], "d": float(b["prefers_correct"]) - float(a["prefers_correct"])}
            for a, b in zip(small, large, strict=True) if a["kind"] == "gripper"]
    return _boot(rows, _mean("d"), n_boot=n_boot, seed=seed)


def _balanced(key: str) -> Callable[[list[dict]], float]:
    """The mean of the closing and the opening rate, so a model that always prefers one of them scores 0.5."""
    return lambda rs: (_mean(key)([r for r in rs if r["closing"]]) + _mean(key)([r for r in rs if not r["closing"]])) / 2


def notices(small: list[dict], large: list[dict], arm: dict, controls: list[list[dict]], *, n_boot: int, seed: int) -> dict:
    """The second rule (module docstring), on records of the same events. ``arm`` is the largest model's arm score."""
    def boot(rs: list[dict], key: str) -> dict:
        return _boot(rs, _balanced(key), n_boot=n_boot, seed=seed)

    small, large, *controls = ([r for r in rs if r["kind"] == "gripper"] for rs in (small, large, *controls))
    diff = [{**b, "d": float(b["beats_none"]) - float(a["beats_none"])} for a, b in zip(small, large, strict=True)]
    out = {"smallest": boot(small, "beats_none"), "largest": boot(large, "beats_none"), "difference": boot(diff, "d"),
           "largest_right_over_wrong": boot(large, "prefers_correct"), "untrained": [boot(c, "beats_none") for c in controls]}
    if not all(np.isfinite(x["lo"]) for x in (out["largest"], out["difference"], out["largest_right_over_wrong"], arm)):
        answer = "insufficient_data"
    elif arm["lo"] <= 0.5 or any(c["lo"] > 0.5 for c in out["untrained"]):
        answer = "broken"
    else:
        passed = out["largest"]["lo"] > 0.5 and out["largest_right_over_wrong"]["lo"] > 0.5 and out["difference"]["lo"] > 0
        answer = "yes" if passed else "unclear"
    return {"answer": answer, **out}


def verdict(small: dict, large: dict, diff: dict) -> str:
    s, g, arm = small["gripper"]["prefers_correct"], large["gripper"]["prefers_correct"], large["arm"]["prefers_correct"]
    if not all(np.isfinite(x["lo"]) for x in (s, g, arm)):
        return "insufficient_data"
    if arm["lo"] <= 0.5:
        return "broken"
    if g["lo"] >= SEES:
        if s["lo"] >= SEES:
            return "all_see"
        return "emerges" if diff["lo"] > 0 else "mixed"
    return "blind" if g["hi"] < SEES else "mixed"


def run_gripper_scale(encoder: Callable[[], ACWorldModel], predictors: Iterable[Callable[[], ACWorldModel]],
                      trajectories: list[Trajectory], out_dir: Path, *, step_s: float, fps: float, n_boot: int = N_BOOT,
                      seed: int = 0, latents_file: Path | None = None, say=print) -> dict:
    """Score every predictor, smallest first. Each entry of ``predictors`` loads one, so only one is in memory.

    ``encoder`` loads the shared encoder; it is not called when ``latents_file`` already holds these frames.
    A predictor whose ``info["random_predictor"]`` is set is reported as a control and takes no part in the verdict.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = collect(trajectories, arm_gap=max(1, round(step_s * fps)))
    say(f"     {sum(i['kind'] == 'gripper' for i in items)} gripper events, {sum(i['kind'] == 'arm' for i in items)} arm moves")
    key = fingerprint(trajectories, items)
    if latents_file is not None and Path(latents_file).exists():
        latents = read_latents(Path(latents_file), key)
    else:
        model = encoder()
        latents = encode(model, trajectories, items)
        del model
        _free()
        if latents_file is not None:
            save_latents(Path(latents_file), latents, key)
    say(f"     {len(latents)} frames encoded")
    models, records = [], []
    for load in predictors:
        model = load()
        recs = score(model, trajectories, items, latents)
        row = {"model": model.name, "info": model.info, **summarize(recs, n_boot=n_boot, seed=seed)}
        models.append(row)
        records.append(recs)
        g, a = row["gripper"]["prefers_correct"], row["arm"]["prefers_correct"]
        say(f"     {model.name:26s} gripper {g['value']:.2f} [{g['lo']:.2f}, {g['hi']:.2f}]  arm {a['value']:.2f} [{a['lo']:.2f}, {a['hi']:.2f}]")
        del model
        _free()
    real = [i for i, m in enumerate(models) if not m["info"].get("random_predictor")]
    result = {"schema": SCHEMA, "seed": seed, "n_boot": n_boot,
              "rules": {"sees": SEES, "min_arm_m": MIN_ARM_M, "grip_command": GRIP_MAX, "step_s": step_s, "fps": fps},
              "verdict": "insufficient_data", "models": models,
              "records": {m["model"]: r for m, r in zip(models, records, strict=True)}}
    if len(real) >= 2:
        lo, hi = real[0], real[-1]
        result["largest_minus_smallest"] = paired(records[lo], records[hi], n_boot=n_boot, seed=seed)
        result["verdict"] = verdict(models[lo], models[hi], result["largest_minus_smallest"])
        controls = [r for m, r in zip(models, records, strict=True) if m["info"].get("random_predictor")]
        result["notices"] = notices(records[lo], records[hi], models[hi]["arm"]["prefers_correct"], controls, n_boot=n_boot, seed=seed)
    (out_dir / "gripper_scale.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    return result
