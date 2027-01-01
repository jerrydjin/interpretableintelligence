"""``ii camera-luck``: does the training seed decide which camera a robot policy reads?

Trains LeRobot's ACT several times on the same recordings with two cameras, changing only the seed, and asks which
camera each copy follows when the two disagree. No robot or simulator needed.

Method (fixed in this file before any real run):

* Data: a two-camera LeRobot dataset. Every ``HOLD``-th episode is held out and used for all measurements.
* Disagreement: for pairs of held-out moments o and m, camera A shows m while camera B still shows o, the other way
  round, and both show m. With d = answer(both m) - answer(both o), camera A's share is its Shapley part of d along d,
  over all pairs; B's share is the rest. 1 means the policy follows A only, 0 means B only. 95% interval from
  resampling the episodes of o. Also reported for each action dimension on its own.
* Gate: a seed counts only if its held-out error is at most ``GATE`` times that of always giving the average action.
* Verdict on the overall share of the seeds that pass the gate (at least ``MIN_SEEDS``):
  ``yes`` when the shares differ by at least ``YES_RANGE`` between the two extreme seeds, their intervals do not
  overlap and they lie on either side of 0.5; ``no`` when the range is below ``NO_RANGE`` or every interval lies on
  the same side of 0.5; ``unclear`` otherwise.
* Reported beside it, not part of the verdict: how many seeds read a dimension from one camera only (share at least
  ``ONE`` or at most 1 - ``ONE``), and the share early in training.

``--policy diffusion`` asks a second question on LeRobot's Diffusion Policy: does giving each camera its own picture
network (``use_separate_rgb_encoder_per_camera``, LeRobot's default) let the seed pick the camera? Every seed is trained
twice, with the setting on and off; all else is equal. Verdict (fixed before any real run): ``yes`` when the copies with
separate networks get ``yes`` by the rule above and the range of shares with one shared network is at most half as wide;
``no`` when the separate copies get ``no``, or the shared range is at least as wide as theirs; ``unclear`` otherwise, and
whenever fewer than ``MIN_SEEDS`` copies of either kind pass the gate. Answers are sampled with 10 deterministic DDIM
steps from the same starting noise for all four picture combinations, so only the pictures can move them.

By default the policy gets no joint numbers, so the cameras are its only source for where the arm is; ``--state`` adds
them, as LeRobot's default does. Offline: it measures actions on recorded frames, not success. Never a finding.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

HOLD = 5
GATE = 0.5
MIN_SEEDS = 6
YES_RANGE = 0.4
NO_RANGE = 0.2
ONE = 0.9
FIRST = 10  # actions of the chunk compared
RULE = (
    f"seeds whose held-out error is <= {GATE} of the average action's (at least {MIN_SEEDS}); yes: extreme shares >= "
    f"{YES_RANGE} apart, intervals disjoint, either side of 0.5; no: range < {NO_RANGE} or all intervals on one side of "
    "0.5; else unclear"
)
PAIR_RULE = (
    f"separate networks: {RULE}; yes: separate is yes and the shared range is at most half the separate range; no: separate "
    "is no or the shared range is at least as wide; else unclear"
)
DIFFUSION = {"horizon": 64, "n_obs_steps": 2, "n_action_steps": 32}  # LeRobot 0.7's defaults
IMAGENET = (torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225]))


@dataclass
class Settings:
    seeds: int = 8
    steps: int = 5000
    batch: int = 8
    lr: float = 1e-5  # LeRobot's ACT default, backbone included
    chunk: int = 100
    pairs: int = 256
    state: bool = False
    pretrained: bool = True
    small: bool = False  # a narrow network, for tests
    policy: str = "act"  # or "diffusion"
    shared: bool = False  # diffusion: one picture network for both cameras instead of one each


@dataclass
class Data:
    cameras: tuple[str, str]
    frames: torch.Tensor  # [2, N, 3, H, W] uint8
    state: torch.Tensor  # [N, S] normalised
    action: torch.Tensor  # [N, A] normalised
    episode: np.ndarray
    names: list[str]

    def __post_init__(self) -> None:
        change = np.flatnonzero(np.diff(self.episode)) + 1
        ends = np.r_[change, len(self.episode)]
        starts = np.r_[0, change]
        self.first, self.last = np.repeat(starts, ends - starts), np.repeat(ends - 1, ends - starts)
        order = np.unique(self.episode)
        self.held = np.isin(self.episode, order[HOLD - 1 :: HOLD])


def load(dataset: str, cameras: tuple[str, str] | None, cache: Path, height: int = 120, width: int = 160) -> Data:
    """Download a LeRobot v3 dataset's numbers and two cameras, shrink the frames once and keep them in ``cache``."""
    import av
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download

    def get(name: str) -> str:
        return hf_hub_download(dataset, name, repo_type="dataset")

    info = json.loads(Path(get("meta/info.json")).read_text())
    found = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    names = tuple(cameras or found[:2])
    if len(names) != 2 or not set(names) <= set(found):
        raise ValueError(f"need two cameras of {dataset}; it has {', '.join(found)}")
    files = sorted(HfApi().list_repo_files(dataset, repo_type="dataset"))
    table = pd.concat([pd.read_parquet(get(f)) for f in files if f.startswith("data/")]).sort_values("index")
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    views = []
    for name in names:
        kept = cache / f"{dataset.replace('/', '--')}-{name}-{height}x{width}.npy"
        if not kept.exists():
            rows = []
            for f in files:
                if f.startswith(f"videos/{name}/"):
                    with av.open(get(f)) as video:
                        video.streams.video[0].thread_type = "AUTO"
                        rows += [x.reformat(width, height, "rgb24", interpolation="AREA").to_ndarray() for x in video.decode(video=0)]
            np.save(kept, np.stack(rows))
        views.append(torch.from_numpy(np.load(kept)).permute(0, 3, 1, 2))
    if any(len(v) != len(table) for v in views):
        raise ValueError(f"{dataset}: {[len(v) for v in views]} video frames for {len(table)} rows")

    def norm(column: str) -> torch.Tensor:
        x = torch.from_numpy(np.stack(table[column].to_list())).float()
        return (x - x.mean(0)) / x.std(0).clamp(min=1e-3)

    dims = info["features"]["action"].get("names")
    action = norm("action")
    return Data(names, torch.stack(views), norm("observation.state"), action, table["episode_index"].to_numpy(),
                list(dims) if isinstance(dims, list) and len(dims) == action.shape[1] else [str(i) for i in range(action.shape[1])])


def build(data: Data, s: Settings):
    if s.policy == "diffusion":
        return _build_diffusion(data, s)
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    inputs = {f"observation.images.{i}": PolicyFeature(FeatureType.VISUAL, tuple(data.frames.shape[2:])) for i in (0, 1)}
    if s.state:
        inputs["observation.state"] = PolicyFeature(FeatureType.STATE, (data.state.shape[1],))
    small = {"dim_model": 32, "n_heads": 2, "dim_feedforward": 64, "n_encoder_layers": 1, "n_vae_encoder_layers": 1} if s.small else {}
    config = ACTConfig(input_features=inputs, output_features={"action": PolicyFeature(FeatureType.ACTION, (data.action.shape[1],))},
                       chunk_size=s.chunk, n_action_steps=s.chunk, device="cpu",
                       pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1" if s.pretrained else None, **small)
    return ACTPolicy(config)


def _build_diffusion(data: Data, s: Settings):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

    inputs = {f"observation.images.{i}": PolicyFeature(FeatureType.VISUAL, tuple(data.frames.shape[2:])) for i in (0, 1)}
    # LeRobot's Diffusion Policy needs a state entry; without ``state`` it is one number that is always 0.
    inputs["observation.state"] = PolicyFeature(FeatureType.STATE, (data.state.shape[1] if s.state else 1,))
    small = {"down_dims": (16, 32), "spatial_softmax_num_keypoints": 4} if s.small else {}
    return DiffusionPolicy(DiffusionConfig(
        input_features=inputs, output_features={"action": PolicyFeature(FeatureType.ACTION, (data.action.shape[1],))},
        use_separate_rgb_encoder_per_camera=not s.shared, noise_scheduler_type="DDIM", num_inference_steps=10, device="cpu",
        pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1" if s.pretrained else None, **DIFFUSION, **small))


def _range(data: Data) -> tuple[torch.Tensor, torch.Tensor]:
    """Centre and half width of each action number: diffusion works on [-1, 1]."""
    lo, hi = data.action.amin(0), data.action.amax(0)
    return (lo + hi) / 2, ((hi - lo) / 2).clamp(min=1e-3)


def _batch(data: Data, s: Settings, a, b, device) -> dict:
    """Camera 0 at moments ``a``, camera 1 at moments ``b``."""
    mean, std = (x.view(3, 1, 1).to(device) for x in IMAGENET)
    if s.policy == "diffusion":  # the frame before (or the episode's first) and the current one
        a, b = (np.stack([np.maximum(x - 1, data.first[x]), x], 1) for x in (a, b))
    out = {f"observation.images.{i}": (data.frames[i][idx].to(device).float() / 255 - mean) / std for i, idx in enumerate((a, b))}
    # Without a state input, LeRobot 0.7's ACT still looks this entry up, only to find the device.
    out["observation.state"] = data.state[a].to(device) if s.state else torch.zeros(*a.shape, 1, device=device)
    return out


def _targets(data: Data, idx: np.ndarray, chunk: int, device, start: int = 0) -> dict:
    steps = idx[:, None] + np.arange(start, start + chunk)
    first, last = data.first[idx][:, None], data.last[idx][:, None]
    return {"action": data.action[np.clip(steps, first, last)].to(device), "action_is_pad": torch.from_numpy((steps > last) | (steps < first)).to(device)}


@torch.no_grad()
def answers(policy, data: Data, s: Settings, a: np.ndarray, b: np.ndarray, device, batch: int = 32, draw: int = 0) -> torch.Tensor:
    """The policy's action chunk for camera 0 at ``a`` and camera 1 at ``b``; ``draw`` picks diffusion's starting noise."""
    policy.eval()
    if s.policy == "diffusion":
        centre, half = _range(data)
        noise = torch.randn(len(a), DIFFUSION["horizon"], data.action.shape[1], generator=torch.Generator().manual_seed(draw))
        out = [policy.predict_action_chunk(_batch(data, s, a[i : i + batch], b[i : i + batch], device), noise=noise[i : i + batch]).float().cpu()
               for i in range(0, len(a), batch)]
        return torch.cat(out) * half + centre
    return torch.cat([policy.predict_action_chunk(_batch(data, s, a[i : i + batch], b[i : i + batch], device)).float().cpu()
                      for i in range(0, len(a), batch)])


def pairs(data: Data, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Held-out moments and, for each, a held-out moment of another episode."""
    rng = np.random.default_rng(seed)
    pool = np.flatnonzero(data.held)
    o = rng.choice(pool, n)
    m = np.array([rng.choice(pool[data.episode[pool] != data.episode[i]]) for i in o])
    return o, m


def shares(base, only_a, only_b, both, episode: np.ndarray, n_boot: int = 2000) -> dict:
    """Camera A's share of the change, from the four answers ``[pairs, A]``, overall and per action dimension."""
    base, only_a, only_b, both = (np.asarray(x, dtype=float) for x in (base, only_a, only_b, both))
    d = both - base
    num = 0.5 * ((only_a - base) + (both - only_b)) * d
    den = d**2
    groups = np.unique(episode)
    n_g = np.stack([num[episode == g].sum(0) for g in groups])
    d_g = np.stack([den[episode == g].sum(0) for g in groups])
    pick = np.random.default_rng(0).integers(len(groups), size=(n_boot, len(groups)))

    def one(cols) -> dict:
        x, y = n_g[:, cols].sum(1), d_g[:, cols].sum(1)
        lo, hi = np.percentile(x[pick].sum(1) / y[pick].sum(1), [2.5, 97.5])
        return {"share": float(x.sum() / y.sum()), "lo": float(lo), "hi": float(hi)}

    return {"overall": one(slice(None)), "dims": [one([k]) for k in range(d.shape[1])]}


def measure(policy, data: Data, s: Settings, device) -> dict:
    o, m = pairs(data, s.pairs)
    four = [answers(policy, data, s, a, b, device)[:, :FIRST].mean(1) for a, b in ((o, o), (m, o), (o, m), (m, m))]
    out = shares(*four, data.episode[o])
    check = np.flatnonzero(data.held)[:: max(1, int(data.held.sum()) // 256)]
    t = _targets(data, check, DIFFUSION["n_action_steps"] if s.policy == "diffusion" else s.chunk, "cpu")
    keep = ~t["action_is_pad"]
    average = data.action[~data.held].mean(0)
    error = (answers(policy, data, s, check, check, device) - t["action"]).abs().mean(-1)[keep].mean()
    return {**out, "error": float(error / (average - t["action"]).abs().mean(-1)[keep].mean())}


def train(data: Data, s: Settings, seed: int, device, *, marks: list[int], log: Callable[[str], None]) -> list[dict]:
    """Train one copy; measure it at ``marks`` (steps) and at the end."""
    torch.manual_seed(seed)
    policy = build(data, s).to(device)
    policy.config.device = str(device)
    rng = np.random.default_rng(seed)
    pool = np.flatnonzero(~data.held)
    schedule = None
    if s.policy == "diffusion":  # LeRobot's optimizer, warm-up, cosine and skipped last frames
        pool = pool[data.last[pool] - pool >= 7]
        opt = torch.optim.Adam(policy.parameters(), lr=s.lr, betas=(0.95, 0.999), weight_decay=1e-6)
        warm = min(500, max(1, s.steps // 10))
        schedule = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda k: (k + 1) / warm if k < warm else 0.5 * (1 + np.cos(np.pi * (k - warm) / max(1, s.steps - warm))))
        centre, half = (x.to(device) for x in _range(data))
    else:
        opt = torch.optim.AdamW(policy.parameters(), lr=s.lr, weight_decay=1e-4)
    rows, started = [], time.perf_counter()
    for step in range(1, s.steps + 1):
        policy.train()
        idx = rng.choice(pool, s.batch)
        if s.policy == "diffusion":
            t = _targets(data, idx, DIFFUSION["horizon"], device, start=1 - DIFFUSION["n_obs_steps"])
            t["action"] = (t["action"] - centre) / half
        else:
            t = _targets(data, idx, s.chunk, device)
        loss, _ = policy.forward({**_batch(data, s, idx, idx, device), **t})
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        opt.step()
        if schedule:
            schedule.step()
        if step in marks or step == s.steps:
            r = {"step": step, "seconds": round(time.perf_counter() - started, 1), **measure(policy, data, s, device)}
            rows.append(r)
            o = r["overall"]
            kind = "" if s.policy == "act" else " shared" if s.shared else " separate"
            log(f"seed {seed}{kind} step {step}: {data.cameras[0].split('.')[-1]} share {o['share']:.2f} [{o['lo']:.2f}, {o['hi']:.2f}], "
                f"error {r['error']:.2f} of the average action's, {r['seconds']:.0f}s")
    return rows


def verdict(finals: list[dict]) -> dict:
    ok = [r for r in finals if r["error"] <= GATE]
    out: dict = {"rule": RULE, "seeds": len(finals), "passed_gate": len(ok)}
    if len(ok) < MIN_SEEDS:
        return {**out, "verdict": "unclear", "why": f"only {len(ok)} seeds learned the task well enough"}
    rows = sorted((r["overall"] for r in ok), key=lambda x: x["share"])
    low, high = rows[0], rows[-1]
    spread = high["share"] - low["share"]
    one_side = all(r["lo"] > 0.5 for r in rows) or all(r["hi"] < 0.5 for r in rows)
    if spread >= YES_RANGE and high["lo"] > low["hi"] and low["share"] < 0.5 < high["share"]:
        name = "yes"
    elif spread < NO_RANGE or one_side:
        name = "no"
    else:
        name = "unclear"
    dims = [d["share"] for r in ok for d in r["dims"]]
    return {**out, "verdict": name, "range": spread, "why": f"first camera's share runs from {low['share']:.2f} to {high['share']:.2f} over {len(ok)} seeds",
            "one_camera_dims": float(np.mean([x >= ONE or x <= 1 - ONE for x in dims]))}


def pair_verdict(separate: list[dict], shared: list[dict]) -> dict:
    """Diffusion Policy: does one picture network per camera let the seed pick the camera, where a shared one does not?"""
    a, b = verdict(separate), verdict(shared)
    out = {"rule": PAIR_RULE, "separate": a, "shared": b}
    if "range" not in a or "range" not in b:
        return {**out, "verdict": "unclear", "why": f"separate: {a['why']}; shared: {b['why']}"}
    if a["verdict"] == "no" or b["range"] >= a["range"]:
        name = "no"
    elif a["verdict"] == "yes" and b["range"] <= a["range"] / 2:
        name = "yes"
    else:
        name = "unclear"
    return {**out, "verdict": name, "why": f"separate networks: {a['why']}; one shared network: {b['why']}"}


def run(data: Data, out: Path, s: Settings, device, *, info: dict | None = None, log: Callable[[str], None] = print) -> dict:
    """Resumable: a finished copy is one file (``seed-N.json``; for diffusion ``separate-seed-N.json`` and ``shared-seed-N.json``)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # One check of a full-size Diffusion Policy takes minutes on a laptop, so it is checked at the end only.
    marks = sorted({max(1, s.steps * p // 100) for p in (2, 5, 10, 25, 50)}) if s.policy == "act" else []
    arms = {"": s} if s.policy == "act" else {"separate-": replace(s, shared=False), "shared-": replace(s, shared=True)}
    finals: dict[str, list[dict]] = {k: [] for k in arms}
    for seed in range(s.seeds):
        for arm, settings in arms.items():
            path = out / f"{arm}seed-{seed}.json"
            if not path.exists():
                path.write_text(json.dumps(train(data, settings, seed, device, marks=marks, log=log), indent=1) + "\n")
            finals[arm].append(json.loads(path.read_text())[-1])
    found = verdict(finals[""]) if s.policy == "act" else pair_verdict(finals["separate-"], finals["shared-"])
    result = {"schema": "camera-luck/v1", **found, "cameras": list(data.cameras), "dims": data.names,
              "finals": finals[""] if s.policy == "act" else {k.rstrip("-"): v for k, v in finals.items()},
              "settings": asdict(s), "info": info or {}}
    (out / "camera_luck.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def tiny_data(episodes: int = 10, length: int = 24, scale: int = 1) -> Data:
    """Two views of a dot (the second turned 90 degrees); the action is the dot's place. Diffusion needs ``scale`` 2."""
    rng = np.random.default_rng(0)
    n = episodes * length
    xy = np.clip(np.repeat(rng.uniform(4, 28, (episodes, 2)), length, 0) + np.tile(np.linspace(-3, 3, length), episodes)[:, None], 1, 30)
    g = np.arange(32)
    dot = np.exp(-((g[None, None] - xy[:, :1, None]) ** 2 + (g[None, :, None] - xy[:, 1:, None]) ** 2) / 8)
    a = torch.from_numpy((dot * 255).astype(np.uint8))[:, None].repeat(1, 3, 1, 1)
    a = a.repeat_interleave(scale, 2).repeat_interleave(scale, 3)
    act = torch.from_numpy((xy - xy.mean(0)) / xy.std(0)).float()
    return Data(("a", "b"), torch.stack([a, torch.rot90(a, 1, (2, 3))]), act, act, np.arange(n) // length, ["x", "y"])


TINY_SETTINGS = Settings(seeds=2, steps=4, batch=4, chunk=12, pairs=8, pretrained=False, small=True)
