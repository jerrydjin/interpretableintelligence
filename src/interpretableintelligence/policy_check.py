"""``ii check-policy``: what does a robot policy actually use, and is it set up right?

Three measurements on frames a robot already recorded, no robot or simulator needed:

Inputs
    Swap one input (a camera, the arm state, the instruction) with the same input from another episode, keep
    the rest, and measure how far the actions move. Reported as a share of how far they move when every input
    is swapped at once, with a 95% interval from resampling episodes. An input is ``ignored`` when the upper
    end of its share is below ``IGNORED`` (0.10). An input that never differs between the sampled episodes
    (one instruction in the whole dataset) is ``not_testable``.
Picture
    Cover one square of a camera's frame with the frame's average colour and measure how far the actions move,
    square by square. Then cover the ``TOP`` squares that matter most together, against as many random squares.
Setup
    Inputs the policy expects and the dataset does not have; numbers far outside the range the policy was
    normalised for; predicted actions outside the range of the recorded ones; and whether the policy lands
    closer to the recorded actions than always answering with the average action.

Every comparison holds the policy's sampling noise fixed, so a change comes from the input. Actions are compared
in the robot's own units, each dimension divided by its spread in the recorded actions. This measures how the
actions change on recorded frames. It does not measure whether the robot succeeds. Never a finding.
"""

from __future__ import annotations

import base64
import html
import io
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

SCHEMA = "check-policy/v1"
IGNORED = 0.10
GRID = 6
TOP = 4
RANDOM_COVERS = 8
N_BOOT = 2000
FAR_INPUT = 5.0  # a normalised state this far out was not seen in training
FAR_SHARE = 0.05
OUTSIDE_MARGIN = 0.10  # of the recorded range, on each side
OUTSIDE_SHARE = 0.05


@dataclass
class State:
    """One recorded moment. ``inputs`` holds each raw input with a leading batch axis of 1 (text: a list of one)."""

    episode: int
    frame: int
    inputs: dict
    actions: torch.Tensor  # [T, A] recorded actions from this moment on
    valid: torch.Tensor  # [T] false past the end of the episode


@dataclass
class Setup:
    """What loading the policy on this dataset showed, before any forward pass."""

    missing: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)


class Policy(Protocol):
    kinds: dict[str, str]  # input name -> "image", "state" or "text"

    def act(self, inputs: list[dict], seeds: list[int]) -> torch.Tensor:
        """``[N, T, A]`` actions in the robot's units. The same seed gives the same sampling noise."""

    def normalised(self, inputs: dict) -> dict[str, torch.Tensor]:
        """The non-image numbers the network receives, after the policy's own normalisation."""


class Ignoring:
    """A policy made to ignore some inputs (they are held at the first value seen): a known answer for the check."""

    def __init__(self, policy: Policy, names: list[str]) -> None:
        unknown = sorted(set(names) - set(policy.kinds))
        if unknown:
            raise ValueError(f"the policy has no input {', '.join(unknown)}; it has {', '.join(policy.kinds)}")
        self.policy, self.names, self.kinds = policy, names, policy.kinds
        self._held: dict = {}

    def act(self, inputs: list[dict], seeds: list[int]) -> torch.Tensor:
        for name in self.names:
            self._held.setdefault(name, inputs[0][name])
        return self.policy.act([{**x, **self._held} for x in inputs], seeds)

    def normalised(self, inputs: dict) -> dict[str, torch.Tensor]:
        return self.policy.normalised(inputs)


# --------------------------------------------------------------------------- measuring


def _same(a, b) -> bool:
    if isinstance(a, torch.Tensor):
        return a.shape == b.shape and bool(torch.equal(a, b))
    return a == b


def _shift(a: torch.Tensor, b: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Mean absolute change per dimension spread: ``[..., T, A]`` to ``[...]``."""
    used = scale > 0
    return ((a - b).abs()[..., used] / scale[used]).mean(dim=(-1, -2))


def action_scale(states: list[State]) -> torch.Tensor:
    """Spread of each recorded action dimension; 0 for one that never moves, which is then left out."""
    rows = torch.cat([s.actions[s.valid] for s in states])
    std = rows.std(dim=0)
    return torch.where(std > 1e-6, std, torch.zeros_like(std))


def _ratio(num: np.ndarray, den: np.ndarray, episode: np.ndarray, *, n_boot: int, seed: int) -> dict:
    """``sum(num) / sum(den)`` with an interval from resampling whole episodes."""
    eps = np.unique(episode)
    n = np.array([num[episode == e].sum() for e in eps])
    d = np.array([den[episode == e].sum() for e in eps])
    value = float(n.sum() / d.sum()) if d.sum() > 0 else float("nan")
    if len(eps) < 2 or not np.isfinite(value):
        return {"value": value, "lo": float("nan"), "hi": float("nan")}
    pick = np.random.default_rng(seed).integers(0, len(eps), size=(n_boot, len(eps)))
    with np.errstate(invalid="ignore", divide="ignore"):
        vals = n[pick].sum(axis=1) / d[pick].sum(axis=1)
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return {"value": value, "lo": float(lo), "hi": float(hi)}


def _batched(policy: Policy, inputs: list[dict], seeds: list[int], batch: int) -> torch.Tensor:
    return torch.cat([policy.act(inputs[i : i + batch], seeds[i : i + batch]).float().cpu() for i in range(0, len(inputs), batch)])


def check_inputs(policy: Policy, states: list[State], clean: torch.Tensor, scale: torch.Tensor, *, donors: int, batch: int,
                 n_boot: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    names = list(policy.kinds)
    jobs, tags = [], []
    differs = {name: 0 for name in names}
    for i, s in enumerate(states):
        others = [j for j, o in enumerate(states) if o.episode != s.episode]
        for name in names:
            # Swapping in an identical value says nothing, so a donor must differ where the dataset allows it.
            pool = [j for j in others if not _same(states[j].inputs[name], s.inputs[name])]
            differs[name] += bool(pool)
            for j in rng.choice(pool or others, size=donors):
                jobs.append({**s.inputs, name: states[j].inputs[name]})
                tags.append((name, i))
        for j in rng.choice(others, size=donors):
            jobs.append(dict(states[j].inputs))
            tags.append(("", i))
    out = _batched(policy, jobs, [i for _, i in tags], batch)
    moved = _shift(out, clean[[i for _, i in tags]], scale).numpy()
    episode = np.array([states[i].episode for _, i in tags])
    which = np.array([name for name, _ in tags])
    every = which == ""
    rows = []
    for name in names:
        sel = which == name
        share = _ratio(moved[sel], moved[every], episode[sel], n_boot=n_boot, seed=seed)
        testable = differs[name] >= max(2, len(states) // 2)
        if not testable or not np.isfinite(share["hi"]):
            verdict = "not_testable"
        else:
            verdict = "ignored" if share["hi"] < IGNORED else "used"
        rows.append({"input": name, "kind": policy.kinds[name], "verdict": verdict, "share": share, "moved": float(moved[sel].mean())})
    order = {"used": 0, "ignored": 1, "not_testable": 2}
    return sorted(rows, key=lambda r: (order[r["verdict"]], -r["share"]["value"] if np.isfinite(r["share"]["value"]) else 0))


def _cover(image: torch.Tensor, cells: list[int], grid: int) -> torch.Tensor:
    """``image [..., C, H, W]`` with some squares of a ``grid x grid`` layout set to the picture's average colour."""
    out = image.clone()
    h, w = image.shape[-2:]
    mean = image.mean(dim=(-1, -2), keepdim=True)
    for cell in cells:
        r, c = divmod(cell, grid)
        ys, xs = slice(r * h // grid, (r + 1) * h // grid), slice(c * w // grid, (c + 1) * w // grid)
        out[..., ys, xs] = mean
    return out


def check_picture(policy: Policy, states: list[State], clean: torch.Tensor, scale: torch.Tensor, name: str, *, n_states: int,
                  batch: int, seed: int) -> dict:
    """Which squares of one camera move the actions, and whether they beat random squares when covered together."""
    rng = np.random.default_rng(seed)
    picks = np.unique(np.linspace(0, len(states) - 1, min(n_states, len(states))).round().astype(int))
    cells = GRID * GRID
    frames, tops, randoms = [], [], []
    for i in picks:
        s = states[i]
        one = [{**s.inputs, name: _cover(s.inputs[name], [c], GRID)} for c in range(cells)]
        heat = _shift(_batched(policy, one, [int(i)] * cells, batch), clean[i], scale)
        top = torch.topk(heat, TOP).indices.tolist()
        sets = [top] + [rng.choice(cells, size=TOP, replace=False).tolist() for _ in range(RANDOM_COVERS)]
        joint = _shift(_batched(policy, [{**s.inputs, name: _cover(s.inputs[name], c, GRID)} for c in sets], [int(i)] * len(sets), batch),
                       clean[i], scale)
        tops.append(float(joint[0]))
        randoms.append(float(joint[1:].mean()))
        frames.append({"episode": s.episode, "frame": s.frame, "heat": [round(x, 5) for x in heat.tolist()], "top": top,
                       "picture": _jpeg(s.inputs[name])})
    return {"input": name, "grid": GRID, "squares": TOP, "top_moved": float(np.mean(tops)), "random_moved": float(np.mean(randoms)),
            "frames": frames}


def check_setup(policy: Policy, states: list[State], clean: torch.Tensor, scale: torch.Tensor, missing: list[str]) -> list[dict]:
    """Problems worth fixing before anything else. Each has a ``check``, ``ok`` and one plain sentence."""
    out = [{"check": "inputs", "ok": not missing,
            "text": f"The dataset has no {', '.join(missing)}, which the policy expects." if missing else "Every input the policy expects is there."}]

    far: dict[str, list[bool]] = {}
    for s in states:
        for name, x in policy.normalised(s.inputs).items():
            far.setdefault(name, []).append(bool((x.abs() > FAR_INPUT).any() or not torch.isfinite(x).all()))
    bad = [name for name, v in far.items() if np.mean(v) > FAR_SHARE]
    if far:
        out.append({"check": "normalisation", "ok": not bad,
                    "text": f"{', '.join(bad)} is far outside the range the policy was trained on. Check units and normalisation."
                    if bad else "Input numbers are in the range the policy was trained on."})

    t = min(clean.shape[1], states[0].actions.shape[0])
    real = torch.stack([s.actions[:t] for s in states])
    ok = torch.stack([s.valid[:t] for s in states])
    pred, used = clean[:, :t], scale > 0
    rows = real[ok]
    lo, hi = rows.min(dim=0).values, rows.max(dim=0).values
    margin = OUTSIDE_MARGIN * (hi - lo)
    outside = float(((pred < lo - margin) | (pred > hi + margin))[..., used].float().mean()) if used.any() else float("nan")
    out.append({"check": "action_range", "ok": outside <= OUTSIDE_SHARE, "value": outside,
                "text": f"{outside:.0%} of predicted action values are outside the recorded range."})

    err = float((((pred - real).abs()[ok])[:, used] / scale[used]).mean())
    base = float((((rows.mean(dim=0) - real).abs()[ok])[:, used] / scale[used]).mean())
    out.append({"check": "beats_average", "ok": err < base, "value": err / base if base else float("nan"),
                "text": f"Its actions are {'closer to' if err < base else 'no closer to'} the recorded ones than always answering "
                        f"with the average action (error {err:.2f} against {base:.2f})."})
    return out


def run(policy: Policy, states: list[State], out_dir: Path, *, setup: Setup | None = None, name: str = "policy", donors: int = 4,
        picture_states: int = 3, batch: int = 16, n_boot: int = N_BOOT, seed: int = 0, say: Callable = print) -> dict:
    setup = setup or Setup()
    if len({s.episode for s in states}) < 2:
        raise ValueError("check-policy needs frames from at least 2 episodes: it swaps inputs between episodes")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scale = action_scale(states)
    if not bool((scale > 0).any()):
        raise ValueError("the recorded actions never change on these frames")
    say(f"     {len(states)} frames from {len({s.episode for s in states})} episodes")
    clean = _batched(policy, [s.inputs for s in states], list(range(len(states))), batch)
    problems = check_setup(policy, states, clean, scale, setup.missing)
    inputs = check_inputs(policy, states, clean, scale, donors=donors, batch=batch, n_boot=n_boot, seed=seed)
    for row in inputs:
        s = row["share"]
        say(f"     {row['input']:32s} {row['verdict']:13s} {s['value']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}]")
    pictures = []
    for cam in [n for n, kind in policy.kinds.items() if kind == "image"]:
        pictures.append(check_picture(policy, states, clean, scale, cam, n_states=picture_states, batch=batch, seed=seed))
        say(f"     {cam}: {TOP} strongest squares move the action {pictures[-1]['top_moved']:.2f}, random squares {pictures[-1]['random_moved']:.2f}")
    result = {"schema": SCHEMA, "policy": name, "info": setup.info, "seed": seed, "frames": len(states),
              "episodes": len({s.episode for s in states}),
              "rules": {"ignored_below": IGNORED, "donors": donors, "grid": GRID, "squares": TOP}, "setup": problems, "inputs": inputs,
              "pictures": pictures}
    (out_dir / "check_policy.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out_dir / "index.html").write_text(page(result), encoding="utf-8")
    return result


# --------------------------------------------------------------------------- the page


def _jpeg(image: torch.Tensor) -> str:
    from PIL import Image

    x = image.reshape(-1, *image.shape[-3:])[-1]  # the latest frame of a history
    array = (x.clamp(0, 1) * 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def labels(inputs: list[dict]) -> dict[str, str]:
    """Plain names for the page. Cameras a dataset only numbers (``image``, ``image2``) become Camera 1, Camera 2."""
    short = {r["input"]: r["input"].removeprefix("observation.").removeprefix("images.").replace("_", " ").replace(".", " ") for r in inputs}
    numbered = {k: m[1] for r in inputs if r["kind"] == "image" and (m := re.fullmatch(r"(?:image|camera|cam) ?(\d*)", short[k := r["input"]]))}
    out = {}
    for r in inputs:
        name = r["input"]
        if r["kind"] == "text":
            out[name] = "Instruction"
        elif r["kind"] == "state":
            out[name] = "Arm state" if short[name] == "state" else short[name].capitalize()
        elif name in numbered:
            out[name] = f"Camera {numbered[name] or 1}" if len(numbered) > 1 else "Camera"
        else:
            out[name] = f"{short[name].capitalize()} camera"
    return out


def headline(result: dict) -> str:
    names = {k: v.lower() if re.search(r"\d$", v) else f"the {v.lower()}" for k, v in labels(result["inputs"]).items()}
    used = [r for r in result["inputs"] if r["verdict"] == "used"]
    ignored = [names[r["input"]] for r in result["inputs"] if r["verdict"] == "ignored"]
    if not used:
        return "None of its inputs clearly moves its actions."
    # An input whose interval reaches the top one's share is not clearly behind it.
    most = [names[r["input"]] for r in used if r is used[0] or r["share"]["hi"] >= used[0]["share"]["value"]]
    first = f"It leans most on {most[0]}." if len(most) == 1 else f"It leans about equally on {', '.join(most[:-1])} and {most[-1]}."
    return first + (f" It ignores {' and '.join(ignored)}." if ignored else "")


CSS = """
:root{--paper:#faf9f5;--sheet:#fff;--ink:#141413;--ink-2:#5e5d59;--line:#e8e6dc;--well:#f0eee6;--signal:#e8582a;--real:#2f6b4b;--fail:#a33a2a}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 ui-sans-serif,system-ui,sans-serif}
main{max-width:820px;margin:0 auto;padding:48px 16px 64px}h1{font:400 34px/1.2 Georgia,serif;margin:0 0 8px;text-wrap:balance}
h2{font:400 22px/1.3 Georgia,serif;margin:44px 0 14px}p{margin:0 0 12px;max-width:65ch}.dim{color:var(--ink-2);overflow-wrap:anywhere}
.row{display:grid;grid-template-columns:minmax(0,190px) 1fr 96px;gap:14px;align-items:center;padding:9px 0}
.track{position:relative;height:12px;background:var(--well);border-radius:6px}.fill{position:absolute;inset:0 auto 0 0;background:var(--signal);border-radius:6px}
.err{position:absolute;top:5px;height:2px;background:var(--ink)}.row b{font-weight:500;overflow-wrap:anywhere}.val{text-align:right;font-variant-numeric:tabular-nums}
.pics{display:grid;grid-template-columns:repeat(auto-fit,minmax(100px,1fr));gap:12px}.pic{position:relative;border-radius:8px;overflow:hidden;line-height:0}
.pic img{width:100%;display:block}.pic svg{position:absolute;inset:0;width:100%;height:100%}
ul{list-style:none;margin:0;padding:0}li{padding:8px 0 8px 28px;position:relative}li::before{content:"\\2713";position:absolute;left:4px;color:var(--real)}
li.bad::before{content:"!";color:var(--fail);font-weight:700;left:8px}
@media(max-width:560px){.row{grid-template-columns:1fr 84px}.track{grid-column:1/-1;grid-row:2}}
"""


def page(result: dict) -> str:
    e = html.escape
    names = labels(result["inputs"])
    bars = []
    for r in result["inputs"]:
        s = r["share"]
        name = f"<b>{e(names[r['input']])}</b>"
        if r["verdict"] == "not_testable":
            why = "Only one here" if r["kind"] == "text" else "Not testable"
            bars.append(f'<div class="row">{name}<div class="track"></div><div class="val dim">{why}</div></div>')
            continue
        pct = lambda x: f"{100 * min(1.0, max(0.0, x)):.1f}%"
        span = f'<div class="err" style="left:{pct(s["lo"])};width:{100 * (min(1, s["hi"]) - min(1, max(0, s["lo"]))):.1f}%"></div>'
        value = "Ignored" if r["verdict"] == "ignored" else f"{s['value']:.0%}"
        bars.append(f'<div class="row">{name}<div class="track"><div class="fill" style="width:{pct(s["value"])}"></div>{span}</div>'
                    f'<div class="val">{value}</div></div>')
    pics = []
    # One scale for every camera, so a camera that hardly matters looks faint next to one that does. The middle
    # picture's strongest square sets it, so a single extreme square does not wash out the rest.
    top = max(float(np.median([max(f["heat"]) for p in result["pictures"] for f in p["frames"]] or [0])), 1e-9)
    ignored = {r["input"] for r in result["inputs"] if r["verdict"] == "ignored"}
    for p in result["pictures"]:
        if p["input"] in ignored:
            continue
        g = p["grid"]
        tiles = []
        for f in p["frames"]:
            squares = "".join(f'<rect x="{c % g}" y="{c // g}" width="1" height="1" fill="#e8582a" fill-opacity="{0.75 * min(1.0, v / top):.3f}"/>'
                              for c, v in enumerate(f["heat"]))
            tiles.append(f'<div class="pic"><img alt="Episode {f["episode"]}, frame {f["frame"]}" src="data:image/jpeg;base64,{f["picture"]}">'
                         f'<svg viewBox="0 0 {g} {g}" preserveAspectRatio="none">{squares}</svg></div>')
        times = p["top_moved"] / p["random_moved"] if p["random_moved"] > 0 else float("nan")
        note = f"Covering the {p['squares']} strongest squares moves its actions {times:.1f} times as far as covering {p['squares']} random ones." \
            if np.isfinite(times) else "Covering squares of this picture does not move its actions."
        if not pics:
            note = f"Orange marks the squares that move its actions when covered. {note}"
        pics.append(f'<h2>{e(names[p["input"]])}</h2><p>{note}</p><div class="pics">{"".join(tiles)}</div>')
    problems = any(not c["ok"] for c in result["setup"])
    items = "".join(f'<li class="{"" if c["ok"] else "bad"}">{e(c["text"])}</li>' for c in sorted(result["setup"], key=lambda c: c["ok"]))
    setup = f"<h2>{'Fix first' if problems else 'Setup'}</h2><ul>{items}</ul>"
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>Policy check: {e(result['policy'])}</title><style>{CSS}</style></head><body><main>"
        f'<h1>{e(headline(result))}</h1><p class="dim">{e(result["policy"])}</p>'
        f"{setup if problems else ''}<h2>What moves its actions</h2><p>Each input was swapped with one from another episode. 100% is how far the actions move when "
        f"every input is swapped.</p>{''.join(bars)}{''.join(pics)}{'' if problems else setup}"
        f'<p class="dim" style="margin-top:44px">Measured on {result["frames"]} recorded frames from {result["episodes"]} episodes. This shows what '
        "changes the policy's actions, not whether the robot succeeds.</p></main></body></html>\n"
    )
