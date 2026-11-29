"""``ii action-buttons``: would an "actions" tab in the playground show anything for V-JEPA 2-AC?

The tab would let a visitor pick a DROID frame, press an action button (stay, left, right, forward,
back, up, down, close gripper, open gripper) and see which SAE features of the predicted next frame
change. This command checks, before anything is built, whether that screen would show a real response.

An SAE (``sae_batchtopk``) is trained on the predictor's frame tokens at ``layer`` (default: the last
block, what the tab would show) over real transitions of fold-0 episodes. Then, for every ``stride``-th
transition of both folds, the predictor runs once per button from the same frame and pose. A button's
response is ``delta = v(button) - v(stay)``, with ``v`` the SAE latents averaged over the frame tokens.
Move buttons are ``MAXNORM`` metres along one axis; gripper buttons are ``+-GRIP_MAX`` on the gripper.

Two questions, with rules fixed before any real run:

1. **Different** (do the buttons look different?): a nearest-centroid reader of which button was
   pressed, from the unit-length response, centroids from fold-0 transitions, scored on fold-1 (held-out
   episodes). Chance is 1/8. Passes if the episode-bootstrap lower end is at least ``DIFFERENT``.
2. **Visible** (is a button's response big enough to see next to scrubbing the clip?): per transition,
   the median over buttons of ``|delta|`` over ``|v(stay at t+1) - v(stay at t)|``, the change one step
   of the clip makes to the same features. Passes if the fold-1 mean has a lower end at least ``VISIBLE``.

Verdict: ``buttons_show`` (both pass: build the tab), ``too_small`` (different but not visible),
``all_alike`` (not different). Also recorded, not part of the verdict: each button's top features on
fold-1, and ``on_motion``, the share of the 10% of patches a move button changes most that are among
the 10% that change most in the real next frame (chance 0.1). Offline, on recorded video; never a finding.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from interpretableintelligence import sae_batchtopk as sb
from interpretableintelligence.adapters.vjepa2ac.model import ACWorldModel, poses_to_diff
from interpretableintelligence.worldmodel.action_effects import Trajectory
from interpretableintelligence.worldmodel.gripper_sae import _blocks, _run, collect_rows, encode
from interpretableintelligence.worldmodel.gripper_trace import COND, fold_of
from interpretableintelligence.worldmodel.plan_probe import GRIP_MAX, MAXNORM, _boot

SCHEMA = "action-buttons/v1"
DIFFERENT = 0.5
VISIBLE = 0.25
TOP = 0.1
N_TOP_FEATURES = 3
N_BOOT = 2000


def buttons() -> dict[str, np.ndarray]:
    """Button name to its 7-D action (pose change: xyz metres, xyz Euler radians, gripper)."""
    out = {"stay": np.zeros(7, dtype=np.float32)}
    for name, axis, sign in (("forward", 0, 1), ("back", 0, -1), ("left", 1, 1), ("right", 1, -1), ("up", 2, 1), ("down", 2, -1)):
        a = np.zeros(7, dtype=np.float32)
        a[axis] = sign * MAXNORM
        out[name] = a
    for name, sign in (("close", 1), ("open", -1)):
        a = np.zeros(7, dtype=np.float32)
        a[6] = sign * GRIP_MAX
        out[name] = a
    return out


def _token_latents(model: ACWorldModel, z: torch.Tensor, states: np.ndarray, actions: np.ndarray, layer: int, w: dict):
    """Frame-token residual ``[B, P, D]`` at ``layer`` and its SAE latents ``[B, P, M]``, both on the CPU."""
    got = []

    def grab(x):
        got.append(x[:, COND:].detach().float())
        return x

    _run(model, z, states, actions, layer, grab)
    h = got[0]
    return h.cpu(), encode(w, h).cpu()


def _transition_rows(model: ACWorldModel, tr: Trajectory, z: torch.Tensor, layer: int, w: dict, stride: int, names: list[str],
                     acts: np.ndarray) -> list[dict]:
    n = len(tr.states) - 1
    if n < 2:
        return []
    # v(stay) on every frame, for the scrub reference.
    stay = np.zeros((len(tr.states), 7), dtype=np.float32)
    v_stay = []
    for i in range(0, len(tr.states), model.predict_batch):
        sl = slice(i, i + model.predict_batch)
        _, f = _token_latents(model, z[sl], tr.states[sl], stay[sl], layer, w)
        v_stay.append(f.mean(1))
    v_stay = torch.cat(v_stay)
    rows = []
    for t in range(0, n - 1, stride):
        k = len(names)
        h, f = _token_latents(model, z[t].unsqueeze(0).expand(k, -1, -1), np.repeat(tr.states[t : t + 1], k, axis=0), acts, layer, w)
        v = f.mean(1)
        delta = (v[1:] - v[0]).numpy()
        scrub = float((v_stay[t + 1] - v_stay[t]).norm())
        ratio = np.linalg.norm(delta, axis=1) / scrub if scrub > 0 else np.full(len(delta), np.nan)
        change = (h[1:] - h[:1]).norm(dim=-1).numpy()  # [buttons, P]
        real = (z[t + 1] - z[t]).norm(dim=-1).numpy()
        q = max(1, int(round(TOP * len(real))))
        real_top = set(np.argsort(-real)[:q].tolist())
        on_motion = [len(real_top & set(np.argsort(-c)[:q].tolist())) / q for c in change[:6]]
        rows.append({"clip_id": tr.clip_id, "episode": tr.episode, "t": t, "delta": delta,
                     "ratio": float(np.nanmedian(ratio)), "ratios": ratio.tolist(), "on_motion": float(np.mean(on_motion))})
    return rows


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(n > 0, n, 1.0)


def verdict(different: dict, visible: dict) -> str:
    if not (np.isfinite(different["lo"]) and np.isfinite(visible["lo"])):
        return "insufficient_data"
    if different["lo"] < DIFFERENT:
        return "all_alike"
    if visible["lo"] < VISIBLE:
        return "too_small"
    return "buttons_show"


def run_action_buttons(model: ACWorldModel, trajectories: list[Trajectory], out_dir: Path, *, layer: int | None = None,
                       n_latents: int = 4096, k: int = 32, steps: int = 3000, stride: int = 2, seed: int = 0,
                       n_boot: int = N_BOOT, say=print) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    layer = len(_blocks(model)) if layer is None else layer
    latents = []
    for i, tr in enumerate(trajectories):
        latents.append(model.encode_frames(tr.frames))
        say(f"     encoded {i + 1}/{len(trajectories)} {tr.clip_id}")
    fold = [fold_of(tr.episode, seed) for tr in trajectories]
    train = [(tr, z) for tr, z, f in zip(trajectories, latents, fold) if f == 0]
    if not train or all(f == 0 for f in fold):
        raise ValueError("need episodes in both folds")
    split = collect_rows(model, [t for t, _ in train], [z for _, z in train], layer, stride=stride, say=say)
    device = model.device
    split = sb.Split(acts=split.acts.to(device), tok=split.tok.to(device), episode=split.episode.to(device))
    mu, scale = sb.norm_stats(split, None, "fit")
    trained, curve = sb.train(split, mu, scale, sb.RetrainConfig(n_latents=n_latents, k=k, steps=steps, seed=seed, norm="fit"),
                              log=lambda m: None)
    health = sb.evaluate(trained, split)
    n_rows = split.n
    del split
    sb.save_sae_dir(trained, out_dir / "sae", {"layer": layer, "n_latents": n_latents, "k": k, "model": model.name})
    w = {key: v.to(device) for key, v in trained.items()}
    say(f"     SAE at layer {layer}: {n_latents} latents, k={k}, final FVU {curve[-1]['fvu']:.4f}")

    table = buttons()
    names = list(table)
    acts = np.stack([table[n] for n in names])
    rows = {0: [], 1: []}
    for tr, z, f in zip(trajectories, latents, fold):
        rows[f].extend(_transition_rows(model, tr, z, layer, w, stride, names, acts))
        say(f"     buttons on {tr.clip_id} (fold {f})")
    if not rows[0] or not rows[1]:
        raise ValueError("need transitions in both folds")
    pressed = names[1:]
    centroids = _unit(np.stack([_unit(np.stack([r["delta"][b] for r in rows[0]])).mean(0) for b in range(len(pressed))]))
    for r in rows[1]:
        guess = np.argmax(_unit(r["delta"]) @ centroids.T, axis=1)
        r["read_right"] = float(np.mean(guess == np.arange(len(pressed))))
        r["guess"] = [pressed[g] for g in guess]
    test = rows[1]

    def mean(key):
        return lambda rs: float(np.nanmean([r[key] for r in rs])) if rs else float("nan")

    different = _boot(test, mean("read_right"), n_boot=n_boot, seed=seed)
    visible = _boot(test, mean("ratio"), n_boot=n_boot, seed=seed)
    on_motion = _boot(test, mean("on_motion"), n_boot=n_boot, seed=seed)
    per_button = {}
    for b, name in enumerate(pressed):
        d = np.stack([r["delta"][b] for r in test])
        m = d.mean(0)
        top = np.argsort(-np.abs(m))[:N_TOP_FEATURES]
        per_button[name] = {
            "ratio_median": float(np.nanmedian([r["ratios"][b] for r in test])),
            "read_right": float(np.mean([r["guess"][b] == name for r in test])),
            "top_features": [{"id": int(i), "mean_change": float(m[i])} for i in top],
        }
    result = {
        "schema": SCHEMA,
        "model": model.name,
        "model_info": model.info,
        "layer": layer,
        "seed": seed,
        "n_boot": n_boot,
        "rules": {"different": f"nearest-centroid reading of the pressed button (chance {1 / len(pressed):.3f}), lo >= {DIFFERENT}",
                  "visible": f"median |delta| / |one clip step| per transition, mean lo >= {VISIBLE}",
                  "move_m": MAXNORM, "grip": GRIP_MAX, "buttons": names},
        "sae": {"n_latents": n_latents, "k": k, "steps": steps, "stride": stride, "rows": n_rows,
                "final_fvu": curve[-1]["fvu"], "health": health},
        "n_selection_transitions": len(rows[0]),
        "n_test_transitions": len(test),
        "n_test_episodes": len({r["episode"] for r in test}),
        "different": different,
        "visible": visible,
        "on_motion": on_motion,
        "buttons": per_button,
        "verdict": verdict(different, visible),
        "transitions": [{key: r[key] for key in ("clip_id", "episode", "t", "ratio", "read_right", "on_motion", "guess")} for r in test],
    }
    (out_dir / "action_buttons.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    return result
