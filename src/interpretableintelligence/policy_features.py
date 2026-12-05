"""``ii policy-features``: do a robot policy's SAE features steer its action, beyond random features and dictionaries?

The question behind a live robot tab in the playground: switch one of the policy's features off and watch where
it pushes change. That is only worth building if a few learned features move the action visibly, more than other
features that are just as active, and more than what an untrained dictionary's picks do.

Method (fixed in this file, two episode folds):

1. Capture the policy's vision tokens (``harness.tokens``) on every state; train a BatchTopK SAE on fold A's tokens
   (``sae_batchtopk``) and build ``N_UNTRAINED`` untrained SAEs (the trainer's init, threshold for the same ``k``:
   research rule 4's dictionary).
2. Picker, fold A only: remove each of the ``candidates`` most used latents alone (``x - a_j * W_dec[j]``, the SAE's
   error term kept, so an empty edit is the policy itself) on ``pick_states`` states and rank them by how far the
   action's direction moves; the top ``K`` form the picked set. The same picker runs on each untrained SAE.
3. Held out, fold B: on every state where at least one picked latent fires, remove the picked set, each untrained
   SAE's picked set, and ``N_RANDOM`` random sets of ``K`` other latents that fire on that same state.

A state is a win when the picked set's direction change is at least ``WIN_RATIO`` times the largest of the other
arms. Verdict (``rule``): ``yes`` when the win rate is at least ``YES_RATE``, the picked change is at least
``VISIBLE`` of the policy's typical push, the picked latents fire on at least ``MIN_COVERAGE`` of fold B's states,
and gate 0 holds (SAE EV at least ``MIN_EV`` on fold B; switching all vision tokens to their mean moves the action at
least ``VISIBLE`` of a push, so the policy uses its eyes at all). ``no`` when the win rate is below ``NO_RATE`` or the
change is not visible; ``unclear`` otherwise, or when gate 0 fails.

A *harness* hides the policy: ``episode`` (one int per state), ``tokens(idx) -> [b, N, D]`` and
``direction(idx, tokens) -> [b, 2]`` (deterministic: the same noise for the same state). :func:`tiny_setup` builds a
CPU stand-in with a planted pathway (positive control) or an action that ignores every feature (negative control);
``adapters/lerobot_pusht.py`` is LeRobot's Push-T diffusion policy. Offline; never a finding.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from interpretableintelligence import sae_batchtopk as sb

K = 3
N_UNTRAINED = 5
N_RANDOM = 10
WIN_RATIO = 2.0
YES_RATE = 0.6
NO_RATE = 0.4
VISIBLE = 0.25
MIN_COVERAGE = 0.2
MIN_EV = 0.6
RULE = (
    f"win = picked change >= {WIN_RATIO}x the largest of {N_RANDOM} random active-latent sets and {N_UNTRAINED} "
    f"untrained-SAE picks on the same held-out state; yes: win rate >= {YES_RATE}, median picked change >= {VISIBLE} "
    f"of the median push, coverage >= {MIN_COVERAGE}, gate 0 (EV >= {MIN_EV}, vision matters); no: win rate < "
    f"{NO_RATE} or change not visible; else unclear"
)


@dataclass
class Settings:
    width: int = 2048
    k: int = 16
    sae_steps: int = 3000
    batch_tokens: int = 2048
    candidates: int = 128
    pick_states: int = 48
    eval_states: int = 300
    batch: int = 64
    seed: int = 0


def folds(episode: np.ndarray, seed: int = 0) -> np.ndarray:
    """0 or 1 per state: a seeded half of the episodes each."""
    eps = np.unique(episode)
    perm = np.random.default_rng(seed).permutation(len(eps))
    fold = {int(e): int(perm[i] % 2) for i, e in enumerate(eps)}
    return np.array([fold[int(e)] for e in episode])


def encode(w: dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """JumpReLU-at-threshold codes [..., M] of raw rows [..., D]."""
    shape = x.shape
    pre = sb.pre_activations(w, x.reshape(-1, shape[-1]))
    codes = pre * (pre > w["threshold"].reshape(-1)[0].to(pre.device))
    return codes.reshape(*shape[:-1], -1)


def removal(w: dict[str, torch.Tensor], codes: torch.Tensor, latents) -> torch.Tensor:
    """The raw-unit contribution [..., D] of ``latents`` to the tokens their ``codes`` [..., M] came from."""
    idx = torch.as_tensor(list(latents), dtype=torch.long, device=codes.device)
    if idx.numel() == 0:
        return torch.zeros(*codes.shape[:-1], w["W_dec"].shape[1], device=codes.device)
    scale = w["norm_scale"].reshape(-1).to(codes.device)
    return (codes[..., idx] @ w["W_dec"][idx].to(codes.device)) * scale


def _directions(harness, idx: np.ndarray, toks: torch.Tensor, batch: int) -> torch.Tensor:
    out = []
    for s in range(0, len(idx), batch):
        out.append(harness.direction(idx[s : s + batch], toks[s : s + batch]).float().cpu())
    return torch.cat(out)


def _capture(harness, idx: np.ndarray, batch: int) -> torch.Tensor:
    return torch.cat([harness.tokens(idx[s : s + batch]).float().cpu() for s in range(0, len(idx), batch)])


def pick(harness, w, idx: np.ndarray, toks: torch.Tensor, base: torch.Tensor, n_candidates: int, batch: int) -> dict:
    """Rank the ``n_candidates`` most used latents on ``idx`` by the mean direction change their removal causes."""
    codes = encode(w, toks)  # [n, N, M]
    use = codes.sum(dim=(0, 1))
    cands = torch.argsort(use, descending=True)[:n_candidates]
    cands = [int(c) for c in cands if use[int(c)] > 0]
    effect = []
    for c in cands:
        edited = toks - removal(w, codes, [c])
        moved = _directions(harness, idx, edited, batch)
        effect.append(float((moved - base).norm(dim=-1).mean()))
    order = np.argsort(effect)[::-1]
    picked = [cands[i] for i in order[:K]]
    return {"picked": picked, "candidates": len(cands),
            "top": [{"latent": cands[i], "effect": effect[i]} for i in order[:10]]}


def _boot_rate(wins: np.ndarray, episode: np.ndarray, seed: int, n_boot: int = 2000) -> tuple[float, float]:
    eps = np.unique(episode)
    by = [wins[episode == e] for e in eps]
    rng = np.random.default_rng(seed)
    rates = []
    for _ in range(n_boot):
        pickd = rng.integers(0, len(eps), len(eps))
        w = np.concatenate([by[i] for i in pickd])
        rates.append(w.mean() if len(w) else 0.0)
    return float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))


def _angle(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    cos = torch.nn.functional.cosine_similarity(a, b, dim=-1).clamp(-1, 1)
    return torch.rad2deg(torch.acos(cos))


def verdict(gate0: dict, held: dict) -> tuple[str, str]:
    if not gate0["pass"]:
        return "unclear", f"gate 0 failed: {gate0['why']}"
    rate, visible, coverage = held["win_rate"], held["visible"], held["coverage"]
    if rate < NO_RATE:
        return "no", f"picked features beat the controls on {rate:.0%} of held-out states (< {NO_RATE:.0%})"
    if visible < VISIBLE:
        return "no", f"picked change is {visible:.2f} of a typical push (< {VISIBLE})"
    if rate >= YES_RATE and coverage >= MIN_COVERAGE:
        return "yes", f"win rate {rate:.0%}, change {visible:.2f} of a push, on {coverage:.0%} of held-out states"
    return "unclear", f"win rate {rate:.0%}, change {visible:.2f} of a push, coverage {coverage:.0%}"


def run(harness, out: Path, settings: Settings | None = None, info: dict | None = None, log=print) -> dict:
    started = time.perf_counter()
    s = settings or Settings()
    rng = np.random.default_rng(s.seed)
    episode = np.asarray(harness.episode)
    fold = folds(episode, s.seed)
    idx_a = np.flatnonzero(fold == 0)
    idx_b = np.flatnonzero(fold == 1)
    log(f"{len(episode)} states, {len(np.unique(episode))} episodes; fold A {len(idx_a)}, fold B {len(idx_b)}")

    # 1. SAEs.
    toks_a = _capture(harness, idx_a, s.batch)
    n_tok, d = toks_a.shape[1], toks_a.shape[2]
    rows_a = toks_a.reshape(-1, d)
    split_a = sb.Split(rows_a.half(), torch.arange(n_tok).repeat(len(idx_a)), torch.as_tensor(episode[idx_a]).repeat_interleave(n_tok))
    mu, scale = sb.norm_stats(split_a, None, "fit")
    cfg = sb.RetrainConfig(n_latents=s.width, k=s.k, steps=s.sae_steps, batch_tokens=s.batch_tokens, seed=s.seed, norm="fit")
    log(f"training SAE: {split_a.n} tokens of width {d} -> {s.width} latents, k {s.k}")
    trained, _curve = sb.train(split_a, mu, scale, cfg, log=lambda m: None)
    untrained = []
    for r in range(N_UNTRAINED):
        w = sb.untrained_weights(trained, 1000 + s.seed * 100 + r)
        thr, _ = sb.batchtopk_threshold(w, split_a.chunks, s.k)
        w["threshold"] = torch.tensor(thr)
        untrained.append(w)

    # Held-out states (capped) and their base directions.
    eval_b = idx_b if len(idx_b) <= s.eval_states else np.sort(rng.choice(idx_b, s.eval_states, replace=False))
    toks_b = _capture(harness, eval_b, s.batch)
    rows_b = toks_b.reshape(-1, d)
    split_b = sb.Split(rows_b.half(), torch.arange(n_tok).repeat(len(eval_b)), torch.as_tensor(episode[eval_b]).repeat_interleave(n_tok))
    ev = sb.evaluate(trained, split_b)
    ev_value = float(ev["ev_raw"])
    base_b = _directions(harness, eval_b, toks_b, s.batch)
    push = float(base_b.norm(dim=-1).median())

    # Gate 0: the SAE reconstructs, and the action depends on the vision tokens at all.
    mean_tok = rows_a.mean(0)
    blind = _directions(harness, eval_b, mean_tok.expand_as(toks_b).clone(), s.batch)
    vision = float((blind - base_b).norm(dim=-1).median()) / max(push, 1e-8)
    why = []
    if not ev_value >= MIN_EV:
        why.append(f"SAE EV {ev_value:.2f} < {MIN_EV}")
    if not vision >= VISIBLE:
        why.append(f"vision tokens at their mean move the action {vision:.2f} of a push (< {VISIBLE})")
    if not push > 0:
        why.append("the policy does not push")
    gate0 = {"pass": not why, "why": "; ".join(why) or "ok", "ev": ev_value, "vision_effect": vision, "push": push,
             "sae": {key: ev[key] for key in ("alive_latents", "dead_latents", "dense_latents", "l0_mean")}}
    if hasattr(harness, "check"):
        extra = harness.check(log=log)
        gate0["harness"] = extra
        if not extra.get("pass", True):
            gate0["pass"] = False
            gate0["why"] = (gate0["why"] + "; " if why else "") + extra.get("why", "harness check failed")
    log(f"gate 0: {gate0['why']} (EV {ev_value:.3f}, vision {vision:.2f} of a push)")

    # 2. Picker on fold A.
    pick_a = idx_a if len(idx_a) <= s.pick_states else np.sort(rng.choice(idx_a, s.pick_states, replace=False))
    pos = {int(i): j for j, i in enumerate(idx_a)}
    toks_pick = toks_a[[pos[int(i)] for i in pick_a]]
    base_pick = _directions(harness, pick_a, toks_pick, s.batch)
    log(f"picking from {s.candidates} candidates on {len(pick_a)} fold-A states")
    picks = {"trained": pick(harness, trained, pick_a, toks_pick, base_pick, s.candidates, s.batch)}
    for r, w in enumerate(untrained):
        picks[f"untrained{r}"] = pick(harness, w, pick_a, toks_pick, base_pick, s.candidates, s.batch)
    log(f"picked {picks['trained']['picked']}")

    # 3. Held out on fold B.
    chosen = picks["trained"]["picked"]
    codes_b = encode(trained, toks_b)  # [n, N, M]
    active = (codes_b > 0).any(dim=1)  # [n, M]
    covered = active[:, chosen].any(dim=1).numpy()
    sel = np.flatnonzero(covered)
    coverage = float(covered.mean())
    arms: dict[str, list[float]] = {"picked": [], **{f"untrained{r}": [] for r in range(N_UNTRAINED)}, "random_max": []}
    angles = []
    if len(sel):
        ids, tk, base = eval_b[sel], toks_b[sel], base_b[sel]
        moved = _directions(harness, ids, tk - removal(trained, codes_b[sel], chosen), s.batch)
        arms["picked"] = (moved - base).norm(dim=-1).tolist()
        angles = _angle(moved, base).tolist()
        for r, w in enumerate(untrained):
            u = picks[f"untrained{r}"]["picked"]
            moved_u = _directions(harness, ids, tk - removal(w, encode(w, tk), u), s.batch)
            arms[f"untrained{r}"] = (moved_u - base).norm(dim=-1).tolist()
        rand = torch.zeros(len(sel), N_RANDOM)
        for j, i in enumerate(sel):
            pool = [int(m) for m in torch.nonzero(active[i]).flatten() if int(m) not in chosen]
            if len(pool) < K:
                continue
            sets = [rng.choice(pool, K, replace=False).tolist() for _ in range(N_RANDOM)]
            stack = torch.stack([tk[j] - removal(trained, codes_b[i], st) for st in sets])
            moved_r = _directions(harness, np.repeat(ids[j], N_RANDOM), stack, s.batch)
            rand[j] = (moved_r - base[j]).norm(dim=-1)
        arms["random_max"] = rand.max(dim=1).values.tolist()
    picked = np.array(arms["picked"])
    others = np.stack([np.array(arms[k]) for k in arms if k != "picked"]) if len(sel) else np.zeros((1, 0))
    biggest = others.max(axis=0) if len(sel) else np.zeros(0)
    wins = (picked > 0) & (picked >= WIN_RATIO * biggest)
    lo, hi = _boot_rate(wins.astype(float), episode[eval_b[sel]], s.seed) if len(sel) else (0.0, 0.0)
    held = {
        "states": len(eval_b),
        "covered": len(sel),
        "coverage": coverage,
        "win_rate": float(wins.mean()) if len(sel) else 0.0,
        "win_lo": lo,
        "win_hi": hi,
        "visible": float(np.median(picked)) / max(push, 1e-8) if len(sel) else 0.0,
        "median_change": {k: float(np.median(v)) if len(v) else 0.0 for k, v in arms.items()},
        "median_angle_deg": float(np.median(angles)) if angles else 0.0,
    }
    name, why_v = verdict(gate0, held)
    result = {
        "schema": "policy-features/v1",
        "verdict": name,
        "why": why_v,
        "rule": RULE,
        "gate0": gate0,
        "held_out": held,
        "picks": picks,
        "settings": s.__dict__,
        "info": info or {},
        "wall_s": round(time.perf_counter() - started, 1),
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "policy_features.json").write_text(json.dumps(result, indent=1) + "\n")
    sb.save_sae_dir(trained, out / "sae", {"k": s.k, "width": s.width, "d_in": d, "policy": (info or {}).get("model")})
    return result


# ---------------------------------------------------------------------------------------------------------------
# Tiny stand-in (CPU): tokens are sparse sums of known atoms; the action reads either three atoms or only noise.


class TinyHarness:
    def __init__(self, mode: str, *, n_episodes: int = 60, per_episode: int = 20, n_atoms: int = 48, d: int = 64,
                 n_tokens: int = 9, seed: int = 0):
        if mode not in ("planted", "ignores"):
            raise ValueError("--tiny is 'planted' or 'ignores'")
        g = torch.Generator().manual_seed(seed)
        q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
        self.atoms = q[:n_atoms].contiguous()  # orthonormal atoms; the rest of the space is noise only
        self.noise_dirs = q[n_atoms:].contiguous()
        n = n_episodes * per_episode
        self.episode = np.repeat(np.arange(n_episodes), per_episode)
        coef = torch.zeros(n, n_tokens, n_atoms)
        for i in range(n):
            # Every scene holds one of atoms 0-2 (what the planted policy reads) and three others.
            scene = torch.cat([torch.randint(0, 3, (1,), generator=g), 3 + torch.randperm(n_atoms - 3, generator=g)[:3]])
            for t in range(n_tokens):
                on = scene[torch.rand(4, generator=g) < 0.6]
                coef[i, t, on] = 1.0 + torch.rand(len(on), generator=g)
        noise = 0.05 * torch.randn(n, n_tokens, d, generator=g)
        noise += 0.3 * torch.randn(n, n_tokens, len(self.noise_dirs), generator=g) @ self.noise_dirs
        self._tokens = coef @ self.atoms + noise
        self.mode = mode
        if mode == "planted":
            m = torch.zeros(n_atoms, 2)
            m[0], m[1], m[2] = torch.tensor([3.0, 0.0]), torch.tensor([0.0, 3.0]), torch.tensor([-2.0, -2.0])
            self.read = self.atoms.T @ m  # [d, 2]: reads atoms 0, 1, 2 only
        else:
            self.read = self.noise_dirs.T @ (3 * torch.randn(len(self.noise_dirs), 2, generator=g))
        self.offset = torch.tensor([0.2, 0.2])

    def tokens(self, idx) -> torch.Tensor:
        return self._tokens[torch.as_tensor(np.asarray(idx), dtype=torch.long)]

    def direction(self, idx, tokens: torch.Tensor) -> torch.Tensor:
        return tokens.mean(dim=1) @ self.read + self.offset


def tiny_setup(mode: str, seed: int = 0, **kwargs) -> TinyHarness:
    return TinyHarness(mode, seed=seed, **kwargs)


TINY_SETTINGS = Settings(width=256, k=4, sae_steps=1500, batch_tokens=1024, candidates=64, pick_states=48,
                         eval_states=300, batch=256)

