"""``ii action-circuit``: is a world model's action effect carried by a small circuit inside its predictor?

Setting: an action-conditioned latent world model whose predictor is a DINO-WM style ViT (each token is a
patch's visual feature with the proprio and action embeddings concatenated; layers of attention then
MLP, a block-causal mask over frames). The question is about one known effect: how the action moves a
quantity a linear probe reads from the predicted next latent (on Push-T, where the pushed block ends up).

For each transition the predictor runs twice: with the real last action (``clean``) and with that action
set to "stand still" (``cf``). ``delta = r(clean) - r(cf)`` is the action's effect on the readout ``r``.

Nodes are the predictor's attention heads (their output before the out-projection) and the latents of a
TopK transcoder trained on each MLP (input: the MLP's LayerNorm output; target: the MLP's output). A node
is patched by giving it its clean value, at every token, inside the cf run. MLP latents are patched
exactly: ``mlp_out = MLP(x) + W_dec[:, S] (f_clean[S] - f_S(x))``, so the transcoder's error term stays
live and an empty set changes nothing. Recovery of a set over transitions ``i`` is
``sum_i <r(patched_i) - r(cf_i), delta_i> / sum_i |delta_i|^2`` (1 = the set carries the whole effect).

Episodes split into two folds. On one fold every node is scored by attribution patching (gradient of
``<r, delta / |delta|^2>`` in the cf run times the clean-minus-cf node value, summed over tokens); the
top ``K`` nodes are then patched exactly on the other fold. Controls: ``N_RAND`` random sets of ``K``
live nodes, the same pipeline on an untrained copy of the predictor, and gate 0 (the probe must read the
quantity, and the predicted action effect must track the simulator's true one).

Verdict, fixed before any real run (thresholds below), on held-out transitions where the true action
effect is at least ``MOVE_MIN`` with a 95% interval from resampling whole episodes:

- ``unclear`` (no effect to trace) if gate 0 fails: probe R^2 under ``GATE_R2`` or predicted-vs-true
  effect correlation under ``GATE_CORR``;
- ``yes`` if the trained model's top-``K`` recovery has its lower end at or above ``YES_LO`` (0.70), the
  random sets' 95th percentile is at most ``RAND_MAX`` (0.10), and the untrained copy does not pass the
  same two tests;
- ``no`` if the trained top-``K`` recovery is under ``NO_MAX`` (0.40);
- ``unclear`` otherwise.

``--tiny planted`` runs the whole pipeline on a small random predictor with a planted action pathway
(four MLP units in block 0 are the only parts that read the action, and they write the readout), the
positive control; ``--tiny diffuse`` lets every part read the action. Offline; never a finding.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCHEMA = "action-circuit/v1"
K = 20
N_RAND = 50
YES_LO = 0.70
RAND_MAX = 0.10
NO_MAX = 0.40
GATE_R2 = 0.80
GATE_CORR = 0.50
MOVE_MIN = 5.0  # pixels on Push-T's 512 px board
TOPK_CURVE = (1, 2, 5, 10, 20, 50, 100)


# --------------------------------------------------------------------------------------------- data


@dataclass
class CircuitData:
    """Predictor inputs and readout for paired transitions (real last action vs standing still)."""

    feats_clean: torch.Tensor  # [N, L, D] predictor input tokens (all context frames)
    feats_cf: torch.Tensor  # [N, L, D] same with the last action replaced
    out_tokens: int  # the last ``out_tokens`` tokens are the predicted next frame
    vis_dim: int  # the readout reads output channels [:vis_dim]
    readout_w: torch.Tensor  # [Q, out_tokens * vis_dim]
    readout_b: torch.Tensor  # [Q]
    episode: np.ndarray  # [N] episode id of each transition
    true_delta: np.ndarray  # [N, Q] the simulator's action effect on the quantity (same units as readout)
    probe_r2: float = float("nan")  # held-out R^2 of the probe on encoder latents
    info: dict = field(default_factory=dict)

    def readout(self, out: torch.Tensor) -> torch.Tensor:
        z = out[:, -self.out_tokens :, : self.vis_dim].reshape(len(out), -1).float()
        w, b = self.readout_w.to(z.device), self.readout_b.to(z.device)
        with torch.autocast(z.device.type, enabled=False):
            return z @ w.T + b

    def subset(self, idx: np.ndarray) -> "CircuitData":
        t = torch.as_tensor(idx, dtype=torch.long)
        return CircuitData(self.feats_clean[t], self.feats_cf[t], self.out_tokens, self.vis_dim, self.readout_w,
                           self.readout_b, self.episode[idx], self.true_delta[idx], self.probe_r2, self.info)


# --------------------------------------------------------------------------------------------- model access


def _layers(pred: nn.Module):
    return pred.transformer.layers


def _n_heads(pred: nn.Module) -> int:
    return int(_layers(pred)[0][0].heads)


class Interventions:
    """What a forward pass changes: clean values for chosen heads / transcoder latents, or zero probes."""

    def __init__(self):
        self.heads: dict[int, list[int]] = {}
        self.lat: dict[int, torch.Tensor] = {}  # layer -> latent ids
        self.clean_o: dict[int, torch.Tensor] = {}  # layer -> [B, H, N, dh]
        self.clean_f: dict[int, torch.Tensor] = {}  # layer -> [B, N, |S|] clean latent values
        self.head_probe: dict[int, torch.Tensor] = {}
        self.lat_probe: dict[int, torch.Tensor] = {}


def forward(pred: nn.Module, x: torch.Tensor, *, tcs=None, iv: Interventions | None = None, record: bool = False):
    """The ViT predictor's forward pass, written out so heads and MLP latents can be read and changed.

    Returns (output tokens, record) where record holds every layer's head outputs ``o`` and, when
    transcoders are given, their latent activations ``f`` (dense, [B, N, width])."""
    rec = {"o": [], "f": []}
    n = x.shape[1]
    x = x + pred.pos_embedding[:, :n]
    for li, (attn, ff) in enumerate(_layers(pred)):
        h = attn.norm(x)
        q, k, v = attn.to_qkv(h).chunk(3, dim=-1)
        b = x.shape[0]
        q, k, v = (t.view(b, n, attn.heads, -1).transpose(1, 2) for t in (q, k, v))
        dots = (q @ k.transpose(-1, -2)) * attn.scale
        dots = dots.masked_fill(attn.bias[:, :, :n, :n] == 0, float("-inf"))
        o = dots.softmax(dim=-1) @ v  # [B, H, N, dh]
        if iv is not None and li in iv.heads and iv.heads[li]:
            hs = iv.heads[li]
            o = o.clone()
            o[:, hs] = iv.clean_o[li][:, hs]
        if iv is not None and li in iv.head_probe:
            o = o + iv.head_probe[li]
        if record:
            rec["o"].append(o.detach())
        x = x + attn.to_out(o.transpose(1, 2).reshape(b, n, -1))
        y = ff(x)
        if tcs is not None:
            tc = tcs[li]
            hin = ff.net[0](x)
            need_f = record or (iv is not None and (li in iv.lat or li in iv.lat_probe))
            if need_f:
                f = tc.encode(hin)
                if record:
                    rec["f"].append(f.detach())
                if iv is not None and li in iv.lat and len(iv.lat[li]):
                    ids = iv.lat[li]
                    y = y + (iv.clean_f[li] - f[..., ids]) @ tc.W_dec[ids]
            if iv is not None and li in iv.lat_probe:
                y = y + iv.lat_probe[li] @ tc.W_dec
        x = x + y
    return pred.transformer.norm(x), rec


# --------------------------------------------------------------------------------------------- transcoders


class Transcoder(nn.Module):
    """TopK transcoder: LayerNorm'd MLP input -> MLP output."""

    def __init__(self, d_in: int, d_out: int, width: int, k: int, *, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        w = torch.randn(width, d_in, generator=g) / math.sqrt(d_in)
        self.W_enc = nn.Parameter(w.clone())
        self.b_enc = nn.Parameter(torch.zeros(width))
        self.W_dec = nn.Parameter(torch.randn(width, d_out, generator=g) / math.sqrt(width))
        self.b_dec = nn.Parameter(torch.zeros(d_out))
        self.k = k

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = F.relu(x @ self.W_enc.T + self.b_enc)
        top = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter(-1, top.indices, top.values)

    def forward(self, x):
        return self.encode(x) @ self.W_dec + self.b_dec


def collect_mlp_io(pred: nn.Module, feats: list[torch.Tensor], *, batch: int, max_tokens: int, seed: int, device):
    """(LayerNorm'd MLP input, MLP output) per layer, on a random subset of tokens."""
    g = torch.Generator().manual_seed(seed)
    ins = [[] for _ in _layers(pred)]
    outs = [[] for _ in _layers(pred)]
    total = sum(len(f) for f in feats) * feats[0].shape[1]
    keep = min(1.0, max_tokens / max(total, 1))
    hooks = []
    for li, (_attn, ff) in enumerate(_layers(pred)):
        def hook(mod, inp, out, li=li):
            hin = mod.net[0](inp[0]).flatten(0, 1)
            o = out.flatten(0, 1)
            m = torch.rand(len(hin), generator=g) < keep
            ins[li].append(hin[m.to(hin.device)].float().cpu())
            outs[li].append(o[m.to(o.device)].float().cpu())
        hooks.append(ff.register_forward_hook(hook))
    try:
        with torch.no_grad():
            for f in feats:
                for i in range(0, len(f), batch):
                    forward(pred, f[i : i + batch].to(device))
    finally:
        for h in hooks:
            h.remove()
    return [torch.cat(a) for a in ins], [torch.cat(a) for a in outs]


def train_transcoder(x: torch.Tensor, y: torch.Tensor, *, width: int, k: int, steps: int, seed: int, device,
                     lr: float = 1e-3, batch: int = 4096) -> tuple[Transcoder, float]:
    """Returns the transcoder and its fraction of variance unexplained on the last 10% of tokens (held out)."""
    n = len(x)
    split = int(n * 0.9)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    tr, te = perm[:split], perm[split:]
    tc = Transcoder(x.shape[1], y.shape[1], width, k, seed=seed).to(device)
    with torch.no_grad():
        tc.b_dec.copy_(y[tr].mean(0).to(device))
    opt = torch.optim.Adam(tc.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed + 1)
    var = y[tr].var(0).sum().item() + 1e-12
    for step in range(steps):
        idx = tr[torch.randint(len(tr), (min(batch, len(tr)),), generator=g)]
        xb, yb = x[idx].to(device), y[idx].to(device)
        loss = (tc(xb) - yb).pow(2).sum(-1).mean() / var
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            tc.W_dec.data /= tc.W_dec.data.norm(dim=1, keepdim=True).clamp_min(1e-6) / 1.0
    with torch.no_grad():
        err = (tc(x[te].to(device)) - y[te].to(device)).pow(2).sum(-1).mean().item()
        fvu = err / (y[te].var(0).sum().item() + 1e-12)
    tc.eval()
    for p in tc.parameters():
        p.requires_grad_(False)
    return tc, float(fvu)


# --------------------------------------------------------------------------------------------- nodes


@dataclass(frozen=True)
class Node:
    kind: str  # "head" | "lat"
    layer: int
    index: int

    def name(self) -> str:
        return f"L{self.layer}.{'H' if self.kind == 'head' else 'f'}{self.index}"


def _iv_for(nodes, clean_rec, tcs) -> Interventions:
    iv = Interventions()
    by_layer_h: dict[int, list[int]] = {}
    by_layer_f: dict[int, list[int]] = {}
    for nd in nodes:
        (by_layer_h if nd.kind == "head" else by_layer_f).setdefault(nd.layer, []).append(nd.index)
    for li, hs in by_layer_h.items():
        iv.heads[li] = sorted(hs)
        iv.clean_o[li] = clean_rec["o"][li]
    for li, fs in by_layer_f.items():
        ids = torch.tensor(sorted(fs), dtype=torch.long, device=clean_rec["f"][li].device)
        iv.lat[li] = ids
        iv.clean_f[li] = clean_rec["f"][li][..., ids]
    return iv


def _amp(device):
    """fp16 autocast on CUDA (the readout itself stays fp32); a no-op on CPU."""
    dev = torch.device(device)
    return torch.autocast("cuda", dtype=torch.float16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)


def attribution_scores(pred, tcs, data: CircuitData, *, batch: int, device) -> tuple[list[Node], np.ndarray, np.ndarray]:
    """Per node, the mean over transitions of its attribution-patching estimate of recovery."""
    nl = len(_layers(pred))
    nh = _n_heads(pred)
    width = tcs[0].W_dec.shape[0]
    nodes = [Node("head", li, h) for li in range(nl) for h in range(nh)] + [
        Node("lat", li, j) for li in range(nl) for j in range(width)]
    total = np.zeros(len(nodes))
    fired = np.zeros(nl * width)
    cnt = 0
    for i in range(0, len(data.feats_clean), batch):
        xc = data.feats_clean[i : i + batch].to(device)
        xf = data.feats_cf[i : i + batch].to(device)
        with torch.no_grad(), _amp(device):
            oc, rc = forward(pred, xc, tcs=tcs, record=True)
            of, rf = forward(pred, xf, tcs=tcs, record=True)
            d = data.readout(oc) - data.readout(of)
            u = d / d.pow(2).sum(-1, keepdim=True).clamp_min(1e-12)
        iv = Interventions()
        for li in range(nl):
            iv.head_probe[li] = torch.zeros_like(rf["o"][li], requires_grad=True)
            iv.lat_probe[li] = torch.zeros_like(rf["f"][li], requires_grad=True)
        with _amp(device):
            out, _ = forward(pred, xf, tcs=tcs, iv=iv)
        m = (data.readout(out) * u).sum()
        grads = torch.autograd.grad(m, [iv.head_probe[li] for li in range(nl)] + [iv.lat_probe[li] for li in range(nl)])
        hs, fs = grads[:nl], grads[nl:]
        with torch.no_grad():
            head_attr = torch.stack([(hs[li].float() * (rc["o"][li] - rf["o"][li]).float()).sum(dim=(2, 3))
                                     for li in range(nl)], 1)
            lat_attr = torch.stack([(fs[li].float() * (rc["f"][li] - rf["f"][li]).float()).sum(dim=1) for li in range(nl)], 1)
            total[: nl * nh] += head_attr.sum(0).flatten().double().cpu().numpy()
            total[nl * nh :] += lat_attr.sum(0).flatten().double().cpu().numpy()
            fired += torch.stack([((rc["f"][li] > 0) | (rf["f"][li] > 0)).float().mean(1).sum(0) for li in range(nl)]
                                 ).flatten().double().cpu().numpy()
        cnt += len(xc)
    live = np.concatenate([np.ones(nl * nh, bool), fired / max(cnt, 1) > 0])
    return nodes, total / max(cnt, 1), live


def patch_effects(pred, tcs, data: CircuitData, node_sets: list[list[Node]], *, batch: int, device) -> np.ndarray:
    """Per set and transition: (<r(patched) - r(cf), delta>, |delta|^2). Shape [n_sets, N, 2]."""
    res = np.zeros((len(node_sets), len(data.feats_clean), 2))
    for i in range(0, len(data.feats_clean), batch):
        xc = data.feats_clean[i : i + batch].to(device)
        xf = data.feats_cf[i : i + batch].to(device)
        with torch.no_grad(), _amp(device):
            oc, rc = forward(pred, xc, tcs=tcs, record=True)
            of, _ = forward(pred, xf, tcs=tcs)
            rcl, rcf = data.readout(oc), data.readout(of)
            d = rcl - rcf
            dd = d.pow(2).sum(-1)
            for s, nodes in enumerate(node_sets):
                if nodes:
                    op, _ = forward(pred, xf, tcs=tcs, iv=_iv_for(nodes, rc, tcs))
                    num = ((data.readout(op) - rcf) * d).sum(-1)
                else:
                    num = torch.zeros_like(dd)
                res[s, i : i + len(xc), 0] = num.double().cpu().numpy()
                res[s, i : i + len(xc), 1] = dd.double().cpu().numpy()
    return res


def recovery(eff: np.ndarray, episode: np.ndarray, *, n_boot: int = 1000, seed: int = 0) -> dict:
    """Ratio of sums, with a 95% interval from resampling whole episodes."""
    est = float(eff[:, 0].sum() / max(eff[:, 1].sum(), 1e-12))
    eps = np.unique(episode)
    rng = np.random.default_rng(seed)
    num = np.array([eff[episode == e, 0].sum() for e in eps])
    den = np.array([eff[episode == e, 1].sum() for e in eps])
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(len(eps), size=len(eps))
        boots.append(num[pick].sum() / max(den[pick].sum(), 1e-12))
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (est, est)
    return {"recovery": est, "lo": float(lo), "hi": float(hi), "n": int(len(eff)), "episodes": int(len(eps))}


# --------------------------------------------------------------------------------------------- one model


def fold_of(episode: np.ndarray) -> np.ndarray:
    eps = np.unique(episode)
    rank = {e: i for i, e in enumerate(eps)}
    return np.array([rank[e] % 2 for e in episode])


def analyse(pred: nn.Module, data: CircuitData, *, width: int, k_tc: int, tc_steps: int, max_tokens: int,
            k: int = K, n_rand: int = N_RAND, batch: int = 16, seed: int = 0, device="cpu", max_eval: int = 300,
            log=print) -> dict:
    """Train transcoders, pick the top-``k`` nodes on each fold and patch them on the other one."""
    pred = pred.to(device).eval()
    for p in pred.parameters():
        p.requires_grad_(False)
    log(f"  collecting MLP activations ({max_tokens} tokens per layer)")
    ins, outs = collect_mlp_io(pred, [data.feats_clean, data.feats_cf], batch=batch, max_tokens=max_tokens, seed=seed,
                               device=device)
    tcs, fvus = [], []
    for li, (xi, yi) in enumerate(zip(ins, outs)):
        tc, fvu = train_transcoder(xi, yi, width=width, k=k_tc, steps=tc_steps, seed=seed + li, device=device)
        tcs.append(tc)
        fvus.append(fvu)
        log(f"  transcoder layer {li}: FVU {fvu:.3f}")
    del ins, outs
    nl, nh = len(_layers(pred)), _n_heads(pred)
    folds = fold_of(data.episode)
    moving = np.linalg.norm(data.true_delta, axis=1) >= data.info.get("move_min", MOVE_MIN)
    rng = np.random.default_rng(seed)
    held = {"top": [], "rand": [[] for _ in range(n_rand)], "curve": {c: [] for c in TOPK_CURVE}, "ep": []}
    picks = {}
    for fold in (0, 1):
        sel = np.where((folds == fold) & moving)[0]
        test = np.where((folds != fold) & moving)[0]
        if len(test) > max_eval:  # held-out transitions patched per fold (a random subset, for cost)
            test = np.sort(rng.choice(test, size=max_eval, replace=False))
        if len(sel) == 0 or len(test) == 0:
            continue
        nodes, score, live = attribution_scores(pred, tcs, data.subset(sel), batch=batch, device=device)
        order = np.argsort(-score)
        top = [nodes[j] for j in order[:k]]
        picks[fold] = [{"node": nodes[j].name(), "score": float(score[j])} for j in order[:k]]
        live_idx = np.where(live)[0]
        rand_sets = [[nodes[j] for j in rng.choice(live_idx, size=min(k, len(live_idx)), replace=False)]
                     for _ in range(n_rand)]
        curve_sets = [[nodes[j] for j in order[:c]] for c in TOPK_CURVE]
        sets = [top] + rand_sets + curve_sets
        log(f"  fold {fold}: patching {len(sets)} node sets on {len(test)} held-out transitions")
        eff = patch_effects(pred, tcs, data.subset(test), sets, batch=batch, device=device)
        held["top"].append(eff[0])
        for r in range(n_rand):
            held["rand"][r].append(eff[1 + r])
        for c_i, c in enumerate(TOPK_CURVE):
            held["curve"][c].append(eff[1 + n_rand + c_i])
        held["ep"].append(data.episode[test])
    if not held["top"]:
        return {"error": "no moving transitions in one of the folds"}
    ep = np.concatenate(held["ep"])
    top = recovery(np.concatenate(held["top"]), ep, seed=seed)
    rand = [recovery(np.concatenate(r), ep, n_boot=0)["recovery"] for r in held["rand"]]
    curve = {str(c): recovery(np.concatenate(v), ep, n_boot=0)["recovery"] for c, v in held["curve"].items()}
    rand_p95 = float(np.percentile(rand, 95)) if rand else float("nan")
    passes = bool(top["lo"] >= YES_LO and rand_p95 <= RAND_MAX)
    return {
        "top": top, "random": {"p95": rand_p95, "mean": float(np.mean(rand)), "max": float(np.max(rand)), "n": len(rand)},
        "curve": curve, "passes": passes, "picks": picks, "transcoder_fvu": fvus,
        "nodes": {"heads": nl * nh, "latents": nl * tcs[0].W_dec.shape[0]},
    }


def gate0(pred: nn.Module, data: CircuitData, *, batch: int = 16, device="cpu") -> dict:
    """Does the probe read the quantity, and does the predicted action effect track the true one?"""
    pred = pred.to(device).eval()
    moving = np.linalg.norm(data.true_delta, axis=1) >= data.info.get("move_min", MOVE_MIN)
    pd = []
    with torch.no_grad():
        for i in range(0, len(data.feats_clean), batch):
            oc, _ = forward(pred, data.feats_clean[i : i + batch].to(device))
            of, _ = forward(pred, data.feats_cf[i : i + batch].to(device))
            pd.append((data.readout(oc) - data.readout(of)).double().cpu().numpy())
    pd = np.concatenate(pd)
    a, b = pd[moving].ravel(), data.true_delta[moving].ravel()
    corr = float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else float("nan")
    scale = float((a * b).sum() / max((b * b).sum(), 1e-12)) if len(a) else float("nan")
    ok = bool(data.probe_r2 >= GATE_R2 and corr >= GATE_CORR)
    return {"probe_r2": data.probe_r2, "effect_corr": corr, "effect_scale": scale, "moving": int(moving.sum()),
            "n": int(len(moving)), "passes": ok,
            "pred_effect_norm": float(np.linalg.norm(pd[moving], axis=1).mean()) if moving.any() else 0.0,
            "true_effect_norm": float(np.linalg.norm(data.true_delta[moving], axis=1).mean()) if moving.any() else 0.0}


def verdict(g0: dict, trained: dict, untrained: dict) -> tuple[str, str]:
    if not g0["passes"]:
        return "unclear", "gate 0 failed: no readable action effect to trace"
    t = trained["top"]["recovery"]
    if trained["passes"] and not untrained.get("passes", False):
        return "yes", f"top {K} nodes carry {t:.0%} (lo {trained['top']['lo']:.0%}); random p95 {trained['random']['p95']:.0%}"
    if t < NO_MAX:
        return "no", f"top {K} nodes carry only {t:.0%} of the action effect"
    if trained["passes"] and untrained.get("passes", False):
        return "unclear", "the untrained predictor passes too: sparsity is not learned"
    return "unclear", f"top {K} nodes carry {t:.0%} (lo {trained['top']['lo']:.0%}), between the bars"


def reset_weights(module: nn.Module, *, seed: int = 0) -> nn.Module:
    """Seeded random re-init of every parameter (Linear/LayerNorm by their own init; others normal 0.02)."""
    torch.manual_seed(seed)
    for m in module.modules():
        if hasattr(m, "reset_parameters") and m is not module:
            m.reset_parameters()
    for name, p in module.named_parameters(recurse=False):
        with torch.no_grad():
            p.normal_(0, 1.0 if "pos" in name else 0.02)
    return module


def run_action_circuit(pred: nn.Module, data: CircuitData, untrained_pred: nn.Module, untrained_data: CircuitData,
                       out: Path, *, width: int, k_tc: int, tc_steps: int, max_tokens: int, n_rand: int = N_RAND,
                       batch: int = 16, seed: int = 0, device="cpu", info: dict | None = None, max_eval: int = 300,
                       log=print) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log("gate 0")
    g0 = gate0(pred, data, batch=batch, device=device)
    log(f"  {g0}")
    kw = dict(width=width, k_tc=k_tc, tc_steps=tc_steps, max_tokens=max_tokens, n_rand=n_rand, batch=batch, seed=seed,
              device=device, max_eval=max_eval, log=log)
    log("trained predictor")
    tr = analyse(pred, data, **kw)
    log(f"  top {tr.get('top')} random {tr.get('random')}")
    log("untrained predictor")
    g0u = gate0(untrained_pred, untrained_data, batch=batch, device=device)
    un = analyse(untrained_pred, untrained_data, **kw)
    log(f"  top {un.get('top')} random {un.get('random')}")
    v, why = verdict(g0, tr, un)
    res = {"schema": SCHEMA, "verdict": v, "why": why,
           "rule": {"K": K, "YES_LO": YES_LO, "RAND_MAX": RAND_MAX, "NO_MAX": NO_MAX, "GATE_R2": GATE_R2,
                    "GATE_CORR": GATE_CORR, "move_min": data.info.get("move_min", MOVE_MIN), "n_rand": n_rand},
           "gate0": g0, "trained": tr, "untrained": {"gate0": g0u, **un},
           "settings": {"width": width, "k": k_tc, "tc_steps": tc_steps, "max_tokens": max_tokens, "seed": seed,
                        "max_eval_per_fold": max_eval},
           "info": {**(info or {}), **data.info}}
    (out / "action_circuit.json").write_text(json.dumps(res, indent=2))
    return res


# --------------------------------------------------------------------------------------------- tiny control


class _Attn(nn.Module):
    def __init__(self, dim, heads, dim_head, n_tok, n_frames):
        super().__init__()
        self.heads, self.scale = heads, dim_head**-0.5
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, heads * dim_head * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(heads * dim_head, dim))
        p = n_tok // n_frames
        m = torch.zeros(n_tok, n_tok)
        for i in range(n_frames):
            m[i * p : (i + 1) * p, : (i + 1) * p] = 1
        self.register_buffer("bias", m[None, None])


class _FF(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(0.0),
                                 nn.Linear(hidden, dim), nn.Dropout(0.0))

    def forward(self, x):
        return self.net(x)


class _Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, hidden, n_tok, n_frames):
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleList([_Attn(dim, heads, dim_head, n_tok, n_frames), _FF(dim, hidden)])
                                     for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)


class TinyPredictor(nn.Module):
    """Same layout as jepa-wms' ``ViTPredictor`` (what ``forward`` reads), small."""

    def __init__(self, dim=40, depth=3, heads=4, dim_head=16, hidden=128, n_tok=32, n_frames=2, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.pos_embedding = nn.Parameter(torch.randn(1, n_tok, dim) * 0.1)
        self.transformer = _Transformer(dim, depth, heads, dim_head, hidden, n_tok, n_frames)

    def forward(self, x):
        return forward(self, x)[0]


def tiny_setup(mode: str, *, n_episodes: int = 40, steps: int = 8, seed: int = 0):
    """A tiny predictor with a known action pathway, its untrained copy and synthetic paired transitions."""
    vis, act, P, T = 32, 8, 16, 2
    dim = vis + act
    pred = TinyPredictor(dim=dim, n_tok=P * T, n_frames=T, seed=seed)
    g = torch.Generator().manual_seed(seed + 7)
    u = torch.randn(2, P, vis, generator=g)
    u = u / u.flatten(1).norm(dim=1)[:, None, None]
    with torch.no_grad():
        for li, (attn, ff) in enumerate(pred.transformer.layers):
            if mode == "planted":
                attn.to_qkv.weight[:, vis:] = 0  # attention cannot read the action
                ff.net[1].weight[:, vis:] = 0  # nor can any MLP unit ...
            else:
                attn.to_qkv.weight[:, vis:] *= 3.0
                ff.net[1].weight[:, vis:] *= 3.0
        if mode == "planted":  # ... except four units in block 0, which write the readout directions
            ff0 = pred.transformer.layers[0][1].net
            ff0[1].weight[:4] = 0
            ff0[1].bias[:4] = 0
            for j in range(4):
                ff0[1].weight[j, vis + j] = 6.0
            ff0[4].weight[:, :4] = 0
            # unit j writes +/- u_{j % 2} into every token's visual channels (the readout sums them)
            ff0[4].weight[:vis, 0] = 2.0 * u[0].mean(0) * P
            ff0[4].weight[:vis, 1] = 2.0 * u[1].mean(0) * P
            ff0[4].weight[:vis, 2] = -2.0 * u[0].mean(0) * P
            ff0[4].weight[:vis, 3] = -2.0 * u[1].mean(0) * P
    n = n_episodes * steps
    base = torch.randn(n, P * T, dim, generator=g)
    base[:, :, vis:] = 0
    a = torch.randn(n, act, generator=g)
    clean, cf = base.clone(), base.clone()
    clean[:, P:, vis:] = a[:, None, :]
    readout_w = u.reshape(2, -1)
    readout_b = torch.zeros(2)
    episode = np.repeat(np.arange(n_episodes), steps)
    with torch.no_grad():
        d = CircuitData(clean, cf, P, vis, readout_w, readout_b, episode, np.zeros((n, 2)))
        oc, of = pred(clean), pred(cf)
        true_delta = (d.readout(oc) - d.readout(of)).numpy()
    data = CircuitData(clean, cf, P, vis, readout_w, readout_b, episode, true_delta, probe_r2=1.0,
                       info={"tiny": mode, "move_min": 0.0})
    untrained = reset_weights(copy.deepcopy(pred), seed=seed + 100)
    return pred, data, untrained, data
