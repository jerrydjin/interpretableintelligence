"""Push-T data and Meta's DINO-WM Push-T world model for ``ii action-circuit``.

Episodes come from jepa-wms' own Push-T simulator (``evals/simu_env_planning/envs/pusht_env``, the one its
planning evals use: 224 px renders, relative actions scaled by 100, agent position and velocity as
proprio). A scripted pusher aims the agent at the T block, so many steps move it. One model step is five
simulator steps (the checkpoint's frameskip); its 10-D action is the five 2-D relative actions,
each normalised by the dataset statistics in ``app/plan_common/datasets/pusht_dset.py``.

For every step a fresh simulator is replayed (deterministically) to that step and the agent told to stay
where it is (relative action 0, which is also the model's "stand still" action): the block pose there
minus the real next pose is the action's true effect. The model sees frames ``t-1, t`` with actions
``a_{t-1}, a_t`` and predicts frame ``t+1``; the counterfactual changes only ``a_t``.

The readout is a ridge probe from encoder latents (all 256 patch tokens) to the block's x, y in pixels,
fit on real frames; its cross-fold R^2 is gate 0's first check.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

from interpretableintelligence.worldmodel.action_circuit import CircuitData, fold_of

FRAMESKIP = 5
ACTION_MEAN = np.array([-0.0087, 0.0068], dtype=np.float32)
ACTION_STD = np.array([0.2019, 0.2002], dtype=np.float32)


def _env_class(code_dir: Path):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    code_dir = str(Path(code_dir).resolve())
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    import importlib

    return importlib.import_module("evals.simu_env_planning.envs.pusht_env.pusht_env").PushTEnv


def _replay_zero(PushTEnv, init_state, ep_seed, past: np.ndarray):
    """A fresh simulator replayed through ``past`` actions ([t, FRAMESKIP, 2]; deterministic), then told to
    stay put for one model step. Returns the block pose it ends at."""
    env = PushTEnv(with_velocity=True, render_size=224)
    env.reset_to_state = init_state
    env.seed(ep_seed)
    env.reset()
    for step in past:
        for a in step:
            env.step(a)
    for _ in range(FRAMESKIP):
        _, _, _, info = env.step(np.zeros(2))
    env.close()
    return info["block_pose"]


def generate_episodes(code_dir: Path, *, n_episodes: int, steps: int, seed: int = 0) -> dict:
    """Scripted pushing episodes with the true effect of each step's action on the block."""
    PushTEnv = _env_class(code_dir)
    E, S = n_episodes, steps
    frames = np.zeros((E, S + 1, 224, 224, 3), np.uint8)
    proprio = np.zeros((E, S + 1, 4), np.float32)
    block = np.zeros((E, S + 1, 3), np.float32)
    actions = np.zeros((E, S, FRAMESKIP, 2), np.float32)
    cf_block = np.zeros((E, S, 3), np.float32)
    for e in range(E):
        rs = np.random.RandomState(seed * 100_003 + e)
        env = PushTEnv(with_velocity=True, render_size=224)
        bx, by = rs.randint(130, 380, size=2)
        ang = rs.uniform(-np.pi, np.pi)
        r, phi = rs.uniform(70, 120), rs.uniform(-np.pi, np.pi)
        ax, ay = np.clip([bx + r * np.cos(phi), by + r * np.sin(phi)], 30, 480)
        init = np.array([ax, ay, bx, by, ang, 0, 0], dtype=np.float64)
        env.reset_to_state = init
        env.seed(seed * 100_003 + e)
        obs, state = env.reset()
        frames[e, 0], proprio[e, 0], block[e, 0] = obs["visual"], obs["proprio"], state[2:5]
        for t in range(S):
            agent = np.array(env.agent.position)
            bpos = np.array(env.block.position)
            target = bpos + rs.normal(0, 30, 2) if rs.rand() < 0.8 else rs.uniform(60, 450, 2)
            for f in range(FRAMESKIP):
                agent = np.array(env.agent.position)
                a = np.clip((target - agent) / 100.0, -0.5, 0.5) + rs.normal(0, 0.03, 2)
                actions[e, t, f] = a
                obs, _, _, info = env.step(a)
            frames[e, t + 1], proprio[e, t + 1], block[e, t + 1] = obs["visual"], obs["proprio"], info["block_pose"]
        env.close()
        for t in range(S):
            cf_block[e, t] = _replay_zero(PushTEnv, init, seed * 100_003 + e, actions[e, :t])
    return {"frames": frames, "proprio": proprio, "block": block, "actions": actions, "cf_block": cf_block}


def norm_actions(a: np.ndarray) -> np.ndarray:
    """[..., FRAMESKIP, 2] raw relative actions -> [..., 10] model actions."""
    a = (a - ACTION_MEAN) / ACTION_STD
    return a.reshape(*a.shape[:-2], -1)


@torch.no_grad()
def encode_all(wm, frames: np.ndarray, proprio: np.ndarray, *, device, batch: int = 32):
    """Encoder visual latents [E, S+1, 256, 384] and proprio embeddings [E, S+1, ...] of every frame."""
    E, T = frames.shape[:2]
    f = frames.reshape(E * T, *frames.shape[2:])
    p = proprio.reshape(E * T, -1)
    vis, prop = [], []
    for i in range(0, len(f), batch):
        x = torch.from_numpy(np.ascontiguousarray(f[i : i + batch])).permute(0, 3, 1, 2).float().unsqueeze(1)
        z = wm.encode({"visual": x.to(device), "proprio": torch.from_numpy(p[i : i + batch]).unsqueeze(1)})
        vis.append(z["visual"][:, 0].flatten(1, 3).float().cpu())
        prop.append(z["proprio"][:, 0].float().cpu())
    vis = torch.cat(vis).view(E, T, *vis[0].shape[1:])
    prop = torch.cat(prop).view(E, T, *prop[0].shape[1:])
    return vis, prop


@torch.no_grad()
def predictor_inputs(wm, vis_ctx: torch.Tensor, prop_ctx: torch.Tensor, act_ctx: torch.Tensor, *, device) -> torch.Tensor:
    """The exact token tensor DINO-WM's ``forward_pred`` hands its ViT predictor (captured with a hook)."""
    model = wm.model
    grid = int(model.grid_size)
    got = {}

    def pre(mod, args):
        got["x"] = args[0].detach()
        raise _Stop

    h = model.predictor.register_forward_pre_hook(pre)
    try:
        b, t = vis_ctx.shape[:2]
        v = vis_ctx.view(b, t, 1, grid, grid, -1).to(device)
        a = model.encode_act(act_ctx.to(device))
        try:
            model.forward_pred(v, a, prop_ctx.to(device))
        except _Stop:
            pass
    finally:
        h.remove()
    return got["x"].float().cpu()


class _Stop(Exception):
    pass


def ridge_probe(x: torch.Tensor, y: np.ndarray, groups: np.ndarray, lambdas=(1e1, 1e2, 1e3, 1e4, 1e5)):
    """Dual-form ridge from flattened latents to targets. Picks lambda by two-fold (episode) R^2 and refits
    on everything. Returns (W [Q, F], b [Q], r2)."""
    x = x.double()
    y = torch.from_numpy(y).double()
    fold = fold_of(groups)

    def fit(idx, lam):
        xm, ym = x[idx].mean(0), y[idx].mean(0)
        xc = x[idx] - xm
        k = xc @ xc.T
        alpha = torch.linalg.solve(k + lam * torch.eye(len(idx), dtype=k.dtype), y[idx] - ym)
        w = xc.T @ alpha  # [F, Q]
        return w, ym - xm @ w

    best = (-np.inf, None)
    for lam in lambdas:
        r2s = []
        for f in (0, 1):
            tr, te = np.where(fold == f)[0], np.where(fold != f)[0]
            w, b = fit(tr, lam)
            pred = x[te] @ w + b
            ss = ((y[te] - pred) ** 2).sum(0)
            st = ((y[te] - y[te].mean(0)) ** 2).sum(0)
            r2s.append((1 - ss / st).mean().item())
        r2 = float(np.mean(r2s))
        if r2 > best[0]:
            best = (r2, lam)
    w, b = fit(np.arange(len(x)), best[1])
    return w.T.float(), b.float(), best[0], best[1]


def build_data(wm, ep: dict, *, device, move_min: float = 5.0) -> tuple[CircuitData, dict]:
    E, S1 = ep["frames"].shape[:2]
    S = S1 - 1
    vis, prop = encode_all(wm, ep["frames"], ep["proprio"], device=device)
    groups = np.repeat(np.arange(E), S1)
    w, b, r2, lam = ridge_probe(vis.flatten(2).reshape(E * S1, -1), ep["block"][..., :2].reshape(-1, 2), groups)
    acts = torch.from_numpy(norm_actions(ep["actions"]))  # [E, S, 10]
    zero = torch.from_numpy(norm_actions(np.zeros((1, FRAMESKIP, 2), np.float32)))[0]
    clean, cf, epi, true_d = [], [], [], []
    for t in range(1, S):
        vc = vis[:, t - 1 : t + 1]
        pc = prop[:, t - 1 : t + 1]
        ac = acts[:, t - 1 : t + 1].clone()
        clean.append(predictor_inputs(wm, vc, pc, ac, device=device))
        ac[:, 1] = zero
        cf.append(predictor_inputs(wm, vc, pc, ac, device=device))
        epi.append(np.arange(E))
        true_d.append(ep["block"][:, t + 1, :2] - ep["cf_block"][:, t, :2])
    data = CircuitData(torch.cat(clean), torch.cat(cf), out_tokens=vis.shape[2], vis_dim=vis.shape[3],
                       readout_w=w, readout_b=b, episode=np.concatenate(epi), true_delta=np.concatenate(true_d).astype(np.float64),
                       probe_r2=r2, info={"move_min": move_min, "probe_lambda": lam, "episodes": E, "steps": S})
    extra = {"block_moved_frac": float((np.linalg.norm(data.true_delta, axis=1) >= move_min).mean())}
    return data, extra


def _shim_eval_module() -> None:
    """jepa-wms' hub loader imports ``init_module`` from its planning-eval module, which pulls in every
    simulator (MuJoCo, Metaworld, D4RL...). Put in a module holding only that function, which hands its
    arguments to the model module's own ``init_module`` as the original does (from the closed PR 90)."""
    import importlib
    import types

    name = "evals.simu_env_planning.eval"
    if name in sys.modules:
        return

    def init_module(folder, checkpoint, module_name, model_kwargs, device, cfgs_data=None, wrapper_kwargs=None,
                    action_dim=None, proprio_dim=None, preprocessor=None):
        return importlib.import_module(module_name).init_module(
            folder=folder, checkpoint=checkpoint, model_kwargs=model_kwargs, device=device, action_dim=action_dim,
            proprio_dim=proprio_dim, preprocessor=preprocessor, cfgs_data=cfgs_data, wrapper_kwargs=wrapper_kwargs,
        )

    shim = types.ModuleType(name)
    shim.init_module = init_module
    sys.modules[name] = shim


def load_pusht_model(name: str, *, code_dir: Path, device):
    """A pretrained JEPA-WMs Push-T model by its hub name (``dino_wm_pusht``)."""
    code_dir = str(Path(code_dir).resolve())
    os.environ.setdefault("JEPAWM_HOME", str(Path(code_dir).parent))
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    _shim_eval_module()
    cwd = os.getcwd()
    os.chdir(code_dir)
    try:
        wm, _pre = torch.hub.load(code_dir, name, source="local", pretrained=True, device=str(device))
    finally:
        os.chdir(cwd)
    wm.eval()
    if getattr(wm.model, "pred_type", "dino_wm") != "dino_wm":
        raise ValueError(f"{name}: only DINO-WM style ViT predictors are supported")
    return wm


def check_forward(wm, data: CircuitData, *, device, n: int = 4) -> float:
    """Largest |difference| between ``action_circuit.forward`` and the predictor's own forward pass."""
    from interpretableintelligence.worldmodel.action_circuit import forward

    pred = wm.model.predictor.eval()
    with torch.no_grad():
        x = data.feats_clean[:n].to(device)
        return float((forward(pred, x)[0] - pred(x)).abs().max())
