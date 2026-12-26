"""A LeRobot policy and its dataset as ``ii check-policy`` reads them: any policy type, any number of cameras.

The policy runs through its own pre- and post-processors. Inputs keep the dataset's names; ``rename`` (added to the
map saved with the checkpoint) says which policy input a dataset column feeds when the names differ.
"""

from __future__ import annotations

import inspect

import numpy as np
import torch

from interpretableintelligence.adapters.lerobot import INSTALL, load_policy
from interpretableintelligence.device import ensure_mps_fallback
from interpretableintelligence.policy_check import Setup, State

TEXT = "instruction"


class LeRobotPolicy:
    def __init__(self, policy_id: str, device: torch.device, *, rename: dict[str, str] | None = None) -> None:
        ensure_mps_fallback(device)
        self.device = device
        self.policy, self.pre, self.post, self.extra = load_policy(policy_id, device)
        self.config = self.policy.config
        self.kind = str(self.config.type)
        self.rename = dict(rename or {})
        step = next((s for s in self.pre.steps if hasattr(s, "rename_map")), None)
        if step is not None:
            step.rename_map = self.rename = {**step.rename_map, **self.rename}
        elif self.rename:
            raise ValueError("this policy's processor has no rename step; --rename cannot be used with it")
        self.kinds: dict[str, str] = {}
        method = type(self.policy).predict_action_chunk
        self._takes_noise = "noise" in inspect.signature(getattr(method, "__wrapped__", method)).parameters

    def match(self, columns: list[str], *, tasks: bool) -> list[str]:
        """Pair dataset columns with policy inputs, set ``kinds``, and return the policy inputs nothing feeds."""
        wanted = dict(self.config.input_features)
        fed = set()
        for column in columns:
            target = self.rename.get(column, column)
            if target in wanted:
                self.kinds[column] = "image" if target in self.config.image_features else "state"
                fed.add(target)
        if tasks and any(hasattr(s, "tokenizer_name") or "Token" in type(s).__name__ for s in self.pre.steps):
            self.kinds[TEXT] = "text"
        if not self.kinds:
            raise ValueError(f"no dataset column matches a policy input. Policy: {', '.join(wanted)}. Dataset: {', '.join(columns)}. "
                             "Use --rename dataset_name=policy_name.")
        return [k for k in wanted if k not in fed and ".empty_camera" not in k]

    def _noise(self, seed: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(int(seed))
        c = self.config
        if self.kind == "diffusion":
            return torch.randn(c.horizon, int(c.output_features["action"].shape[0]), generator=g)
        return torch.randn(c.chunk_size, c.max_action_dim, generator=g)

    def _prepare(self, inputs: list[dict]) -> dict:
        batch = {k: torch.cat([x[k] for x in inputs]) for k in inputs[0] if k != TEXT}
        if TEXT in inputs[0]:
            batch["task"] = [x[TEXT][0] for x in inputs]
        return self.pre(batch)

    @torch.no_grad()
    def act(self, inputs: list[dict], seeds: list[int]) -> torch.Tensor:
        fixed = self._takes_noise and (self.kind == "diffusion" or hasattr(self.config, "max_action_dim"))
        if not fixed and self.kind != "act" and len(inputs) > 1:
            # Unknown sampler: one row at a time under its own seed, so the noise does not depend on the batch.
            return torch.cat([self.act([x], [s]) for x, s in zip(inputs, seeds, strict=True)])
        self.policy.reset()
        kwargs = {"noise": torch.stack([self._noise(s) for s in seeds]).to(self.device)} if fixed else {}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seeds[0])
            actions = self.policy.predict_action_chunk(self._prepare(inputs), **kwargs)
        return torch.as_tensor(self.post(actions)).float().cpu()

    def normalised(self, inputs: dict) -> dict[str, torch.Tensor]:
        batch = self._prepare([inputs])
        return {k: batch[self.rename.get(k, k)].float().cpu() for k, kind in self.kinds.items() if kind == "state"}


def load_states(policy: LeRobotPolicy, dataset: str, *, root: str | None = None, episodes: int = 16, per_episode: int = 2, seed: int = 0,
                say=print) -> tuple[list[State], Setup]:
    """Moments spread over episodes spread over the dataset (one per task first), with the policy's own history."""
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    except ImportError as exc:
        raise ImportError(f"ii check-policy needs LeRobot 0.7. Run it as: {INSTALL}") from exc
    meta = LeRobotDatasetMetadata(dataset, root=root)
    columns = [k for k in meta.features if k.startswith("observation.")]
    missing = policy.match(columns, tasks=meta.total_tasks > 0)
    chunk = int(getattr(policy.config, "chunk_size", None) or policy.config.n_action_steps)
    deltas = {"action": [i / meta.fps for i in range(chunk)]}
    history = policy.config.observation_delta_indices
    if history:
        deltas |= {k: [i / meta.fps for i in history] for k in policy.kinds if k != TEXT}
    picks = sorted({int(i) for i in np.linspace(0, meta.total_episodes - 1, min(episodes, meta.total_episodes)).round()})
    rng = np.random.default_rng(seed)
    states = []
    for count, episode in enumerate(picks, start=1):
        wanted = {"root": root, "episodes": [episode], "delta_timestamps": deltas}
        try:
            ds = LeRobotDataset(dataset, **wanted)
        except ValueError as exc:
            # With some of a dataset's data files cached, LeRobot 0.7 fails on an episode kept in another file
            # ("corresponds to no data") instead of downloading that file.
            if "corresponds to no data" not in str(exc):
                raise
            ds = LeRobotDataset(dataset, **wanted, force_cache_sync=True)
        # Between a tenth and nine tenths of the way in: robots often sit still at the very start and end.
        for frame in sorted({int(x) for x in rng.uniform(0.1, 0.9, size=per_episode) * (len(ds) - 1)}):
            item = ds[frame]
            inputs = {}
            for name, kind in policy.kinds.items():
                if kind == "text":
                    inputs[name] = [str(item["task"])]
                else:
                    inputs[name] = torch.as_tensor(item[name]).float().unsqueeze(0)
            pad = item.get("action_is_pad")
            valid = torch.ones(chunk, dtype=torch.bool) if pad is None else ~torch.as_tensor(pad)
            states.append(State(episode=episode, frame=frame, inputs=inputs, actions=torch.as_tensor(item["action"]).float(), valid=valid))
        if count % 8 == 0:
            say(f"     read {count}/{len(picks)} episodes")
    info = {"dataset": dataset, "kind": policy.kind, "fps": meta.fps, "tasks": meta.total_tasks, **policy.extra}
    return states, Setup(missing=missing, info=info)
