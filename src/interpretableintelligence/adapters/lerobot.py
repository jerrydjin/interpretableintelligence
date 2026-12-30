"""Any LeRobot policy on the ``ii`` pipeline: its own episodes, a layer of its vision encoder, its actions.

The adapter name carries the policy and, optionally, the module whose children are the layers::

    lerobot:<policy id or local directory>[#<dotted module path>]

``ii run lerobot --model lerobot/diffusion_pusht --clips clips/pusht`` runs Push-T's diffusion policy on
Push-T episodes; ``ii get-clips --dataset lerobot/pusht`` writes those episodes. Needs ``lerobot`` 0.7
(``uv run --with "lerobot[diffusion,dataset]==0.7.0" ii ...``; ACT needs no extra).

What it hooks
    A layer of the policy's image encoder: child ``layer`` (0-indexed) of the module at the dotted path.
    The default path is the encoder's backbone (``diffusion.rgb_encoder.backbone`` for diffusion,
    ``model.backbone`` for ACT), and the default layer is its deepest child whose map is at least 6 cells
    on its short side (ResNet ``layer3`` on Push-T's 84 px crop: 6 x 6). Conv maps ``[N, C, H, W]`` become
    one token per cell; token outputs ``[N, L, D]`` need a square ``L``.

Token grid
    ``WINDOWS_PER_EPISODE`` windows per episode, whatever its length (the run folder needs the same count
    for every clip, and real datasets have episodes of uneven length): each is one action chunk, frames
    ``[s, s + n_action_steps)``, observed at frame ``s`` with the policy's own observation history, with the
    starts ``s`` spread evenly from the first frame to the last full chunk. Chunks overlap on episodes
    shorter than ``WINDOWS_PER_EPISODE`` chunks and leave gaps on longer ones. The grid is the
    current observation's map: ``t=1, h, w``, ``tubelet`` = the chunk, so the viewer shows each window over
    the frames its chunk covers. An edit (removing a feature, a random control) is applied to the map of
    every observation step the policy sees, so the policy never sees the unedited feature.

What "prediction" means here
    The action chunk the policy outputs, in its own normalised units, flattened to one row. The map's
    cells are all scored and each carries that same row, so a cell's loss is the chunk's: an effect reads
    as "how far does removing this feature move the policy's actions". The viewer's "where the prediction
    moved" squares are therefore uniform over the frame; where a feature fires is per cell as usual. The
    target is the clean chunk under the same noise. The visible-mean baseline predicts every action step
    as the chunk's average action.

Determinism
    Diffusion policies sample with DDIM (eta 0, ``DIFFUSION_STEPS`` steps, from the checkpoint's own noise
    schedule) from a starting noise fixed per (clip, window), so clean and edited runs differ only by the
    edit and the random controls batch. Other policies run once per edit under a fixed torch seed.

Inputs
    Each clip is one episode of a LeRobot dataset: the clip file holds the camera frames the viewer shows,
    and ``<stem>.lerobot.json`` names the dataset and episode, ``{"dataset": "lerobot/pusht", "episode": 3}``
    (plus ``"root"`` for a local copy).
    The policy's inputs (every camera, the state, the task) come from that dataset frame by frame, through
    the checkpoint's own pre-processor, so the policy sees exactly its training-time inputs.

Engineering side of the line (AGENTS.md): this runs inside the model process and touches its tensors, so
it is Python.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from interpretableintelligence.adapters.base import Clip, Grid, HookHandle, Window
from interpretableintelligence.device import ensure_mps_fallback

PREFIX = "lerobot:"
SIDECAR_SUFFIX = ".lerobot.json"
INSTALL = 'uv run --with "lerobot[diffusion,dataset]==0.7.0" ii ...'
DIFFUSION_STEPS = 10
MIN_MAP_SIDE = 6
WINDOWS_PER_EPISODE = 6
MANY_BATCH = 16
# Encoder module of each supported policy type, relative to the policy.
BACKBONES = {"diffusion": "diffusion.rgb_encoder.backbone", "act": "model.backbone"}


class UnsupportedPolicy(ValueError):
    """A policy this adapter cannot run yet, with what to do instead."""


def parse_spec(spec: str) -> tuple[str, str | None]:
    """``lerobot:<policy>[#<module>]`` to ``(policy, module)``."""
    if not spec.startswith(PREFIX):
        raise ValueError(f"lerobot adapter names start with {PREFIX!r}, got {spec!r}")
    policy, _sep, module = spec[len(PREFIX) :].partition("#")
    if not policy:
        raise ValueError("the lerobot adapter needs a policy, e.g. lerobot:lerobot/diffusion_pusht")
    return policy, (module or None)


def make_spec(policy: str, module: str | None = None) -> str:
    if not policy:
        raise ValueError("--model is required for the lerobot adapter, e.g. --model lerobot/diffusion_pusht")
    if "#" in policy:
        raise ValueError("policy ids and paths cannot contain '#'")
    return f"{PREFIX}{policy}" + (f"#{module}" if module else "")


def adapter_class(spec: str) -> type:
    """A class with the pipeline's ``(layer, device, tiny=)`` constructor, bound to one policy."""
    policy, module = parse_spec(spec)

    class BoundLeRobotAdapter(LeRobotAdapter):
        def __init__(self, layer: int, device: torch.device | None = None, *, tiny: bool = False) -> None:
            if tiny:
                raise ValueError("--tiny is not a lerobot option; point --model at a small policy instead")
            super().__init__(policy, layer, device, module=module)

    BoundLeRobotAdapter.__name__ = BoundLeRobotAdapter.__qualname__ = "LeRobotAdapter"
    return BoundLeRobotAdapter


def default_layer(spec: str, device: torch.device | None = None) -> int:
    """The deepest child of the encoder module whose map keeps ``MIN_MAP_SIDE`` cells on its short side."""
    policy, module = parse_spec(spec)
    bundle = load_bundle(policy, device or torch.device("cpu"), random_init=False)
    container = _module(bundle.policy, module or bundle.backbone)
    sides = _child_sides(bundle, container)
    usable = [index for index, side in enumerate(sides) if side is not None and side >= MIN_MAP_SIDE]
    if not usable:
        raise UnsupportedPolicy(f"no child of {module or bundle.backbone} keeps a map of {MIN_MAP_SIDE}+ cells")
    return usable[-1]


# --------------------------------------------------------------------------------------- the policy


@dataclass
class Bundle:
    """A loaded policy with its processors and what the adapter needs to know about it."""

    policy: torch.nn.Module
    pre: Callable
    post: Callable | None
    kind: str
    backbone: str
    image_key: str
    input_keys: list[str]
    n_obs: int
    chunk: int
    action_dim: int
    fingerprint: bytes
    extra: dict = field(default_factory=dict)

    @property
    def delta_indices(self) -> list[int] | None:
        return self.policy.config.observation_delta_indices


def _import_lerobot():
    try:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    except ImportError as exc:
        raise ImportError(f"the lerobot adapter needs LeRobot 0.7. Run it as: {INSTALL}") from exc
    return PreTrainedConfig, get_policy_class, make_pre_post_processors


def load_policy(policy_id: str, device: torch.device, *, config=None, random_init: bool = False, seed: int = 0):
    """``(policy, pre, post, extra)`` for any LeRobot policy type, with its own processors. Diffusion samples with DDIM."""
    PreTrainedConfig, get_policy_class, make_pre_post_processors = _import_lerobot()
    config = PreTrainedConfig.from_pretrained(policy_id) if config is None else config
    kind = str(config.type)
    cls = get_policy_class(kind)
    if random_init:
        # The same architecture with fresh weights: no ImageNet backbone download, seeded so a rerun matches.
        if hasattr(config, "pretrained_backbone_weights"):
            config.pretrained_backbone_weights = None
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            policy = cls(config)
    else:
        policy = cls.from_pretrained(policy_id)
    policy = policy.to(device).eval()
    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=policy_id,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    extra = {}
    if kind == "diffusion":
        from diffusers import DDIMScheduler

        scheduler = DDIMScheduler.from_config(policy.diffusion.noise_scheduler.config)
        policy.diffusion.noise_scheduler = scheduler
        policy.diffusion.num_inference_steps = DIFFUSION_STEPS
        extra["sampler"] = f"DDIM {DIFFUSION_STEPS} steps, eta 0"
    return policy, pre, post, extra


def load_bundle(policy_id: str, device: torch.device, *, random_init: bool, seed: int = 0) -> Bundle:
    PreTrainedConfig, _get_policy_class, _make_processors = _import_lerobot()
    config = PreTrainedConfig.from_pretrained(policy_id)
    kind = str(config.type)
    if kind not in BACKBONES:
        raise UnsupportedPolicy(
            f"{policy_id} is a {kind!r} policy; the lerobot adapter runs {', '.join(sorted(BACKBONES))} so far. "
            "For a frozen vision encoder (SmolVLA), `ii run hf --model <policy>` reads its image features."
        )
    image_keys = list(config.image_features)
    if len(image_keys) != 1:
        raise UnsupportedPolicy(f"{policy_id} has {len(image_keys)} cameras ({image_keys}); one camera is supported so far")
    policy, pre, post, extra = load_policy(policy_id, device, config=config, random_init=random_init, seed=seed)
    action = policy.config.output_features["action"]
    backbone = BACKBONES[kind]
    if kind == "diffusion" and isinstance(policy.diffusion.rgb_encoder, torch.nn.ModuleList):
        backbone = "diffusion.rgb_encoder.0.backbone"  # one encoder per camera, and there is one camera
    return Bundle(
        policy=policy,
        pre=pre,
        post=post,
        kind=kind,
        backbone=backbone,
        image_key=image_keys[0],
        input_keys=list(policy.config.input_features),
        n_obs=int(getattr(policy.config, "n_obs_steps", 1)),
        chunk=int(policy.config.n_action_steps),
        action_dim=int(action.shape[0]),
        fingerprint=_fingerprint(policy_id, policy, random_init),
        extra=extra,
    )


def _fingerprint(policy_id: str, policy: torch.nn.Module, random_init: bool) -> bytes:
    digest = hashlib.sha256(f"{policy_id}:{'random' if random_init else 'trained'}".encode())
    for name, tensor in sorted(policy.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.digest()


def _module(root: torch.nn.Module, path: str) -> torch.nn.Module:
    module = root
    for part in path.split("."):
        if not hasattr(module, part):
            names = ", ".join(name for name, _ in root.named_modules() if name and name.count(".") < 3)
            raise ValueError(f"no module {path!r} in the policy (top-level modules: {names})")
        module = getattr(module, part)
    return module


def _child_sides(bundle: Bundle, container: torch.nn.Module) -> list[int | None]:
    """Short side of each child's output map on a blank observation (``None`` for a non-map output)."""
    children = list(container.children())
    sides: list[int | None] = [None] * len(children)
    handles = []
    for index, child in enumerate(children):

        def record(_module, _args, output, index=index):
            if isinstance(output, torch.Tensor):
                sides[index] = _map_side(output)

        handles.append(child.register_forward_hook(record))
    try:
        with torch.no_grad():
            _call_policy(bundle, _blank_batch(bundle), None)
    finally:
        for handle in handles:
            handle.remove()
    return sides


def _map_side(output: torch.Tensor) -> int | None:
    if output.ndim == 4:
        return int(min(output.shape[-2:]))
    if output.ndim == 3:
        side = int(round(output.shape[1] ** 0.5))
        return side if side * side == output.shape[1] else None
    return None


def _blank_batch(bundle: Bundle) -> dict:
    """A normalised all-zero observation of the policy's input shapes (batch 1)."""
    config = bundle.policy.config
    device = next(bundle.policy.parameters()).device
    batch = {}
    for key, feature in config.input_features.items():
        shape = (1, bundle.n_obs, *feature.shape) if bundle.n_obs > 1 else (1, *feature.shape)
        batch[key] = torch.zeros(shape, device=device)
    return batch


def _call_policy(bundle: Bundle, batch: dict, noise: torch.Tensor | None) -> torch.Tensor:
    """``predict_action_chunk`` without its ``no_grad`` decorator, so attribution can backprop through it."""
    method = type(bundle.policy).predict_action_chunk
    method = getattr(method, "__wrapped__", method)
    kwargs = {}
    if noise is not None and "noise" in inspect.signature(method).parameters:
        kwargs["noise"] = noise
    return method(bundle.policy, batch, **kwargs)


# ------------------------------------------------------------------------------------- the episodes


class EpisodeSource:
    """Policy inputs for a clip's frames, read from the LeRobot dataset its sidecar names."""

    def __init__(self) -> None:
        self._datasets: dict = {}

    def sidecar(self, clip: Clip) -> dict:
        path = Path(clip.path)
        sidecar = path.with_name(path.stem + SIDECAR_SUFFIX)
        if not sidecar.is_file():
            raise FileNotFoundError(
                f"{clip.clip_id}: no {sidecar.name}. The lerobot adapter reads each episode from its dataset; "
                "write the clips with `ii get-clips --dataset <LeRobot dataset>`."
            )
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or "dataset" not in payload or "episode" not in payload:
            raise ValueError(f"{sidecar} must hold {{\"dataset\": ..., \"episode\": ...}}")
        return payload

    def observation(self, bundle: Bundle, clip: Clip, frame: int) -> dict:
        """One raw (not normalised) observation at ``frame``, batch 1, with the policy's history."""
        side = self.sidecar(clip)
        dataset = self._dataset(bundle, str(side["dataset"]), int(side["episode"]), side.get("root"))
        item = dataset[min(int(frame), len(dataset) - 1)]
        batch = {}
        for key in bundle.input_keys:
            if key not in item:
                raise KeyError(f"{side['dataset']} has no {key!r}, which {bundle.kind} needs")
            batch[key] = torch.as_tensor(item[key]).unsqueeze(0).float()
        if "task" in item:
            batch["task"] = [item["task"]]
        return batch

    def _dataset(self, bundle: Bundle, repo: str, episode: int, root: str | None = None):
        key = (repo, episode, bundle.n_obs, root)
        cached = self._datasets.get(key)
        if cached is None:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

            fps = LeRobotDatasetMetadata(repo, root=root).fps
            deltas = bundle.delta_indices
            delta_timestamps = None
            if deltas:
                delta_timestamps = {k: [i / fps for i in deltas] for k in bundle.input_keys}
            cached = LeRobotDataset(repo, root=root, episodes=[episode], delta_timestamps=delta_timestamps)
            if len(self._datasets) > 8:
                self._datasets.pop(next(iter(self._datasets)))
            self._datasets[key] = cached
        return cached


# --------------------------------------------------------------------------------------- the adapter


class LeRobotAdapter:
    # predict_masked scores against the policy's own clean actions, so prediction_loss and its
    # gradient are zero at the clean point: rank by output_sensitivity instead.
    attribution_default = "output_sensitivity"

    def __init__(
        self,
        policy: str,
        layer: int,
        device: torch.device | None = None,
        *,
        module: str | None = None,
        source: EpisodeSource | None = None,
        loader: Callable[..., Bundle] | None = None,
    ) -> None:
        if layer < 0:
            raise ValueError(f"lerobot layers are 0-indexed children of the encoder module, got {layer}")
        self.policy_id = policy
        self.module_path = module
        self.name = make_spec(policy, module)
        self.layer = int(layer)
        self.device = device or torch.device("cpu")
        ensure_mps_fallback(self.device)
        self.source = source or EpisodeSource()
        self._loader = loader or load_bundle
        self.bundle: Bundle | None = None
        self._target: torch.nn.Module | None = None
        self._random_init = False
        self._grid: Grid | None = None
        self._d_model: int | None = None
        self._hooks: list[HookHandle] = []
        self._cache: dict = {}

    # ------------------------------------------------------------------ setup

    @property
    def d_model(self) -> int:
        self._ensure()
        return int(self._d_model)

    @property
    def random_init(self) -> bool:
        return self._random_init

    def load(self, random_init: bool = False) -> None:
        bundle = self._loader(self.policy_id, self.device, random_init=bool(random_init))
        container = _module(bundle.policy, self.module_path or bundle.backbone)
        children = list(container.children())
        if self.layer >= len(children):
            names = ", ".join(f"{i}: {type(c).__name__}" for i, c in enumerate(children))
            raise ValueError(f"layer {self.layer} does not exist; {self.module_path or bundle.backbone} has {names}")
        self.bundle = bundle
        self._target = children[self.layer]
        self._random_init = bool(random_init)
        self._cache.clear()
        with torch.no_grad():
            _, captured = self._run(_blank_batch(bundle), [None], capture=True, noise=None)
        _one, h, w, d = captured.shape
        self._d_model = int(d)
        side = int(bundle.policy.config.input_features[bundle.image_key].shape[-1])
        self._grid = Grid(t=1, h=int(h), w=int(w), tubelet=bundle.chunk, patch_px=max(1, side // int(w)))

    def grid(self) -> Grid:
        self._ensure()
        return self._grid

    def model_sha(self) -> str:
        self._ensure()
        return hashlib.sha256(self.name.encode() + self.bundle.fingerprint).hexdigest()

    def info(self) -> dict:
        self._ensure()
        return {"kind": self.bundle.kind, "camera": self.bundle.image_key, "chunk": self.bundle.chunk, **self.bundle.extra}

    # --------------------------------------------------------------- protocol

    def windows(self, clip: Clip) -> list[Window]:
        """``WINDOWS_PER_EPISODE`` action chunks spread evenly over the episode, each observed at its first frame."""
        self._ensure()
        frames = np.asarray(clip.frames)
        if frames.shape[0] < 1:
            raise ValueError(f"{clip.clip_id} has no frames")
        chunk = int(self.bundle.chunk)
        last = max(int(frames.shape[0]) - chunk, 0)
        starts = np.rint(np.linspace(0, last, WINDOWS_PER_EPISODE)).astype(int).tolist()
        return [
            Window(index=index, start_frame=int(start), frames=np.ascontiguousarray(frames[start : start + chunk]))
            for index, start in enumerate(starts)
        ]

    def mask(self, window: Window) -> torch.Tensor:
        del window
        grid = self.grid()
        return torch.ones((grid.t, grid.h, grid.w), dtype=torch.bool, device=self.device)

    @contextmanager
    def hook(self, layer: int, mode: str = "capture", fn=None):
        if mode not in {"capture", "edit", "zero"}:
            raise ValueError(f"hook mode must be capture|edit|zero, got {mode!r}")
        if mode == "edit" and fn is None:
            raise ValueError("edit hook requires fn")
        if layer != self.layer:
            raise ValueError(f"lerobot adapter is bound to layer {self.layer}, got hook on {layer}")
        handle = HookHandle(layer=layer, mode=mode, fn=fn, captured=[])  # type: ignore[arg-type]
        self._hooks.append(handle)
        try:
            yield handle
        finally:
            self._hooks.remove(handle)

    def encode(self, clip: Clip, window: Window) -> torch.Tensor:
        return self._apply_hooks(self.raw_activations(clip, window))

    def raw_activations(self, clip: Clip, window: Window) -> torch.Tensor:
        """The current observation's map at the hooked layer, ``[1, h, w, d]``. Hooks are not applied."""
        self._ensure()
        key = ("raw", clip.clip_id, window.index)
        cached = self._cache.get(key)
        if cached is None:
            with torch.no_grad():
                actions, captured = self._run(self._batch(clip, window), [None], capture=True, noise=self._noise(clip, window))
            cached = captured
            self._cache[key] = cached
            self._cache.setdefault(("target", clip.clip_id, window.index), actions[0].detach())
        return cached.clone()

    def predict_masked(self, clip: Clip, window: Window, edit=None):
        """The action chunk with the layer edited, against the clean chunk, one copy per map cell."""
        self._ensure()
        target = self._rows(self._clean_output(clip, window))
        if edit is None and not self._hooks:
            return target.clone(), target
        transform = edit if edit is not None else self._apply_hooks
        actions, _ = self._run(self._batch(clip, window), [transform], noise=self._noise(clip, window))
        return self._rows(actions[0]), target

    def predict_masked_many(self, clip: Clip, window: Window, edits) -> list[torch.Tensor]:
        """``predict_masked(clip, window, edit=e)[0]`` for each edit; batched when the noise is shared."""
        self._ensure()
        edits = list(edits)
        out: list[torch.Tensor] = []
        batch = self._batch(clip, window)
        noise = self._noise(clip, window)
        step = MANY_BATCH if noise is not None else 1
        with torch.no_grad():
            for start in range(0, len(edits), step):
                actions, _ = self._run(batch, edits[start : start + step], noise=noise)
                out.extend(self._rows(actions[index]) for index in range(actions.shape[0]))
        return out

    def visible_mean_baseline(self, clip: Clip, window: Window) -> torch.Tensor:
        """Every action step predicted as the chunk's average action."""
        clean = self._clean_output(clip, window)
        return self._rows(clean.mean(dim=0, keepdim=True).expand_as(clean))

    def attribution_objective(self, clip: Clip, window: Window, objective: str, edit=None) -> torch.Tensor:
        if objective != "prediction_loss":
            raise ValueError(f"lerobot attribution objective must be prediction_loss, got {objective!r}")
        pred, target = self.predict_masked(clip, window, edit=edit)
        return ((pred - target) ** 2).mean()

    # -------------------------------------------------------------- internals

    def _rows(self, chunk: torch.Tensor) -> torch.Tensor:
        grid = self.grid()
        return chunk.reshape(1, -1).expand(grid.t * grid.h * grid.w, -1)

    def _batch(self, clip: Clip, window: Window) -> dict:
        key = ("batch", clip.clip_id, window.index)
        cached = self._cache.get(key)
        if cached is None:
            raw = self.source.observation(self.bundle, clip, int(window.start_frame))
            cached = self.bundle.pre(raw)
            batches = [entry for entry in self._cache if entry[0] == "batch"]
            for entry in batches[: max(0, len(batches) - 63)]:
                del self._cache[entry]
            self._cache[key] = cached
        return cached

    def _noise(self, clip: Clip, window: Window) -> torch.Tensor | None:
        """The diffusion starting noise, fixed per (clip, window); ``None`` for other policies."""
        if self.bundle.kind != "diffusion":
            return None
        config = self.bundle.policy.config
        seed = int.from_bytes(hashlib.sha256(f"{clip.sha256}:{clip.clip_id}:{window.index}".encode()).digest()[:8], "little")
        generator = torch.Generator().manual_seed(seed % (2**63))
        return torch.randn((1, int(config.horizon), self.bundle.action_dim), generator=generator).to(self.device)

    def _run(self, batch: dict, transforms: list, *, capture: bool = False, noise: torch.Tensor | None):
        """Run the policy on ``len(transforms)`` copies of ``batch``, row ``b`` with ``transforms[b]`` at the layer.

        Returns ``(actions [B, chunk, action_dim] float32, the current observation's map [1, h, w, d] or None)``.
        """
        bundle = self.bundle
        rows = len(transforms)
        expanded = {}
        for key, value in batch.items():  # the pre-processor also returns transition fields (reward, done, ...)
            if isinstance(value, torch.Tensor) and value.ndim >= 1:
                expanded[key] = value.expand(rows, *value.shape[1:])
            elif isinstance(value, (list, tuple)) and len(value) == 1:
                expanded[key] = list(value) * rows
        state = {"calls": 0, "captured": None}

        def layer_hook(_module, _args, output):
            state["calls"] += 1
            if not isinstance(output, torch.Tensor) or output.ndim not in (3, 4):
                raise RuntimeError(f"layer {self.layer} returned {type(output).__name__}, not a [N, C, H, W] or [N, L, D] tensor")
            tokens = _to_tokens(output)  # [N, h, w, d]
            per_row = tokens.shape[0] // rows
            if per_row * rows != tokens.shape[0]:
                raise RuntimeError(f"layer {self.layer} output has {tokens.shape[0]} rows for a batch of {rows}")
            if capture:
                state["captured"] = tokens[per_row - 1 : per_row].detach().to(torch.float32).clone()
            if all(fn is None for fn in transforms):
                return None
            parts = []
            for index, fn in enumerate(transforms):
                block = tokens[index * per_row : (index + 1) * per_row]
                if fn is not None:
                    edited = [fn(block[step : step + 1].to(torch.float32)) for step in range(per_row)]
                    for item in edited:
                        if tuple(item.shape) != (1, *block.shape[1:]):
                            raise ValueError(f"edit must return {(1, *block.shape[1:])}, got {tuple(item.shape)}")
                    block = torch.cat(edited, dim=0).to(tokens.dtype)
                parts.append(block)
            return _from_tokens(torch.cat(parts, dim=0), output)

        handle = self._target.register_forward_hook(layer_hook)
        try:
            if bundle.kind == "diffusion":
                actions = _call_policy(bundle, expanded, None if noise is None else noise.expand(rows, -1, -1))
            else:
                with torch.random.fork_rng(devices=[]) if rows == 1 else nullcontext():
                    torch.manual_seed(0)
                    actions = _call_policy(bundle, expanded, None)
        finally:
            handle.remove()
        if state["calls"] != 1:
            raise RuntimeError(f"layer {self.layer} ran {state['calls']} times in one policy call, expected once")
        return actions.to(torch.float32), state["captured"]

    def _clean_output(self, clip: Clip, window: Window) -> torch.Tensor:
        key = ("target", clip.clip_id, window.index)
        cached = self._cache.get(key)
        if cached is None:
            with torch.no_grad():
                actions, _ = self._run(self._batch(clip, window), [None], noise=self._noise(clip, window))
            cached = actions[0].detach()
            self._cache[key] = cached
        return cached

    def _apply_hooks(self, acts: torch.Tensor) -> torch.Tensor:
        edited = acts
        for handle in self._hooks:
            if handle.mode == "capture":
                handle.captured.append(edited.detach().clone())
            elif handle.mode == "zero":
                edited = torch.zeros_like(edited)
            else:
                assert handle.fn is not None
                edited = handle.fn(edited)
        return edited

    def _ensure(self) -> None:
        if self.bundle is None:
            raise RuntimeError("call load() before using the lerobot adapter")


def _to_tokens(output: torch.Tensor) -> torch.Tensor:
    if output.ndim == 4:
        return output.permute(0, 2, 3, 1)
    side = int(round(output.shape[1] ** 0.5))
    if side * side != output.shape[1]:
        raise RuntimeError(f"a token layer needs a square number of tokens, got {output.shape[1]}")
    return output.reshape(output.shape[0], side, side, output.shape[2])


def _from_tokens(tokens: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    if like.ndim == 4:
        return tokens.permute(0, 3, 1, 2).contiguous()
    return tokens.reshape(like.shape)


# ---------------------------------------------------------------------------- writing the episodes


def fetch_episodes(dataset: str, out_dir: Path, *, n: int, camera: str | None = None, root: str | None = None, say=print) -> list[dict]:
    """Write ``n`` episodes of a LeRobot dataset as clips: ``<name>.mp4`` (one camera) and ``<name>.lerobot.json``.

    ``root`` is a local copy of the dataset (LeRobot's ``root``); it is recorded in the sidecar."""
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    except ImportError as exc:
        raise ImportError(f"--dataset needs LeRobot 0.7. Run it as: {INSTALL}") from exc
    import av

    meta = LeRobotDatasetMetadata(dataset, root=root)
    cameras = list(meta.camera_keys)
    if not cameras:
        raise ValueError(f"{dataset} has no camera")
    if camera is None:
        camera = cameras[0]
    elif camera not in cameras:
        raise ValueError(f"{dataset} has no camera {camera!r}; it has {', '.join(cameras)}")
    total = int(meta.total_episodes)
    picks = sorted({int(round(i)) for i in np.linspace(0, total - 1, min(n, total))})
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = dataset.rsplit("/", 1)[-1].replace(".", "-")
    entries = []
    for count, episode in enumerate(picks, start=1):
        name = f"{slug}-ep{episode:04d}"
        video = out_dir / f"{name}.mp4"
        sidecar = out_dir / f"{name}{SIDECAR_SUFFIX}"
        entry = {"dataset": dataset, "episode": episode, "camera": camera}
        if root is not None:
            entry["root"] = str(Path(root).resolve())
        if video.is_file() and sidecar.is_file():
            existing = json.loads(sidecar.read_text(encoding="utf-8"))
            if all(existing.get(k) == v for k, v in entry.items()):
                entries.append(existing)
                continue
        ds = LeRobotDataset(dataset, root=root, episodes=[episode])
        frames = [_uint8_hwc(ds[i][camera]) for i in range(len(ds))]
        _write_mp4(av, video, frames, fps=int(round(meta.fps)))
        entry["n_frames"] = len(frames)
        sidecar.write_text(json.dumps(entry) + "\n", encoding="utf-8")
        entries.append(entry)
        say(f"  episode {episode}: {len(frames)} frames ({count}/{len(picks)})")
    return entries


def _uint8_hwc(image) -> np.ndarray:
    array = torch.as_tensor(image).detach().cpu().float()
    if array.ndim == 3 and array.shape[0] in (1, 3):
        array = array.permute(1, 2, 0)
    if float(array.max()) <= 1.0:
        array = array * 255.0
    array = array.clamp(0, 255).to(torch.uint8).numpy()
    return np.repeat(array, 3, axis=-1) if array.shape[-1] == 1 else array


def _write_mp4(av, path: Path, frames: list[np.ndarray], fps: int) -> None:
    height, width = frames[0].shape[:2]
    pad_h, pad_w = height % 2, width % 2  # libx264 needs even sides
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=max(1, fps))
        stream.width, stream.height = width + pad_w, height + pad_h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18"}
        for frame in frames:
            if pad_h or pad_w:
                frame = np.pad(frame, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
