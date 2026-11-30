"""The bench's model side: hook any block's MLP neurons, edit them, read the class probabilities.

A neuron is one hidden unit of a block's MLP after its activation function: the input of the MLP's
down projection (ViT ``output.dense``, DINOv2 and CLIP ``mlp.fc2``, ConvNeXt ``pwconv2``). Hooking
that input works the same way on every family that has one, so no per-family code is needed.

An experiment edits a set of neurons on every token of one block (``off``: times 0; ``up``: times
``value``) and compares how far the class probabilities move, measured as total variation distance
``0.5 * sum |p_after - p_before|`` (0 = unchanged, 1 = a completely different answer), against
``n_random`` random sets of the same size from the same block. Each random neuron is drawn from the
32 neurons whose mean activation on this picture is closest to one of the chosen neurons', so a
random set removes about as much signal as the chosen one. All the runs go through the model as one
batch, each row with its own edit.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch

VERBS = ("off", "up")
MAX_NEURONS = 16
MAX_UP = 20.0
N_RANDOM = 20
MATCH_POOL = 32
TOP_NEURONS = 8
CACHE_IMAGES = 4
ANSWER_ROWS = 5


class LabError(Exception):
    """A request the bench cannot answer; ``code`` and ``status`` go back to the page."""

    code = "bad_request"
    status = 400

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class UnknownImage(LabError):
    code = "unknown_image"
    status = 404


class LabLoadError(ValueError):
    """The model cannot be put on the bench (not a classifier, no MLP found, ...)."""


@dataclass
class _Read:
    pixels: torch.Tensor  # [1, 3, S, S], normalised
    probs: torch.Tensor  # [n_labels]
    acts: list[torch.Tensor]  # per block, [tokens, neurons]


def _grid(tokens: int) -> tuple[int, int, int] | None:
    """``(prefix, h, w)`` for a token count laid out as a few prefix tokens then a square grid."""
    side = math.isqrt(tokens)
    if side == 0 or tokens - side * side > 8:
        return None
    return tokens - side * side, side, side


def _mlp_down(block: torch.nn.Module) -> torch.nn.Linear | None:
    """The block's MLP down projection: the last Linear that reads the output of a wider Linear."""
    linears = [m for m in block.modules() if isinstance(m, torch.nn.Linear)]
    widths = {m.out_features for m in linears if m.out_features > m.in_features}
    downs = [m for m in linears if m.in_features in widths and m.in_features > m.out_features]
    return downs[-1] if downs else None


class LabModel:
    """One image classifier, its blocks' MLP neurons, and a small cache of pictures it has read."""

    def __init__(self, model: str, device: torch.device | None = None, *, cache_images: int = CACHE_IMAGES) -> None:
        from transformers import AutoModelForImageClassification

        from interpretableintelligence.adapters.hf import (
            _find_blocks,
            _input_size,
            _norm_stats,
            _preprocessor_config,
            load_config,
        )

        start = time.perf_counter()
        config, source = load_config(model)
        archs = [a for a in (getattr(config, "architectures", None) or []) if "ImageClassification" in a]
        labels = getattr(config, "id2label", None) or {}
        if not archs or len(labels) < 2:
            raise LabLoadError(
                f"{model} is not an image classifier (no labelled classification head), so there is no answer to watch. "
                "Try one such as facebook/deit-tiny-patch16-224 or google/vit-base-patch16-224."
            )
        self.device = device or torch.device("cpu")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            net = AutoModelForImageClassification.from_pretrained(source, dtype=torch.float32)
        self.model = net.to(self.device).eval()
        self.model.requires_grad_(False)
        self.name = model
        self.labels = [str(labels.get(i, labels.get(str(i), i))) for i in range(len(labels))]
        blocks = _find_blocks(self.model, config, None)
        self.downs: list[torch.nn.Linear] = []
        for block in blocks:
            down = _mlp_down(block)
            if down is None:
                raise LabLoadError(f"{model}: found no MLP in a block of {type(blocks).__name__}; ii lab needs blocks with an MLP")
            self.downs.append(down)
        preprocessor = _preprocessor_config(source)
        size = _input_size(preprocessor) or getattr(config, "image_size", None) or 224
        self.size = int(size[0] if isinstance(size, (list, tuple)) else size)
        mean, std = _norm_stats(preprocessor)
        self._mean = torch.tensor(mean, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(std, device=self.device).view(1, 3, 1, 1)
        self._cache: OrderedDict[str, _Read] = OrderedDict()
        self._cache_images = max(1, int(cache_images))
        self.load_ms = (time.perf_counter() - start) * 1000

    # ------------------------------------------------------------------ public

    def info(self) -> dict:
        return {
            "model": self.name,
            "image_size": self.size,
            "n_labels": len(self.labels),
            "blocks": [{"block": i + 1, "neurons": int(d.in_features)} for i, d in enumerate(self.downs)],
            "n_random": N_RANDOM,
            "max_neurons": MAX_NEURONS,
            "max_up": MAX_UP,
        }

    def read(self, rgb: bytes) -> dict:
        """Run a picture (``size`` x ``size`` RGB, 8 bits each) and remember its activations."""
        expected = self.size * self.size * 3
        if len(rgb) != expected:
            raise LabError(f"send the picture as {self.size} x {self.size} RGB bytes ({expected} bytes), got {len(rgb)}")
        image_id = hashlib.sha256(rgb).hexdigest()[:16]
        if image_id not in self._cache:
            arr = np.frombuffer(rgb, dtype=np.uint8).reshape(self.size, self.size, 3)
            pixels = torch.from_numpy(arr.copy()).to(self.device).permute(2, 0, 1)[None].float() / 255.0
            pixels = (pixels - self._mean) / self._std
            acts: list[torch.Tensor] = [torch.empty(0)] * len(self.downs)
            probs = self._forward(pixels, capture=acts)[0]
            self._remember(image_id, _Read(pixels=pixels, probs=probs, acts=acts))
        entry = self._cache[image_id]
        return {"image_id": image_id, "answer": self._top(entry.probs)}

    def block(self, image_id: str, block: int, neurons: list[int] | None = None) -> dict:
        """The neurons that pick out a part of this picture most in one block, with their maps."""
        entry = self._entry(image_id)
        b = self._check_block(block)
        acts = entry.acts[b]
        grid = _grid(acts.shape[0])
        patch = acts[grid[0] :] if grid else acts
        # Peak over the picture's patches minus its median: favours neurons that pick out a part of this picture over ones on everywhere.
        score = patch.max(dim=0).values - patch.median(dim=0).values
        top = torch.topk(score, k=min(TOP_NEURONS, score.numel())).indices.tolist()
        chosen = self._check_neurons(neurons or [], b, allow_empty=True)
        out = []
        for n in [*top, *[c for c in chosen if c not in top]]:
            out.append({"id": int(n), "peak": round(float(patch[:, n].max()), 4), "map": self._map(acts, [n]), "top": n in top})
        return {"block": b + 1, "grid": self._grid_dict(acts), "neurons": out}

    def experiment(self, image_id: str, block: int, neurons: list[int], verb: str, value: float = 4.0, n_random: int = N_RANDOM) -> dict:
        entry = self._entry(image_id)
        b = self._check_block(block)
        chosen = self._check_neurons(neurons, b)
        if verb not in VERBS:
            raise LabError(f"verb must be one of {', '.join(VERBS)}")
        if verb == "up" and not (isinstance(value, (int, float)) and 1.0 < float(value) <= MAX_UP):
            raise LabError(f"turn up by more than 1 and at most {MAX_UP:g} times")
        factor = 0.0 if verb == "off" else float(value)
        acts = entry.acts[b]
        sets = self._random_sets(image_id, b, chosen, acts, n_random)
        width = acts.shape[1]
        mult = torch.ones(1 + len(sets), width, device=self.device)
        for row, ids in enumerate([chosen, *sets]):
            mult[row, ids] = factor
        probs = self._forward(entry.pixels.expand(mult.shape[0], -1, -1, -1), edit=(b, mult))
        shifts = (0.5 * (probs - entry.probs[None]).abs().sum(dim=1)).tolist()
        mine, others = shifts[0], shifts[1:]
        beats = sum(1 for s in others if s < mine)
        return {
            "block": b + 1,
            "neurons": chosen,
            "verb": verb,
            "value": factor,
            "shift": round(mine, 5),
            "answer": self._compare(entry.probs, probs[0]),
            "map": self._map(acts, chosen),
            "grid": self._grid_dict(acts),
            "random": [{"neurons": ids, "shift": round(s, 5)} for ids, s in zip(sets, others)],
            "beats": beats,
            "n_random": len(others),
            "stands_out": bool(others) and beats == len(others),
        }

    # ------------------------------------------------------------------ model

    @torch.no_grad()
    def _forward(self, pixels: torch.Tensor, *, capture: list | None = None, edit: tuple[int, torch.Tensor] | None = None, chunk: int = 8) -> torch.Tensor:
        """Class probabilities for a batch; ``capture`` fills each block's neurons for row 0."""
        outs = []
        for start in range(0, pixels.shape[0], chunk):
            rows = slice(start, start + chunk)
            handles = []
            try:
                if capture is not None:
                    for i, down in enumerate(self.downs):
                        handles.append(down.register_forward_pre_hook(self._grab(capture, i)))
                if edit is not None:
                    b, mult = edit
                    handles.append(self.downs[b].register_forward_pre_hook(self._scale(mult[rows])))
                logits = self.model(pixel_values=pixels[rows]).logits
            finally:
                for h in handles:
                    h.remove()
            outs.append(torch.softmax(logits.float(), dim=-1))
        return torch.cat(outs)

    @staticmethod
    def _grab(store: list, i: int):
        def hook(_module, args):
            x = args[0]
            store[i] = x[0].reshape(-1, x.shape[-1]).detach().float().clone()

        return hook

    @staticmethod
    def _scale(mult: torch.Tensor):
        def hook(_module, args):
            x = args[0]
            m = mult.view(mult.shape[0], *([1] * (x.dim() - 2)), mult.shape[1]).to(x.dtype)
            return (x * m, *args[1:])

        return hook

    # ------------------------------------------------------------------ helpers

    def _random_sets(self, image_id: str, b: int, chosen: list[int], acts: torch.Tensor, n: int) -> list[list[int]]:
        mean = acts.mean(dim=0)
        width = mean.numel()
        taken = set(chosen)
        pools = []
        for t in sorted(chosen):  # the same picks whatever order the neurons were chosen in
            order = torch.argsort((mean - mean[t]).abs()).tolist()
            pools.append([j for j in order if j not in taken][:MATCH_POOL])
        seed = int.from_bytes(hashlib.sha256(f"{image_id}|{b}|{sorted(chosen)}".encode()).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        sets = []
        for _ in range(n):
            picked: list[int] = []
            for pool in pools:
                left = [j for j in pool if j not in picked] or [j for j in range(width) if j not in taken and j not in picked]
                picked.append(int(left[int(rng.integers(len(left)))]))
            sets.append(picked)
        return sets

    def _map(self, acts: torch.Tensor, neurons: list[int]) -> list[float] | None:
        grid = _grid(acts.shape[0])
        if grid is None:
            return None
        values = acts[grid[0] :, neurons].sum(dim=1)
        # Above the picture's median, scaled to its peak: where these neurons fire more than they usually do here.
        values = (values - values.median()).clamp(min=0)
        peak = float(values.max())
        if peak <= 0:
            return [0.0] * values.numel()
        return [round(float(v) / peak, 3) for v in values]

    @staticmethod
    def _grid_dict(acts: torch.Tensor) -> dict | None:
        grid = _grid(acts.shape[0])
        return None if grid is None else {"h": grid[1], "w": grid[2]}

    def _top(self, probs: torch.Tensor, k: int = ANSWER_ROWS) -> list[dict]:
        p, idx = torch.topk(probs, k=min(k, probs.numel()))
        return [{"label": self.labels[i], "p": round(float(v), 5)} for v, i in zip(p.tolist(), idx.tolist())]

    def _compare(self, before: torch.Tensor, after: torch.Tensor) -> list[dict]:
        k = min(ANSWER_ROWS, before.numel())
        ids = list(dict.fromkeys([*torch.topk(before, k).indices.tolist(), *torch.topk(after, k).indices.tolist()]))
        ids.sort(key=lambda i: -max(float(before[i]), float(after[i])))
        rows = ids[: k + 1]
        return [{"label": self.labels[i], "before": round(float(before[i]), 5), "after": round(float(after[i]), 5)} for i in rows]

    def _entry(self, image_id: object) -> _Read:
        if not isinstance(image_id, str) or image_id not in self._cache:
            raise UnknownImage("the bench no longer has this picture; send it again")
        self._cache.move_to_end(image_id)
        return self._cache[image_id]

    def _remember(self, image_id: str, entry: _Read) -> None:
        self._cache[image_id] = entry
        while len(self._cache) > self._cache_images:
            self._cache.popitem(last=False)

    def _check_block(self, block: object) -> int:
        if not isinstance(block, int) or isinstance(block, bool) or not 1 <= block <= len(self.downs):
            raise LabError(f"block must be 1 to {len(self.downs)}")
        return block - 1

    def _check_neurons(self, neurons: object, b: int, *, allow_empty: bool = False) -> list[int]:
        width = int(self.downs[b].in_features)
        if not isinstance(neurons, list) or (not neurons and not allow_empty):
            raise LabError("pick at least one neuron")
        if len(neurons) > MAX_NEURONS:
            raise LabError(f"pick at most {MAX_NEURONS} neurons at once")
        out: list[int] = []
        for n in neurons:
            if not isinstance(n, int) or isinstance(n, bool) or not 0 <= n < width:
                raise LabError(f"block {b + 1} has neurons 0 to {width - 1}")
            if n not in out:
                out.append(n)
        return out
