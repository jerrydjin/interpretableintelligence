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

Finding neurons: for a class, every block's neurons are ranked by activation times the gradient of
the class's log-probability (summed over tokens: the first-order change if the neuron were switched
off); for a box on the picture, by how much more a neuron fires inside the box than outside, in units
of its spread over this picture. A neuron's card lists the gallery pictures (``--images`` plus the
samples and every picture read this session) where it fires hardest, and the classes it pushes most
when turned up.
"""

from __future__ import annotations

import hashlib
import math
import statistics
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
FOUND = 12  # neurons a search returns, across every block
GALLERY_TOP = 6  # a neuron's strongest pictures shown on its card
GALLERY_SESSION = 200  # pictures read during a session kept in the gallery
PUSH_UP = 8.0  # how far a neuron's card turns it up to see which classes it pushes
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")
RAW_KEEP = 256  # pictures whose pixels are kept, so one dropped from the activation cache is read again
CLAIM_PICTURES = 5  # held-out pictures a claim is checked on
CLAIM_MIN = 3  # fewer held-out pictures than this and a claim cannot be checked
SPECIFIC_RATIO = 2.0  # an off claim's class must fall at least this many times more than other pictures' own answers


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
class _Picture:
    rgb: np.ndarray  # [S, S, 3] uint8, what the model saw
    name: str
    credit: str | None = None
    url: str | None = None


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
        self.gallery: list[_Picture] = []
        self._gallery_ids: dict[str, int] = {}
        self._peaks: list[torch.Tensor] = []  # per gallery picture, [blocks, neurons] peak over patches (float16)
        self._keys: list[str] = []  # per gallery picture, its id (hash of its pixels)
        self._says: list[tuple[int, float]] = []  # per gallery picture, the model's top class and its probability
        self._held: list[bool] = []  # per gallery picture, kept back to check claims (never shown to an agent)
        self._raw: OrderedDict[str, bytes] = OrderedDict()
        self._session = 0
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
            "labels": self.labels,
            "gallery": len(self.gallery),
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
            if image_id not in self._gallery_ids and self._session < GALLERY_SESSION:
                self._session += 1
                self._add_to_gallery(image_id, _Picture(rgb=arr.copy(), name="a picture you used"), acts, probs)
        self._raw[image_id] = bytes(rgb)
        self._raw.move_to_end(image_id)
        while len(self._raw) > RAW_KEEP:
            self._raw.popitem(last=False)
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

    def experiment(
        self, image_id: str, block: int, neurons: list[int], verb: str, value: float = 4.0, n_random: int = N_RANDOM, label: object = None
    ) -> dict:
        entry = self._entry(image_id)
        c = int(entry.probs.argmax()) if label is None else self._resolve_label(label)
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
        # the same edit read in one direction: off should lower the class, up should raise it
        change = (torch.log(probs[:, c] + 1e-9) - torch.log(entry.probs[c] + 1e-9)).tolist()
        toward = [-x if verb == "off" else x for x in change]
        class_beats = sum(1 for t in toward[1:] if t < toward[0])
        return {
            "block": b + 1,
            "neurons": chosen,
            "verb": verb,
            "value": factor,
            "class": {
                "label": self.labels[c],
                "change": round(change[0], 5),
                "random_max": round(max(toward[1:]), 5) if len(toward) > 1 else None,
                "beats": class_beats,
                "stands_out": len(toward) > 1 and toward[0] > 0 and class_beats == len(toward) - 1,
            },
            "shift": round(mine, 5),
            "answer": self._compare(entry.probs, probs[0]),
            "map": self._map(acts, chosen),
            "grid": self._grid_dict(acts),
            "random": [{"neurons": ids, "shift": round(s, 5)} for ids, s in zip(sets, others)],
            "beats": beats,
            "n_random": len(others),
            "stands_out": bool(others) and beats == len(others),
        }

    # ------------------------------------------------------------------ gallery, pictures and claims

    def held_out(self) -> set[int]:
        """Gallery pictures kept back for checking claims."""
        return {i for i, h in enumerate(self._held) if h}

    def says(self, index: int) -> dict:
        top, p = self._says[index]
        return {"label": self.labels[top], "p": round(p, 5)}

    def read_gallery(self, index: int) -> dict:
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(self.gallery):
            raise LabError(f"gallery pictures are 0 to {len(self.gallery) - 1}")
        return self.read(self.gallery[index].rgb.tobytes())

    def square_file(self, path) -> bytes:
        """A picture file on this machine as the model sees it: centre square, model size, RGB bytes."""
        from pathlib import Path

        from interpretableintelligence.live import _square, read_image

        path = Path(path).expanduser()
        if not path.is_file():
            raise LabError(f"no picture at {path}")
        try:
            rgb = read_image(path)
        except Exception as exc:
            raise LabError(f"cannot read {path} as a picture") from exc
        h, w = rgb.shape[:2]
        side = min(h, w)
        top, left = (h - side) // 2, (w - side) // 2
        return _square(rgb[top : top + side, left : left + side, :3], self.size).tobytes()

    def gallery_index(self, rgb: bytes) -> int | None:
        return self._gallery_ids.get(hashlib.sha256(rgb).hexdigest()[:16])

    def picture_jpeg(self, image_id: str) -> bytes:
        from interpretableintelligence.live import encode_jpeg

        if image_id not in self._raw:
            raise UnknownImage("the bench no longer has this picture")
        arr = np.frombuffer(self._raw[image_id], dtype=np.uint8).reshape(self.size, self.size, 3)
        return encode_jpeg(arr, max_edge=self.size)

    def check_claim(self, label: object, block: int, neurons: list[int], verb: str, value: float = 4.0) -> dict:
        """Test an edit on held-out pictures nobody picked: does it beat all 20 random sets on most of them?

        ``off`` claims "these neurons are needed for this class": checked on held-out pictures the
        model calls that class, the effect being how far the class's log-probability falls. ``up``
        claims "these neurons push toward this class": checked on held-out pictures of other classes,
        the effect being how far its log-probability rises. Each picture is a win when the chosen
        neurons' effect is larger than every one of 20 random sets matched on that picture. The claim
        holds when at least 4 of 5 pictures are wins (all of them with only 3 or 4 pictures).

        An ``off`` claim must also be specific: on held-out pictures of other classes, each picture's own
        answer must fall far less (median effect at most 1/SPECIFIC_RATIO of the class's) and the set must
        not beat all 20 random sets on most of them, or neurons that are needed for every answer would pass
        as "needed for tench". Otherwise it is ``not_specific``.
        """
        c = self._resolve_label(label)
        b = self._check_block(block)
        chosen = self._check_neurons(neurons, b)
        if verb not in VERBS:
            raise LabError(f"verb must be one of {', '.join(VERBS)}")
        if verb == "up" and not (isinstance(value, (int, float)) and 1.0 < float(value) <= MAX_UP):
            raise LabError(f"turn up by more than 1 and at most {MAX_UP:g} times")
        factor = 0.0 if verb == "off" else float(value)
        held = sorted(self.held_out(), key=lambda i: self._keys[i])  # a fixed order nobody chooses
        pool = [i for i in held if (self._says[i][0] == c) == (verb == "off")][:CLAIM_PICTURES]
        rows = []
        for i in pool:
            rows.append(self._claim_picture(i, c, b, chosen, factor, verb))
        wins = sum(r["win"] for r in rows)
        need = 4 if len(rows) >= CLAIM_PICTURES else len(rows)
        specific = None
        if len(rows) < CLAIM_MIN:
            verdict = "untestable"
        else:
            verdict = "holds" if wins >= need else "fails"
        if verb == "off":
            # Needed for this class, or needed for everything? The same edit on held-out pictures of other
            # classes (one per class, same fixed order), read as how far each picture's own answer falls.
            seen: set[int] = set()
            others = []
            for i in held:
                top = self._says[i][0]
                if top == c or top in seen:
                    continue
                seen.add(top)
                others.append(i)
                if len(others) == CLAIM_PICTURES:
                    break
            other_rows = [self._claim_picture(i, self._says[i][0], b, chosen, factor, verb) for i in others]
            mine = statistics.median(r["effect"] for r in rows) if rows else 0.0
            theirs = statistics.median(r["effect"] for r in other_rows) if other_rows else None
            # Specific when other classes' answers fall far less than this class's, and the set does not beat
            # the random sets on most other-class pictures too (a generic set does, however big this class's fall).
            other_wins = sum(r["win"] for r in other_rows)
            ok = theirs is None or len(other_rows) < CLAIM_MIN or (
                mine >= SPECIFIC_RATIO * max(theirs, 0.0) and other_wins < (len(other_rows) + 1) // 2
            )
            specific = {
                "ok": bool(ok),
                "class_effect": round(mine, 5),
                "other_effect": None if theirs is None else round(theirs, 5),
                "other_wins": other_wins if other_rows else 0,
                "ratio": SPECIFIC_RATIO,
                "pictures": [{k: r[k] for k in ("index", "name", "says", "before", "after", "effect", "random_max", "win")} for r in other_rows],
            }
            if verdict == "holds" and not ok:
                verdict = "not_specific"
        grid = _grid(self._cache[next(iter(self._cache))].acts[b].shape[0]) if self._cache else None
        return {
            "label": self.labels[c],
            "block": b + 1,
            "neurons": chosen,
            "verb": verb,
            "value": factor,
            "pictures": rows,
            "wins": wins,
            "need": need,
            "verdict": verdict,
            "specific": specific,
            "grid": None if grid is None else {"h": grid[1], "w": grid[2]},
        }

    def _claim_picture(self, i: int, c: int, b: int, chosen: list[int], factor: float, verb: str) -> dict:
        """One held-out picture of a claim: class ``c``'s log-probability change for the chosen neurons vs 20 random sets."""
        pic = self.gallery[i]
        pixels = torch.from_numpy(pic.rgb).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        pixels = (pixels - self._mean) / self._std
        acts: list[torch.Tensor] = [torch.empty(0)] * len(self.downs)
        before = self._forward(pixels, capture=acts)[0]
        sets = self._random_sets(self._keys[i], b, chosen, acts[b], N_RANDOM)
        mult = torch.ones(1 + len(sets), acts[b].shape[1], device=self.device)
        for row, ids in enumerate([chosen, *sets]):
            mult[row, ids] = factor
        after = self._forward(pixels.expand(mult.shape[0], -1, -1, -1), edit=(b, mult))
        change = torch.log(after[:, c] + 1e-9) - torch.log(before[c] + 1e-9)
        effect = (-change if verb == "off" else change).tolist()
        mine, others = effect[0], effect[1:]
        return {
            "index": i,
            "name": pic.name,
            "credit": pic.credit,
            "url": pic.url,
            "says": self.labels[self._says[i][0]],
            "before": round(float(before[c]), 5),
            "after": round(float(after[0, c]), 5),
            "effect": round(mine, 5),
            "random_max": round(max(others), 5),
            "win": mine > max(others),
            "map": self._map(acts[b], chosen),
        }

    # ------------------------------------------------------------------ finding and reading neurons

    def find_class(self, image_id: str, query: object) -> dict:
        """The neurons, in any block, that push this picture's answer toward a class most."""
        entry = self._entry(image_id)
        c = self._resolve_label(query)
        grads, acts = self._class_gradients(entry.pixels, c)
        scored = []
        for b, (a, g) in enumerate(zip(acts, grads)):
            attr = (a * g).sum(dim=0)  # [neurons]
            for v, n in zip(*torch.topk(attr, k=min(FOUND, attr.numel()))):
                scored.append((float(v), b, int(n)))
        scored.sort(reverse=True)
        found = [self._found(entry, b, n, score) for score, b, n in scored[:FOUND] if score > 0]
        return {"query": {"class": self.labels[c]}, "p": round(float(entry.probs[c]), 5), "neurons": found}

    def find_region(self, image_id: str, box: object) -> dict:
        """The neurons, in any block, that fire inside a box on the picture more than outside it."""
        entry = self._entry(image_id)
        x0, y0, x1, y1 = self._check_box(box)
        scored = []
        for b, acts in enumerate(entry.acts):
            grid = _grid(acts.shape[0])
            if grid is None:
                continue
            prefix, h, w = grid
            ys = (torch.arange(h, dtype=torch.float32) + 0.5) / h
            xs = (torch.arange(w, dtype=torch.float32) + 0.5) / w
            inside = (((ys >= y0) & (ys <= y1))[:, None] & ((xs >= x0) & (xs <= x1))[None, :]).reshape(-1).to(acts.device)
            if not inside.any() or inside.all():
                continue
            patch = acts[prefix:]
            spread = patch.std(dim=0)
            floor = 0.1 * float(spread.median()) + 1e-6  # so a neuron that is near zero everywhere cannot win on a tiny spread
            score = (patch[inside].mean(dim=0) - patch[~inside].mean(dim=0)) / (spread + floor)
            for v, n in zip(*torch.topk(score, k=min(FOUND, score.numel()))):
                scored.append((float(v), b, int(n)))
        if not scored:
            raise LabError("draw a box over part of the picture, not all of it")
        scored.sort(reverse=True)
        found = [self._found(entry, b, n, score) for score, b, n in scored[:FOUND] if score > 0]
        return {"query": {"box": [x0, y0, x1, y1]}, "neurons": found}

    def neuron(self, image_id: str, block: int, neuron: int, *, skip: set[int] | None = None) -> dict:
        """One neuron's card: where it fires here, its strongest gallery pictures, the classes it pushes."""
        entry = self._entry(image_id)
        b = self._check_block(block)
        n = self._check_neurons([neuron], b)[0]
        acts = entry.acts[b]
        grid = _grid(acts.shape[0])
        patch = acts[grid[0] :] if grid else acts
        width = acts.shape[1]
        mult = torch.ones(1, width, device=self.device)
        mult[0, n] = PUSH_UP
        probs = self._forward(entry.pixels, edit=(b, mult))
        lift = torch.log(probs[0] + 1e-9) - torch.log(entry.probs + 1e-9)
        pushes = [
            {"label": self.labels[i], "before": round(float(entry.probs[i]), 5), "after": round(float(probs[0][i]), 5)}
            for i in torch.topk(lift, k=min(3, lift.numel())).indices.tolist()
        ]
        return {
            "block": b + 1,
            "id": n,
            "peak": round(float(patch[:, n].max()), 4),
            "map": self._map(acts, [n]),
            "grid": self._grid_dict(acts),
            "pushes": pushes,
            "up": PUSH_UP,
            "top": self._gallery_top(b, n, skip),
        }

    def gallery_jpeg(self, index: int) -> bytes:
        from interpretableintelligence.live import encode_jpeg

        if not isinstance(index, int) or not 0 <= index < len(self.gallery):
            raise LabError("no such gallery picture")
        return encode_jpeg(self.gallery[index].rgb, max_edge=self.size)

    def index_folder(self, folder, limit: int = 500, credits: dict | None = None, log=None, *, hold_out: bool = False) -> int:
        """Add up to ``limit`` pictures from a folder to the gallery (centre square, model size).

        ``hold_out`` keeps about half of them back (by their pixels' hash, so the same pictures every
        time) for checking an agent's claims: an agent can neither open them nor see them on a card.
        """
        from pathlib import Path

        from interpretableintelligence.live import _square, read_image

        folder = Path(folder).expanduser()
        if not folder.is_dir():
            raise LabLoadError(f"{folder} is not a folder of pictures")
        files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES and not p.name.startswith("."))[:limit]
        added = 0
        batch: list[_Picture] = []
        for i, path in enumerate(files):
            try:
                rgb = read_image(path)
            except Exception:  # noqa: BLE001 (an unreadable file is skipped, not fatal)
                continue
            h, w = rgb.shape[:2]
            side = min(h, w)
            top, left = (h - side) // 2, (w - side) // 2
            square = _square(rgb[top : top + side, left : left + side, :3], self.size)
            meta = (credits or {}).get(path.name) or {}
            batch.append(_Picture(rgb=square, name=str(path.relative_to(folder)), credit=meta.get("credit"), url=meta.get("url")))
            if len(batch) == 16 or i == len(files) - 1:
                added += self._index(batch, hold_out)
                batch = []
                if log and (i + 1) % 96 < 16:
                    log(f"indexed {i + 1} of {len(files)} pictures")
        if batch:
            added += self._index(batch, hold_out)
        return added

    def _index(self, pictures: list[_Picture], hold_out: bool = False) -> int:
        added = 0
        for pic in pictures:
            key = hashlib.sha256(pic.rgb.tobytes()).hexdigest()[:16]
            if key in self._gallery_ids:
                continue
            pixels = torch.from_numpy(pic.rgb).to(self.device).permute(2, 0, 1)[None].float() / 255.0
            acts: list[torch.Tensor] = [torch.empty(0)] * len(self.downs)
            probs = self._forward((pixels - self._mean) / self._std, capture=acts)[0]
            self._add_to_gallery(key, pic, acts, probs, held=hold_out and int(key[:8], 16) % 2 == 1)
            added += 1
        return added

    def _add_to_gallery(self, key: str, pic: _Picture, acts: list[torch.Tensor], probs: torch.Tensor, held: bool = False) -> None:
        peaks = []
        for a in acts:
            grid = _grid(a.shape[0])
            peaks.append((a[grid[0] :] if grid else a).max(dim=0).values.half().cpu())
        width = max(p.numel() for p in peaks)
        self._peaks.append(torch.stack([torch.nn.functional.pad(p, (0, width - p.numel())) for p in peaks]))
        self._gallery_ids[key] = len(self.gallery)
        self.gallery.append(pic)
        self._keys.append(key)
        top = int(torch.argmax(probs))
        self._says.append((top, float(probs[top])))
        self._held.append(bool(held))

    def _gallery_top(self, b: int, n: int, skip: set[int] | None = None) -> list[dict]:
        if not self.gallery:
            return []
        peaks = torch.stack([p[b, n] for p in self._peaks]).float()
        order = [i for i in torch.argsort(peaks, descending=True).tolist() if not skip or i not in skip][:GALLERY_TOP]
        if not order:
            return []
        pics = [self.gallery[i] for i in order]
        pixels = torch.stack([torch.from_numpy(p.rgb).permute(2, 0, 1) for p in pics]).to(self.device).float() / 255.0
        acts: list = [None] * len(self.downs)
        self._forward_capture_block((pixels - self._mean) / self._std, b, acts)
        out = []
        for row, i in enumerate(order):
            pic = self.gallery[i]
            out.append({
                "index": i,
                "peak": round(float(peaks[i]), 4),
                "map": self._map(acts[b][row], [n]),
                "name": pic.name,
                "credit": pic.credit,
                "url": pic.url,
            })
        return out

    @torch.no_grad()
    def _forward_capture_block(self, pixels: torch.Tensor, b: int, store: list) -> None:
        """One block's neurons for every row of a batch: ``store[b]`` becomes ``[rows, tokens, neurons]``."""

        def hook(_module, args):
            x = args[0]
            store[b] = x.reshape(x.shape[0], -1, x.shape[-1]).detach().float()

        handle = self.downs[b].register_forward_pre_hook(hook)
        try:
            self.model(pixel_values=pixels)
        finally:
            handle.remove()

    def _class_gradients(self, pixels: torch.Tensor, c: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Each block's neurons and the gradient of ``log p(c)`` with respect to them, ``[tokens, neurons]``."""
        kept: list = [None] * len(self.downs)

        def keep(i):
            def hook(_module, args):
                x = args[0]
                x.retain_grad()
                kept[i] = x
            return hook

        handles = [d.register_forward_pre_hook(keep(i)) for i, d in enumerate(self.downs)]
        try:
            with torch.enable_grad():
                x = pixels.detach().clone().requires_grad_(True)
                logits = self.model(pixel_values=x).logits.float()
                torch.log_softmax(logits, dim=-1)[0, c].backward()
        finally:
            for h in handles:
                h.remove()
        acts = [k[0].reshape(-1, k.shape[-1]).detach() for k in kept]
        grads = [k.grad[0].reshape(-1, k.shape[-1]).detach() for k in kept]
        return grads, acts

    def _found(self, entry: _Read, b: int, n: int, score: float) -> dict:
        acts = entry.acts[b]
        return {"block": b + 1, "id": n, "score": round(score, 5), "map": self._map(acts, [n]), "grid": self._grid_dict(acts)}

    def _resolve_label(self, query: object) -> int:
        if isinstance(query, int) and not isinstance(query, bool) and 0 <= query < len(self.labels):
            return query
        if not isinstance(query, str) or not query.strip():
            raise LabError("name a class, for example one of the model's labels")
        q = query.strip().lower()
        for i, label in enumerate(self.labels):
            if label.strip().lower() == q:  # the full label, as list_pictures and find_neurons print it
                return i
        aliases = [[a.strip().lower() for a in label.split(",")] for label in self.labels]
        for match in (
            lambda al: q in al,
            lambda al: any(a.startswith(q) for a in al),
            lambda al: any(q in a for a in al),
        ):
            for i, al in enumerate(aliases):
                if match(al):
                    return i
        raise LabError(f"{self.name} has no class called {query.strip()!r}")

    @staticmethod
    def _check_box(box: object) -> tuple[float, float, float, float]:
        if not isinstance(box, (list, tuple)) or len(box) != 4 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in box):
            raise LabError("a box is [x0, y0, x1, y1], fractions of the picture from 0 to 1")
        x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in box)
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        return x0, y0, x1, y1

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
        if isinstance(image_id, str) and image_id not in self._cache and image_id in self._raw:
            self.read(self._raw[image_id])  # dropped from the activation cache: read it again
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
