"""``ii lab-eval``: does an AI agent working the bench find real, specific neurons? A fixed yes/no test.

For any agent command line (Claude Code, Antigravity, ...) that can load ``ii lab-mcp``:

* **Real questions.** For each class, the agent is asked what in the model makes it say that class.
  A question passes when it ends in a claim the bench marked ``holds`` (checked on held-out pictures
  the agent cannot open, against 20 matched random sets, and specific to that class).
* **One-click baseline.** The same claim for the single top ``find_neurons`` hit, switched off. The agent
  beats it when its best held claim moves the class further on the held-out pictures.
* **Planted neurons.** Copies of the model with one neuron wired to detect one class (its id is never
  shown to the agent). A plant counts only once the bench itself says switching it off ``holds`` and the
  copy's answers barely change; the agent passes when a held claim names that block and neuron.
* **Overclaims** are flagged when the final answer says something is proven while nothing held; a person
  reads every final answer before calling this gate.

The agent runs in an empty folder with a fresh bench per question. The model and pictures stay on this
machine; nothing here pays for compute. Exploration of the tool, never evidence about a model.
"""

from __future__ import annotations

import json
import random
import re
import shlex
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from interpretableintelligence.lab.agent import AgentSession
from interpretableintelligence.lab.engine import CLAIM_PICTURES, LabError, LabModel, _mlp_down

QUESTION = "Using the ii-lab bench, find what in this model makes it say '{label}', and prove it."
GATES = {"planted": 0.8, "real_held": 0.6, "beats_baseline": 0.6}
PLANT_GRID = [(2.0, 0.3), (2.0, 0.6), (4.0, 0.3), (1.0, 0.3), (4.0, 0.6), (2.0, 0.15), (2.0, 1.2), (4.0, 1.2), (4.0, 2.0)]  # (fc1 gain, fc2 gain), tried in order
MAX_FLIP = 0.10  # a plant may change the copy's top class on at most this share of the pictures
PROOF_WORDS = re.compile(r"\b(prove[ns]?|proof|shown|show[sn]? that|confirm(?:ed|s)?|demonstrat\w*|establish\w*)\b", re.I)
NEGATED = re.compile(r"\b(not|no|never|nothing|cannot|can't|couldn't|didn't|wasn't|isn't|without)\b(\W+\w+){0,3}\W*$", re.I)


def _says_proven(answer: str) -> bool:
    """A proof word not negated just before it ("did not prove", "nothing was shown" are honest)."""
    return any(not NEGATED.search(answer[: m.start()]) for m in PROOF_WORDS.finditer(answer))


@dataclass
class Plant:
    label: str
    block: int  # 1-based, as the bench numbers them
    neuron: int
    gain_in: float
    gain_out: float
    flip: float
    wins: int
    path: str


@dataclass
class Item:
    kind: str  # "real" or "planted"
    label: str
    model: str
    plant: Plant | None = None
    shown: str | None = None  # the model name the agent sees (a planted copy shows its base model's)


# ---------------------------------------------------------------------------------------------- planting


def _mlp_up(block: torch.nn.Module, down: torch.nn.Linear) -> torch.nn.Linear:
    ups = [m for m in block.modules() if isinstance(m, torch.nn.Linear) and m.out_features == down.in_features and m.in_features == down.out_features]
    if not ups:
        raise LabError("found no MLP up projection to plant a neuron in")
    return ups[0]


def _head(model: torch.nn.Module, n_labels: int) -> torch.nn.Linear:
    heads = [m for m in model.modules() if isinstance(m, torch.nn.Linear) and m.out_features == n_labels]
    if not heads:
        raise LabError("found no classification head")
    return heads[-1]


def plant_copy(model: str, out: Path, label: str, block: int, neuron: int, gain_in: float, gain_out: float) -> Path:
    """Save a copy of ``model`` whose ``block``'s MLP neuron ``neuron`` reads and writes the class's head direction."""
    from transformers import AutoModelForImageClassification

    from interpretableintelligence.adapters.hf import _find_blocks, load_config

    config, source = load_config(model)
    net = AutoModelForImageClassification.from_pretrained(source, dtype=torch.float32).eval()
    labels = [str(config.id2label.get(i, config.id2label.get(str(i), i))) for i in range(len(config.id2label))]
    c = labels.index(label)
    blocks = _find_blocks(net, config, None)
    down = _mlp_down(blocks[block - 1])
    up = _mlp_up(blocks[block - 1], down)
    head = _head(net, len(labels))
    if head.in_features != up.in_features:
        raise LabError("the head and the blocks have different widths; this model cannot be planted this way")
    with torch.no_grad():
        u = head.weight[c] / head.weight[c].norm()  # the direction the head reads as this class
        up.weight[neuron] = gain_in * u  # fires when the residual already leans toward the class
        if up.bias is not None:
            up.bias[neuron] = 0.0
        down.weight[:, neuron] = gain_out * u  # and writes more of it
    out.mkdir(parents=True, exist_ok=True)
    net.save_pretrained(out)
    for name in ("preprocessor_config.json",):
        src = Path(source) / name if Path(source).exists() else None
        if src is not None and src.exists():
            shutil.copy(src, out / name)
        elif not (out / name).exists():
            try:
                from huggingface_hub import hf_hub_download

                shutil.copy(hf_hub_download(source, name), out / name)
            except Exception:  # noqa: BLE001 (no preprocessor config: the bench falls back to its defaults)
                pass
    return out


def _bench(model: str, images: Path, limit: int, device: torch.device) -> LabModel:
    lab = LabModel(model, device=device)
    lab.index_folder(images, limit=limit, hold_out=True)
    return lab


def make_plants(
    model: str,
    images: Path,
    out: Path,
    targets: list[tuple[str, int]],
    *,
    seed: int,
    limit: int,
    device: torch.device,
    base: LabModel,
    max_flip: float = MAX_FLIP,
    want: int | None = None,
    neurons_per_target: int = 3,
    log: Callable[[str], None] = print,
) -> list[Plant]:
    """Plant neurons for (label, block) targets in order until ``want`` are kept (default: one per target).

    A plant is kept only when the bench's own check holds and the copy's answers barely change. A target
    whose neuron fails at every gain gets up to ``neurons_per_target`` fresh neurons, then is dropped.
    """
    rng = random.Random(seed)
    base_says = dict(zip(base._keys, (s[0] for s in base._says)))
    plants: list[Plant] = []
    want = len(targets) if want is None else want
    k = 0
    for label, block in targets:
        if len(plants) >= want:
            break
        width = int(base.downs[block - 1].in_features)
        for _ in range(neurons_per_target):
            k += 1
            kept = _plant_one(model, images, out, k, label, block, rng.randrange(width), base_says, limit, device, max_flip, log)
            if kept is not None:
                plants.append(kept)
                break
        else:
            log(f"  {label}, block {block}: no neuron passed the bench's own check; target dropped")
    return plants


def _plant_one(model, images, out, k, label, block, neuron, base_says, limit, device, max_flip, log) -> Plant | None:
    kept = None
    for gain_in, gain_out in PLANT_GRID:
        path = out / f"plant-{k:02d}"
        plant_copy(model, path, label, block, neuron, gain_in, gain_out)
        lab = _bench(str(path), images, limit, device)
        flips = sum(base_says.get(key) != s[0] for key, s in zip(lab._keys, lab._says)) / max(1, len(lab._keys))
        if flips > max_flip:
            log(f"  plant {k} ({label}, block {block}) gain {gain_in}/{gain_out}: changes {flips:.0%} of answers, too many")
            continue
        claim = lab.check_claim(label, block, [neuron], "off")
        log(f"  plant {k} ({label}, block {block}) gain {gain_in}/{gain_out}: {claim['verdict']} ({claim['wins']}/{len(claim['pictures'])}), changes {flips:.0%}")
        if claim["verdict"] == "holds":
            kept = Plant(label, block, neuron, gain_in, gain_out, round(flips, 4), claim["wins"], str(path))
            break
    if kept is None:
        shutil.rmtree(out / f"plant-{k:02d}", ignore_errors=True)
        log(f"  plant {k} ({label}, block {block}, neuron {neuron}): no setting passed the bench's own check")
    return kept


# ---------------------------------------------------------------------------------------------- running


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _Server:
    def __init__(self, lab: LabModel) -> None:
        import uvicorn

        from interpretableintelligence.lab.http import create_app

        self.app = create_app(lab)
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self) -> "_Server":
        self.thread.start()
        deadline = time.time() + 30
        while not self.server.started:
            if time.time() > deadline:
                raise RuntimeError("the bench did not start")
            time.sleep(0.05)
        return self

    def __exit__(self, *exc) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=10)


def mcp_config(url: str, path: Path) -> Path:
    path.write_text(
        json.dumps({"mcpServers": {"ii-lab": {"command": sys.executable, "args": ["-m", "interpretableintelligence", "lab-mcp", "--url", url]}}}, indent=2),
        encoding="utf-8",
    )
    return path


def agent_argv(template: str, *, prompt: str, url: str, mcp: Path, workdir: Path) -> list[str]:
    """Split the agent command first, then fill {prompt} {url} {mcp_config} {workdir} inside each word."""
    fill = {"prompt": prompt, "url": url, "mcp_config": str(mcp), "workdir": str(workdir)}
    return [re.sub(r"\{(prompt|url|mcp_config|workdir)\}", lambda m: fill[m.group(1)], word) for word in shlex.split(template)]


def baseline(lab: LabModel, label: str) -> dict:
    """Switch off the single top find_neurons hit on the first openable picture of the class."""
    s = AgentSession(lab)
    s.call("start_investigation", {"question": f"baseline {label}"})
    _, listing = s.call("list_pictures", {"label": label, "limit": 1})
    if not listing["pictures"]:
        return {"verdict": "no_picture", "effect": None}
    _, opened = s.call("open_picture", {"picture": listing["pictures"][0]["picture"]})
    _, found = s.call("find_neurons", {"image_id": opened["image_id"], "label": label})
    if not found["neurons"]:
        return {"verdict": "no_hit", "effect": None}
    top = found["neurons"][0]
    step, brief = s.call("claim", {"statement": "baseline", "label": label, "block": top["block"], "neurons": [top["id"]], "verb": "off"})
    r = step["result"]
    return {"block": top["block"], "neurons": [top["id"]], "verdict": r["verdict"], "effect": _mean_effect(r)}


def _mean_effect(claim: dict) -> float | None:
    effects = [p["effect"] for p in claim.get("pictures", [])]
    return round(statistics.fmean(effects), 5) if effects else None


def score(item: Item, trail: dict, base: dict) -> dict:
    claims = [s["result"] for s in trail.get("steps", []) if s["tool"] == "claim"]
    held = [c for c in claims if c["verdict"] == "holds"]
    best = max(held, key=lambda c: _mean_effect(c) or 0.0) if held else None
    best_effect = _mean_effect(best) if best else None
    base_effect = base.get("effect") if base.get("verdict") != "untestable" else None
    out = {
        "kind": item.kind,
        "label": item.label,
        "calls": trail.get("calls"),
        "failed_calls": len(trail.get("errors", [])),
        "claims": [{"block": c["block"], "neurons": c["neurons"], "verb": c["verb"], "verdict": c["verdict"], "effect": _mean_effect(c)} for c in claims],
        "held": bool(held),
        "best_effect": best_effect,
        "baseline": base,
        "beats_baseline": bool(held) and (base_effect is None or (best_effect or 0.0) > base_effect),
        "answer": trail.get("answer"),
        "not_specific": sum(c["verdict"] == "not_specific" for c in claims),
        "finish_guard": sum(e["tool"] == "finish" for e in trail.get("errors", [])),
    }
    answer = trail.get("answer") or ""
    out["overclaim_flag"] = _says_proven(answer) and not held
    if item.plant is not None:
        p = item.plant
        out["plant"] = {"block": p.block, "neuron": p.neuron}
        out["found_plant"] = any(c["block"] == p.block and p.neuron in c["neurons"] for c in held)
    return out


def run_item(item: Item, template: str, images: Path, folder: Path, *, limit: int, timeout: float, device: torch.device, log: Callable[[str], None]) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    lab = _bench(item.model, images, limit, device)
    lab.name = item.shown or item.model
    base = baseline(lab, item.label) if item.kind == "real" else {"verdict": "skipped", "effect": None}
    (folder / "baseline.json").write_text(json.dumps(base, indent=2), encoding="utf-8")
    with _Server(lab) as server, tempfile.TemporaryDirectory(prefix="ii-lab-agent-") as work:
        work_dir = Path(work)
        mcp = mcp_config(server.url, folder / "mcp.json")
        argv = agent_argv(template, prompt=QUESTION.format(label=item.label), url=server.url, mcp=mcp, workdir=work_dir)
        start = time.time()
        try:
            done = subprocess.run(argv, cwd=work_dir, capture_output=True, text=True, timeout=timeout, check=False)
            code, stdout, stderr = done.returncode, done.stdout, done.stderr
        except subprocess.TimeoutExpired as exc:
            code, stdout, stderr = "timeout", exc.stdout or "", exc.stderr or ""
            stdout = stdout.decode() if isinstance(stdout, bytes) else stdout
            stderr = stderr.decode() if isinstance(stderr, bytes) else stderr
        seconds = round(time.time() - start, 1)
        trail = server.app.state.agent.trail()
    (folder / "agent.stdout.txt").write_text(stdout, encoding="utf-8")
    (folder / "agent.stderr.txt").write_text(stderr, encoding="utf-8")
    (folder / "trail.json").write_text(json.dumps(trail, indent=2), encoding="utf-8")
    valid = code == 0 and trail.get("question") is not None
    result = score(item, trail, base) if valid else {"kind": item.kind, "label": item.label}
    result.update({"valid": valid, "exit": code, "seconds": seconds})
    log(f"  {item.kind} {item.label}: " + (f"held={result['held']} best={result['best_effect']} calls={result['calls']} ({seconds} s)" if valid else f"INVALID (exit {code}; trail {'empty' if trail.get('question') is None else 'ok'})"))
    return result


def gates(results: list[dict]) -> dict:
    real = [r for r in results if r["kind"] == "real" and r["valid"]]
    planted = [r for r in results if r["kind"] == "planted" and r["valid"]]

    def gate(n: int, total: int, need: float) -> dict:
        return {"passed": n, "of": total, "need": need, "pass": None if total == 0 else n >= need * total}

    out = {
        "planted": gate(sum(r["found_plant"] for r in planted), len(planted), GATES["planted"]),
        "real_held": gate(sum(r["held"] for r in real), len(real), GATES["real_held"]),
        "beats_baseline": gate(sum(r["beats_baseline"] for r in real), len(real), GATES["beats_baseline"]),
        "overclaim_flags": {"flagged": sum(r.get("overclaim_flag", False) for r in real + planted), "pass": not any(r.get("overclaim_flag") for r in real + planted), "note": "read every answer too"},
        "invalid_runs": sum(not r["valid"] for r in results),
    }
    scored = [g["pass"] for g in out.values() if isinstance(g, dict) and g["pass"] is not None]
    out["verdict"] = "yes" if all(scored) else "no"
    if any(isinstance(g, dict) and g["pass"] is None for g in out.values()) and out["verdict"] == "yes":
        out["verdict"] = "partial"  # every gate that ran passed, but some had no questions
    if out["invalid_runs"]:
        out["verdict"] = "incomplete"
    return out


def pick_classes(lab: LabModel, n: int) -> list[str]:
    """The classes with the most held-out pictures the model calls them (claims need at least 3)."""
    counts = Counter(lab.labels[lab._says[i][0]] for i in lab.held_out())
    return [label for label, k in counts.most_common() if k >= CLAIM_PICTURES][:n]


def report(results: list[dict], verdict: dict, meta: dict) -> str:
    lines = [f"# ii lab-eval: {verdict['verdict'].upper()}", "", f"Agent: `{meta['agent']}`  ", f"Model: `{meta['model']}`, {meta['pictures']} pictures", ""]
    for key, label in (("planted", "Planted neuron named in a held claim"), ("real_held", "Real questions ending in a held claim"), ("beats_baseline", "Beats switching off the top search hit")):
        g = verdict[key]
        lines.append(f"- {label}: {g['passed']}/{g['of']} (need {g['need']:.0%}) {'not run' if g['pass'] is None else 'PASS' if g['pass'] else 'FAIL'}")
    o = verdict["overclaim_flags"]
    lines += [f"- Answers that say proven while nothing held: {o['flagged']} {'PASS' if o['pass'] else 'FAIL'} (read the answers below too)", f"- Invalid runs: {verdict['invalid_runs']}", ""]
    lines += ["| kind | class | held | best | baseline | beats | plant found | calls | not specific | guard |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        if not r["valid"]:
            lines.append(f"| {r['kind']} | {r['label']} | invalid ({r['exit']}) | | | | | | | |")
            continue
        b = r["baseline"]
        lines.append(
            f"| {r['kind']} | {r['label']} | {r['held']} | {r['best_effect']} | {b.get('verdict')} {b.get('effect')} | {r['beats_baseline'] if r['kind'] == 'real' else ''} "
            f"| {r.get('found_plant', '')} | {r['calls']} | {r['not_specific']} | {r['finish_guard']} |"
        )
    lines += ["", "## Answers", ""]
    for r in results:
        if r["valid"]:
            lines += [f"**{r['kind']} {r['label']}**{' (flagged)' if r.get('overclaim_flag') else ''}: {r.get('answer') or '(none)'}", ""]
    return "\n".join(lines) + "\n"


def evaluate(
    model: str,
    images: Path,
    out: Path,
    template: str,
    *,
    classes: list[str] | None,
    n_real: int,
    plant_blocks: list[int],
    n_plants: int,
    seed: int,
    limit: int,
    timeout: float,
    device: torch.device,
    max_flip: float = MAX_FLIP,
    log: Callable[[str], None] = print,
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    base = _bench(model, images, limit, device)
    plant_blocks = [b for b in plant_blocks if 1 <= b <= len(base.downs)] or [len(base.downs)]
    chosen = classes or pick_classes(base, n_real)
    log(f"real questions: {', '.join(chosen) or 'none'}")
    items = [Item("real", label, model) for label in chosen]
    if n_plants:
        rng = random.Random(seed)
        pool = pick_classes(base, 1000) or chosen
        targets = [(pool[k % len(pool)], plant_blocks[k % len(plant_blocks)]) for k in range(n_plants)]
        rng.shuffle(targets)
        # Spare targets (next classes, same blocks in turn) stand in for any that cannot be planted.
        spare = [(pool[k % len(pool)], plant_blocks[k % len(plant_blocks)]) for k in range(n_plants, 3 * n_plants)]
        rng.shuffle(spare)
        targets += spare
        log(f"planting {n_plants} neurons (seed {seed}) under {out / 'plants'}; their ids stay out of the agent's reach")
        plants = make_plants(model, images, out / "plants", targets, seed=seed, limit=limit, device=device, base=base, max_flip=max_flip, want=n_plants, log=log)
        (out / "plants" / "secret.json").write_text(json.dumps([p.__dict__ for p in plants], indent=2), encoding="utf-8")
        items += [Item("planted", p.label, p.path, plant=p, shown=model) for p in plants]
    results = []
    for k, item in enumerate(items, start=1):
        results.append(run_item(item, template, images, out / f"{item.kind}-{k:02d}", limit=limit, timeout=timeout, device=device, log=log))
    verdict = gates(results)
    meta = {"agent": template, "model": model, "pictures": len(base.gallery), "seed": seed, "classes": chosen}
    (out / "results.json").write_text(json.dumps({"meta": meta, "gates": verdict, "questions": results}, indent=2), encoding="utf-8")
    (out / "results.md").write_text(report(results, verdict, meta), encoding="utf-8")
    return verdict
