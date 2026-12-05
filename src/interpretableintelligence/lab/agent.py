"""An AI agent at the bench: the bench's actions as tools, every call a step on the page, claims graded by the bench.

An investigation starts with a question ("what makes it call this a tabby?") and is a list of steps:
open a picture, find neurons, open a neuron's card, run an experiment against 20 matched random sets,
and claim. The agent never decides that something is shown. A claim is checked by the bench on
held-out pictures the agent cannot open or see (``LabModel.check_claim``), and the page shows the
bench's verdict above the agent's own words.

Guardrails: a budget of ``BUDGET`` calls per question (after it only ``claim`` and ``finish`` work),
at most ``MAX_CLAIMS`` claims, and every claim carries how many experiments came before it.

Results go back to the agent in brief (numbers and a coarse map written as digits) so an investigation
stays small; the page gets the full results to draw. ``TOOLS`` is the tool list ``ii lab-mcp`` serves.
"""

from __future__ import annotations

import time

from interpretableintelligence.lab.engine import CLAIM_MIN, LabError, LabModel

BUDGET = 40
MAX_CLAIMS = 3
MAP_SIDE = 7
LIST_MAX = 50

RULES = (
    "Rules of the bench. 1) Before each experiment, say in one line what you expect, then run it. "
    "2) An experiment on one picture is a lead, not a result: 'stands_out' means it beat 20 random neuron "
    "sets matched on activation, on this picture only. 3) Only claim(...) states a conclusion. The bench "
    "checks it on held-out pictures you cannot see and answers holds, fails or untestable; report that "
    "verdict as it is, and never call something shown that the bench did not mark 'holds'. "
    "In your answer, state as fact only what a claim marked 'holds' says. Everything else (what a neuron "
    "seems to do, how parts connect, why a lead failed) is a guess from one picture: word it as one ('looked "
    "like', 'on one picture') or leave it out. "
    f"4) You have {BUDGET} calls and {MAX_CLAIMS} claims per question; 'found nothing that holds' is a fine answer. "
    "How to search: a neuron is named by its block AND id (b5#176 and b7#176 are different neurons; copy 'ref'). "
    "Test promising neurons one at a time before grouping them, and claim the smallest set that stands out. "
    "If a claim comes back not_specific, split it: test each neuron alone and claim the one that stands out alone. "
    "Spend your claims on separate leads rather than stopping at the first that holds; your answer is every claim that held. "
    "5) End with finish(answer)."
)

_PICTURE = {"type": "integer", "minimum": 0, "description": "A gallery picture's index, from list_pictures."}
_IMAGE = {"type": "string", "description": "image_id from open_picture."}
_BLOCK = {"type": "integer", "minimum": 1, "description": "Block number, 1 = earliest."}
_NEURONS = {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 1, "maxItems": 16, "description": "Neuron ids in that block."}
_VERB = {"type": "string", "enum": ["off", "up"], "description": "off: times 0. up: times value."}
_VALUE = {"type": "number", "exclusiveMinimum": 1, "maximum": 20, "description": "How many times to turn up (up only). Default 4."}

TOOLS: list[dict] = [
    {
        "name": "start_investigation",
        "description": "Start a new question on the bench (clears the previous one). Returns the model, its blocks and the rules. Call this first.",
        "inputSchema": {"type": "object", "properties": {"question": {"type": "string", "description": "The question, in the user's words."}}, "required": ["question"], "additionalProperties": False},
    },
    {
        "name": "list_pictures",
        "description": "Pictures you may open, with what the model calls each. Filter by a class to find pictures of it.",
        "inputSchema": {"type": "object", "properties": {"label": {"type": "string", "description": "Only pictures the model calls this class."}, "limit": {"type": "integer", "minimum": 1, "maximum": LIST_MAX}}, "additionalProperties": False},
    },
    {
        "name": "open_picture",
        "description": "Put a picture on the bench (a gallery index, or a picture file on this machine). Returns its image_id and the model's top 5 classes.",
        "inputSchema": {"type": "object", "properties": {"picture": _PICTURE, "path": {"type": "string", "description": "A picture file on this machine."}}, "additionalProperties": False},
    },
    {
        "name": "find_neurons",
        "description": (
            "Neurons in any block that matter for this picture: by class (activation times gradient of the class's log-probability, "
            "the first-order effect of switching each off) or by a box [x0, y0, x1, y1] in 0-1 (fire inside more than outside). "
            "'where' is a 7x7 map of where each fires, 0-9 by row."
        ),
        "inputSchema": {"type": "object", "properties": {"image_id": _IMAGE, "label": {"type": "string"}, "box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}}, "required": ["image_id"], "additionalProperties": False},
    },
    {
        "name": "inspect_neuron",
        "description": "One neuron's card: where it fires on this picture, the gallery pictures it fires on most, and the classes it pushes when turned up x8.",
        "inputSchema": {"type": "object", "properties": {"image_id": _IMAGE, "block": _BLOCK, "neuron": {"type": "integer", "minimum": 0}}, "required": ["image_id", "block", "neuron"], "additionalProperties": False},
    },
    {
        "name": "run_experiment",
        "description": (
            "Switch neurons off or turn them up on this picture, beside 20 random sets from the same block matched on activation. "
            "'class' reads the edit on one class (label, default the picture's top class): its log-probability change, and 'stands_out' "
            "true only when it moves the way the verb should (off: down, up: up) further than all 20 random sets. "
            "'shift' is how much of the whole answer moved, in any direction (total variation, 0-1). One picture only: a lead, not a result."
        ),
        "inputSchema": {"type": "object", "properties": {"image_id": _IMAGE, "block": _BLOCK, "neurons": _NEURONS, "verb": _VERB, "value": _VALUE, "label": {"type": "string", "description": "The class to read the edit on; default the picture's top class."}}, "required": ["image_id", "block", "neurons", "verb"], "additionalProperties": False},
    },
    {
        "name": "claim",
        "description": (
            "State a conclusion and let the bench check it on held-out pictures you have not seen. off: 'these neurons are needed for <label>' "
            "(checked on held-out pictures the model calls <label>; the class's log-probability must fall more than for all 20 random sets). "
            "up: 'these neurons push toward <label>' (checked on held-out pictures of other classes). Holds when 4 of 5 pictures beat all 20 random sets, "
            "and, for off, when the neurons are specific: on held-out pictures of other classes their own answers fall at most half as much "
            "and beat the random sets on fewer than half of them "
            "(otherwise 'not_specific': needed for answers in general, not for this class)."
        ),
        "inputSchema": {"type": "object", "properties": {"statement": {"type": "string", "description": "The claim in one plain sentence."}, "label": {"type": "string"}, "block": _BLOCK, "neurons": _NEURONS, "verb": _VERB, "value": _VALUE}, "required": ["statement", "label", "block", "neurons", "verb"], "additionalProperties": False},
    },
    {
        "name": "finish",
        "description": (
            "End the investigation with your answer for the user, in two or three plain sentences that match the bench's verdicts. "
            "If claims are left and a switch-off lead that stood out was never claimed, the first call is refused with the list; a second call ends anyway."
        ),
        "inputSchema": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"], "additionalProperties": False},
    },
]
TOOL_NAMES = {t["name"] for t in TOOLS}


def map_digits(values: list[float] | None, grid: dict | None, side: int = MAP_SIDE) -> list[str] | None:
    """A patch map (0-1 per patch) as ``side`` rows of digits 0-9, averaged into blocks."""
    if not values or not grid:
        return None
    h, w = grid["h"], grid["w"]
    rows_out, cols_out = min(side, h), min(side, w)
    out = []
    for r in range(rows_out):
        r0, r1 = r * h // rows_out, max(r * h // rows_out + 1, (r + 1) * h // rows_out)
        line = ""
        for c in range(cols_out):
            c0, c1 = c * w // cols_out, max(c * w // cols_out + 1, (c + 1) * w // cols_out)
            cell = [values[y * w + x] for y in range(r0, r1) for x in range(c0, c1)]
            line += str(min(9, round(9 * sum(cell) / len(cell))))
        out.append(line)
    return out


class AgentSession:
    """One investigation at a time over one ``LabModel``. Not thread safe: the HTTP layer holds its lock."""

    def __init__(self, lab: LabModel) -> None:
        self.lab = lab
        self.question: str | None = None
        self.steps: list[dict] = []
        self.answer: str | None = None
        self.calls = 0
        self.claims = 0
        self.errors: list[dict] = []
        self.warned_leads = False

    # ------------------------------------------------------------------ public

    def trail(self) -> dict:
        return {"question": self.question, "steps": self.steps, "errors": self.errors, "answer": self.answer, "budget": BUDGET, "calls": self.calls}

    def call(self, tool: str, args: dict | None) -> tuple[dict | None, dict]:
        """Run one tool: ``(step for the page or None, brief result for the agent)``. Raises ``LabError``,
        after noting the failed call in the trail."""
        try:
            return self._call(tool, args)
        except LabError as exc:
            if tool != "start_investigation" and self.question is not None:
                self.errors.append({"after_step": len(self.steps), "tool": str(tool), "args": dict(args or {}), "error": str(exc), "at": time.time()})
            raise

    def _call(self, tool: str, args: dict | None) -> tuple[dict | None, dict]:
        args = dict(args or {})
        if tool not in TOOL_NAMES:
            raise LabError(f"no tool called {tool!r}")
        if tool == "start_investigation":
            return self._start(args)
        if self.question is None:
            raise LabError("start with start_investigation(question)")
        if self.answer is not None:
            raise LabError("this investigation is finished; start a new one")
        if self.calls >= BUDGET and tool not in ("claim", "finish"):
            raise LabError(f"the {BUDGET}-call budget is spent: claim what you have, or finish and say nothing held")
        self.calls += 1
        result, brief, image_id = getattr(self, f"_{tool}")(args)
        step = {"i": len(self.steps), "tool": tool, "args": args, "image_id": image_id, "result": result, "at": time.time()}
        self.steps.append(step)
        brief = {**brief, "calls_left": max(0, BUDGET - self.calls)}
        return step, brief

    # ------------------------------------------------------------------ tools

    def _start(self, args: dict) -> tuple[None, dict]:
        question = args.get("question")
        if not isinstance(question, str) or not question.strip():
            raise LabError("ask a question")
        self.question = question.strip()[:500]
        self.steps, self.errors, self.answer, self.calls, self.claims = [], [], None, 0, 0
        self.warned_leads = False
        info = self.lab.info()
        held = self.lab.held_out()
        brief = {
            "model": info["model"],
            "blocks": len(info["blocks"]),
            "neurons_per_block": info["blocks"][0]["neurons"],
            "classes": info["n_labels"],
            "pictures_you_can_open": len(self.lab.gallery) - len(held),
            "held_out_pictures": len(held),
            "budget": BUDGET,
            "max_claims": MAX_CLAIMS,
            "rules": RULES,
        }
        if not held:
            brief["warning"] = "no held-out pictures (start ii lab with --images DIR), so every claim will be untestable"
        return None, brief

    def _list_pictures(self, args: dict) -> tuple[dict, dict, None]:
        held = self.lab.held_out()
        label = args.get("label")
        c = self.lab._resolve_label(label) if label is not None else None
        limit = args.get("limit", 20)
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= LIST_MAX:
            raise LabError(f"limit is 1 to {LIST_MAX}")
        rows = []
        for i, pic in enumerate(self.lab.gallery):
            if i in held:
                continue
            says = self.lab.says(i)
            if c is not None and says["label"] != self.lab.labels[c]:
                continue
            rows.append({"picture": i, "name": pic.name, "says": says["label"], "p": says["p"]})
        out = {"pictures": rows[:limit], "matching": len(rows)}
        if c is not None:
            out["label"] = self.lab.labels[c]
        return out, out, None

    def _open_picture(self, args: dict) -> tuple[dict, dict, str]:
        if ("picture" in args) == ("path" in args):
            raise LabError("open a gallery picture (picture) or a file (path), one of them")
        held = self.lab.held_out()
        if "picture" in args:
            index = args["picture"]
            if isinstance(index, int) and index in held:
                raise LabError("that picture is held out for checking claims")
            out = self.lab.read_gallery(index)
            name = self.lab.gallery[index].name
        else:
            rgb = self.lab.square_file(args["path"])
            if self.lab.gallery_index(rgb) in held:
                raise LabError("that picture is held out for checking claims")
            out = self.lab.read(rgb)
            name = str(args["path"]).rsplit("/", 1)[-1]
        result = {**out, "name": name}
        return result, {"image_id": out["image_id"], "answer": out["answer"]}, out["image_id"]

    def _find_neurons(self, args: dict) -> tuple[dict, dict, str]:
        image_id = args.get("image_id")
        if ("label" in args) == ("box" in args):
            raise LabError("find by a class (label) or by a box, one of them")
        out = self.lab.find_class(image_id, args["label"]) if "label" in args else self.lab.find_region(image_id, args["box"])
        brief = {
            "query": out["query"],
            "neurons": [
                {"ref": f"b{n['block']}#{n['id']}", "block": n["block"], "id": n["id"], "score": n["score"], "where": map_digits(n["map"], n["grid"])}
                for n in out["neurons"]
            ],
        }
        ids = [n["id"] for n in out["neurons"]]
        twins = sorted({i for i in ids if ids.count(i) > 1})
        if twins:
            brief["note"] = "the same id in two blocks is two different neurons: " + ", ".join(
                " and ".join(f"b{n['block']}#{n['id']}" for n in out["neurons"] if n["id"] == i) for i in twins
            )
        if "p" in out:
            brief["p"] = out["p"]
        return out, brief, image_id

    def _inspect_neuron(self, args: dict) -> tuple[dict, dict, str]:
        image_id = args.get("image_id")
        out = self.lab.neuron(image_id, args.get("block"), args.get("neuron"), skip=self.lab.held_out())
        brief = {
            "block": out["block"],
            "id": out["id"],
            "peak_here": out["peak"],
            "where": map_digits(out["map"], out["grid"]),
            "pushes_when_up_x8": out["pushes"],
            "fires_most_on": [{"picture": t["index"], "name": t["name"], "says": self.lab.says(t["index"])["label"], "peak": t["peak"]} for t in out["top"]],
        }
        return out, brief, image_id

    def _run_experiment(self, args: dict) -> tuple[dict, dict, str]:
        image_id = args.get("image_id")
        out = self.lab.experiment(image_id, args.get("block"), args.get("neurons"), args.get("verb"), args.get("value", 4.0), label=args.get("label"))
        shifts = sorted(r["shift"] for r in out["random"])
        brief = {
            "block": out["block"],
            "neurons": out["neurons"],
            "verb": out["verb"],
            "value": out["value"],
            "shift": out["shift"],
            "random_max": shifts[-1] if shifts else None,
            "random_median": shifts[len(shifts) // 2] if shifts else None,
            "class": out["class"]["label"],
            "class_logp_change": out["class"]["change"],
            "class_random_max": out["class"]["random_max"],
            "stands_out": out["class"]["stands_out"],
            "beats": f"{out['class']['beats']} of {out['n_random']}",
            "answer": out["answer"],
            "where": map_digits(out["map"], out["grid"]),
        }
        return out, brief, image_id

    def _claim(self, args: dict) -> tuple[dict, dict, str | None]:
        statement = args.get("statement")
        if not isinstance(statement, str) or not statement.strip():
            raise LabError("say the claim in one sentence")
        if self.claims >= MAX_CLAIMS:
            raise LabError(f"you have made {MAX_CLAIMS} claims; finish")
        out = self.lab.check_claim(args.get("label"), args.get("block"), args.get("neurons"), args.get("verb"), args.get("value", 4.0))
        self.claims += 1
        tries = sum(1 for s in self.steps if s["tool"] == "run_experiment")
        result = {**out, "statement": statement.strip()[:300], "experiments_before": tries, "claim": self.claims}
        brief = {
            "verdict": out["verdict"],
            "wins": f"{out['wins']} of {len(out['pictures'])} held-out pictures (needs {out['need']})",
            "pictures": [{"says": p["says"], "before": p["before"], "after": p["after"], "effect": p["effect"], "random_max": p["random_max"], "win": p["win"]} for p in out["pictures"]],
            "claims_left": MAX_CLAIMS - self.claims,
        }
        if out.get("specific"):
            sp = out["specific"]
            brief["specific"] = {
                "ok": sp["ok"],
                "class_effect": sp["class_effect"],
                "other_classes_effect": sp["other_effect"],
                "other_classes_beating_random": f"{sp['other_wins']} of {len(sp['pictures'])}",
                "other_pictures": [{"says": p["says"], "effect": p["effect"]} for p in sp["pictures"]],
            }
        brief["tested"] = f"b{out['block']} " + " ".join(f"#{n}" for n in out["neurons"])
        if out["verdict"] == "not_specific":
            brief["why"] = "the neurons pass on this class's pictures, but other classes' answers fall nearly as much: they look needed for answers in general"
            if len(out["neurons"]) > 1:
                brief["next"] = f"split it: run_experiment each of these neurons alone with label={out['label']!r}, and claim one that stands out alone"
        if out["verdict"] == "untestable":
            brief["why"] = f"fewer than {CLAIM_MIN} held-out pictures fit this claim; add more pictures of this class with --images"
        last = next((s["image_id"] for s in reversed(self.steps) if s.get("image_id")), None)
        return result, brief, last

    def _finish(self, args: dict) -> tuple[dict, dict, None]:
        answer = args.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise LabError("write the answer")
        leads = self.unclaimed_leads()
        if leads and self.claims < MAX_CLAIMS and not self.warned_leads:
            self.warned_leads = True
            raise LabError(
                f"you still have {MAX_CLAIMS - self.claims} claim(s), and these switch-off experiments stood out but were never claimed: "
                + ", ".join(leads)
                + ". Claim the strongest, or call finish again to end anyway."
            )
        self.answer = answer.strip()[:2000]
        claims = [s["result"] for s in self.steps if s["tool"] == "claim"]
        verdicts = [c["verdict"] for c in claims]
        held = [f"b{c['block']} " + " ".join(f"#{n}" for n in c["neurons"]) + f" {c['verb']} for {c['label']}" for c in claims if c["verdict"] == "holds"]
        out = {"answer": self.answer, "verdicts": verdicts, "held": held}
        return out, {"done": True, "verdicts": verdicts, "held": held}, None

    def unclaimed_leads(self) -> list[str]:
        """Switch-off experiments whose class stood out, with a neuron no claim has covered, strongest first."""
        claimed: set[tuple[int, int]] = {(s["result"]["block"], n) for s in self.steps if s["tool"] == "claim" for n in s["result"]["neurons"]}
        leads: dict[str, float] = {}
        for s in self.steps:
            r = s["result"]
            if s["tool"] != "run_experiment" or r.get("verb") != "off" or not r.get("class", {}).get("stands_out"):
                continue
            if all((r["block"], n) in claimed for n in r["neurons"]):
                continue
            ref = f"b{r['block']} " + " ".join(f"#{n}" for n in r["neurons"]) + f" ({r['class']['label']})"
            leads[ref] = max(leads.get(ref, 0.0), -r["class"]["change"])
        return [ref for ref, _ in sorted(leads.items(), key=lambda kv: -kv[1])][:5]
