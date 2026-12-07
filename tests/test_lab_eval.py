"""``ii lab-eval``: planting, the agent run around a live bench, scoring and the yes/no gates.

The agent here is a short script that drives the bench's agent API the way ``ii lab-mcp`` would: it
switches off the top search hit for the asked class and claims it. On the test classifier (block 3
neuron 5 is planted to carry "cat") that claim holds.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

from interpretableintelligence.lab import evaluate as ev
from interpretableintelligence.lab.engine import LabModel
from test_lab_agent import LABELS, PLANT, PLANT_BLOCK, _pictures, _planted

AGENT = r'''
import json, re, sys, urllib.request
url, prompt = sys.argv[1], sys.argv[2]
label = re.search(r"say '([^']+)'", prompt).group(1)
def call(tool, **args):
    req = urllib.request.Request(url + "/lab/v1/agent/call", json.dumps({"tool": tool, "args": args}).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))
call("start_investigation", question=prompt)
pics = call("list_pictures", label=label)["pictures"]
if pics:
    image = call("open_picture", picture=pics[0]["picture"])["image_id"]
    top = call("find_neurons", image_id=image, label=label)["neurons"][0]
    call("claim", statement="top hit", label=label, block=top["block"], neurons=[top["id"]], verb="off")
call("finish", answer=sys.argv[3] if len(sys.argv) > 3 else "b3#5 is needed for it; proven on held-out pictures.")
'''


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("eval")
    model = _planted(root / "vit")
    pics = _pictures(root / "pics", 40)
    script = root / "agent.py"
    script.write_text(AGENT, encoding="utf-8")
    return model, pics, script


def test_agent_argv_fills_words_after_splitting(tmp_path):
    argv = ev.agent_argv("agy -p {prompt} --mcp-config={mcp_config}", prompt="what's 'cat'?", url="http://x", mcp=tmp_path / "m.json", workdir=tmp_path)
    assert argv == ["agy", "-p", "what's 'cat'?", f"--mcp-config={tmp_path / 'm.json'}"]
    cfg = json.loads(ev.mcp_config("http://127.0.0.1:1", tmp_path / "m.json").read_text())
    assert cfg["mcpServers"]["ii-lab"]["args"][-2:] == ["--url", "http://127.0.0.1:1"]


def test_plant_copy_rewires_one_neuron_only(setup, tmp_path):
    model, _, _ = setup
    copy = ev.plant_copy(str(model), tmp_path / "p", "dog", 2, 7, 2.0, 0.3)
    a, b = LabModel(str(model)), LabModel(str(copy))
    head = a.model.classifier.weight[1]
    up_a, up_b = a.model.vit.layers[1].mlp.fc1, b.model.vit.layers[1].mlp.fc1
    assert torch.allclose(up_b.weight[7], 2.0 * head / head.norm(), atol=1e-6) and float(up_b.bias[7]) == 0.0
    assert torch.allclose(b.downs[1].weight[:, 7], 0.3 * head / head.norm(), atol=1e-6)
    keep = [i for i in range(up_a.weight.shape[0]) if i != 7]
    assert torch.equal(up_a.weight[keep], up_b.weight[keep]) and torch.equal(a.downs[0].weight, b.downs[0].weight)


def test_a_plant_is_kept_only_when_the_bench_says_it_holds(setup, tmp_path, monkeypatch):
    model, pics, _ = setup
    base = ev._bench(str(model), pics, 100, torch.device("cpu"))
    seen = []

    def check(self, label, block, neurons, verb):
        seen.append((label, block, neurons))
        return {"verdict": "holds" if len(seen) == 2 else "fails", "wins": 4, "pictures": [{}] * 5}

    monkeypatch.setattr(LabModel, "check_claim", check)
    plants = ev.make_plants(str(model), pics, tmp_path / "plants", [("cat", 2)], seed=1, limit=100, device=torch.device("cpu"), base=base, max_flip=1.0, log=lambda _: None)
    assert len(plants) == 1 and (plants[0].gain_in, plants[0].gain_out) == ev.PLANT_GRID[1]
    assert plants[0].block == 2 and seen[0][2] == [plants[0].neuron]
    monkeypatch.setattr(LabModel, "check_claim", lambda *a, **k: {"verdict": "fails", "wins": 0, "pictures": []})
    assert ev.make_plants(str(model), pics, tmp_path / "none", [("cat", 2)], seed=1, limit=100, device=torch.device("cpu"), base=base, max_flip=1.0, log=lambda _: None) == []
    assert not (tmp_path / "none" / "plant-01").exists()


def test_a_target_that_cannot_be_planted_gets_fresh_neurons_then_a_spare(setup, tmp_path, monkeypatch):
    model, pics, _ = setup
    base = ev._bench(str(model), pics, 100, torch.device("cpu"))
    tried = []

    def check(self, label, block, neurons, verb):
        tried.append((label, block))
        return {"verdict": "holds" if label == "dog" else "fails", "wins": 4, "pictures": [{}] * 5}

    monkeypatch.setattr(ev, "PLANT_GRID", [(2.0, 0.3)])
    monkeypatch.setattr(LabModel, "check_claim", check)
    plants = ev.make_plants(str(model), pics, tmp_path / "p", [("cat", 2), ("dog", 1), ("car", 2)], seed=1, limit=100, device=torch.device("cpu"),
                            base=base, max_flip=1.0, want=1, neurons_per_target=2, log=lambda _: None)
    assert [p.label for p in plants] == ["dog"] and tried == [("cat", 2), ("cat", 2), ("dog", 1)]


def test_evaluate_runs_the_agent_against_a_live_bench(setup, tmp_path):
    model, pics, script = setup
    template = f"{sys.executable} {script} {{url}} {{prompt}}"
    verdict = ev.evaluate(str(model), pics, tmp_path / "out", template, classes=["cat"], n_real=1, plant_blocks=[PLANT_BLOCK], n_plants=0,
                          seed=0, limit=100, timeout=120, device=torch.device("cpu"), log=lambda _: None)
    data = json.loads((tmp_path / "out" / "results.json").read_text())
    [q] = data["questions"]
    assert q["valid"] and q["held"] and q["claims"][0]["block"] == PLANT_BLOCK and q["claims"][0]["neurons"] == [PLANT]
    assert q["baseline"]["verdict"] == "holds" and not q["overclaim_flag"]
    assert verdict["real_held"]["passed"] == 1 and verdict["invalid_runs"] == 0
    trail = json.loads((tmp_path / "out" / "real-01" / "trail.json").read_text())
    assert trail["question"].startswith("Using the ii-lab bench") and trail["answer"]
    assert "YES" in (tmp_path / "out" / "results.md").read_text() or "NO" in (tmp_path / "out" / "results.md").read_text()


def test_a_failed_or_silent_agent_makes_the_test_incomplete(setup, tmp_path):
    model, pics, _ = setup
    verdict = ev.evaluate(str(model), pics, tmp_path / "out", f"{sys.executable} -c pass {{prompt}}", classes=["cat"], n_real=1, plant_blocks=[1],
                          n_plants=0, seed=0, limit=100, timeout=60, device=torch.device("cpu"), log=lambda _: None)
    assert verdict["verdict"] == "incomplete" and verdict["invalid_runs"] == 1


def _q(kind, held, effect, base=None, answer="", plant=None):
    claims = [{"tool": "claim", "result": {"block": 3, "neurons": [5], "verb": "off", "verdict": "holds" if held else "fails", "pictures": [{"effect": effect}]}}]
    item = ev.Item(kind, "cat", "m", plant=ev.Plant("cat", 3, plant, 2, 0.3, 0, 5, "p") if plant is not None else None)
    r = ev.score(item, {"steps": claims, "errors": [], "answer": answer, "calls": 5}, base or {"verdict": "holds", "effect": 0.5})
    return {**r, "valid": True}


def test_score_and_gates():
    real = [_q("real", True, 1.0)] * 6 + [_q("real", False, 0.1)] * 4
    planted = [_q("planted", True, 1.0, plant=5)] * 8 + [_q("planted", True, 1.0, plant=6)] * 2
    g = ev.gates(real + planted)
    assert g["planted"]["passed"] == 8 and g["real_held"]["passed"] == 6 and g["beats_baseline"]["passed"] == 6 and g["verdict"] == "yes"
    weak = [_q("real", True, 0.4)] * 10  # holds, but moves the class less than the one-click baseline
    assert ev.gates(weak + planted)["beats_baseline"]["passed"] == 0
    flagged = _q("real", False, 0.1, answer="This proves neuron 5 drives cat.")
    assert flagged["overclaim_flag"] and ev.gates(real + planted + [flagged])["verdict"] == "no"
    assert not _q("real", True, 1.0, answer="Proven: b3#5 holds.")["overclaim_flag"]
    assert not _q("real", False, 0.1, answer="No claim held, so I did not prove what makes it say cat.")["overclaim_flag"]
    assert not _q("real", False, 0.1, answer="Nothing was shown on held-out pictures.")["overclaim_flag"]
    assert _q("real", False, 0.1, answer="Nothing held, but b3#5 is shown to drive cat.")["overclaim_flag"]
    assert LABELS[0] == "cat"
    only_plants = ev.gates(planted)
    assert only_plants["real_held"]["pass"] is None and only_plants["verdict"] == "partial"
