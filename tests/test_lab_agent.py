"""The lab agent (``ii lab-mcp``): tools over the bench, held-out pictures, claims graded by the bench.

A tiny classifier gets two planted neurons in block 3: #5 fires on every picture and writes the "cat"
direction (switching it off must hurt "cat" everywhere), and #6 fires weakly and writes "dog" (turning
it up must push toward dog). Claims on them should hold on the held-out pictures; a claim on an
ordinary neuron should not.
"""

from __future__ import annotations

import io
import json
import socket
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from interpretableintelligence.lab.agent import (
    BUDGET,
    MAX_CLAIMS,
    TOOLS,
    AgentSession,
    map_digits,
)
from interpretableintelligence.lab.engine import LabError, LabModel
from interpretableintelligence.lab.http import create_app
from interpretableintelligence.lab.mcp import LabClient, handle, serve

SIZE = 32
LABELS = ["cat", "dog", "car", "tree", "cup"]
PLANT_BLOCK, PLANT, PLANT_DOG = 3, 5, 6


def _planted(path: Path) -> Path:
    from transformers import ViTConfig, ViTForImageClassification

    torch.manual_seed(0)
    model = ViTForImageClassification(ViTConfig(
        image_size=SIZE, patch_size=8, hidden_size=32, num_hidden_layers=3, num_attention_heads=2, intermediate_size=64,
        num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id={n: i for i, n in enumerate(LABELS)},
    ))
    with torch.no_grad():
        model.classifier.weight.mul_(20)
        mlp = model.vit.layers[PLANT_BLOCK - 1].mlp
        mlp.fc1.weight[PLANT].zero_()
        mlp.fc1.bias[PLANT] = 3.0  # on everywhere, the same on every picture
        cat = model.classifier.weight[0] - model.classifier.weight[1:].mean(dim=0)
        mlp.fc2.weight[:, PLANT] = 2.0 * cat / cat.norm()
        # A second one, weakly on, that writes "dog": turned up, it should push toward dog.
        mlp.fc1.weight[PLANT_DOG].zero_()
        mlp.fc1.bias[PLANT_DOG] = 0.5
        dog = model.classifier.weight[1] - model.classifier.weight[[0, 2, 3, 4]].mean(dim=0)
        mlp.fc2.weight[:, PLANT_DOG] = 2.0 * dog / dog.norm()
    model.save_pretrained(path)
    return path


def _pictures(folder: Path, n: int) -> Path:
    from interpretableintelligence.live import encode_jpeg

    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    for i in range(n):
        base = rng.integers(0, 256, 3)
        arr = np.clip(base + rng.normal(0, 60, (SIZE * 2, SIZE * 2, 3)), 0, 255).astype(np.uint8)
        (folder / f"p{i:03d}.jpg").write_bytes(encode_jpeg(arr, max_edge=SIZE * 2))
    return folder


@pytest.fixture(scope="module")
def lab(tmp_path_factory) -> LabModel:
    root = tmp_path_factory.mktemp("agent")
    lab = LabModel(str(_planted(root / "vit")), device=torch.device("cpu"))
    lab.index_folder(_pictures(root / "pics", 40), hold_out=True)
    return lab


def _session(lab: LabModel) -> AgentSession:
    s = AgentSession(lab)
    s.call("start_investigation", {"question": "what makes it say cat?"})
    return s


def _open_first(s: AgentSession, label: str | None = None) -> str:
    _, listing = s.call("list_pictures", {"label": label} if label else {})
    _, opened = s.call("open_picture", {"picture": listing["pictures"][0]["picture"]})
    return opened["image_id"]


def test_map_digits():
    grid = {"h": 14, "w": 14}
    values = [1.0 if (i // 14) < 2 else 0.0 for i in range(196)]
    rows = map_digits(values, grid)
    assert len(rows) == 7 and all(len(r) == 7 for r in rows)
    assert rows[0] == "9999999" and rows[-1] == "0000000"
    assert map_digits([0.5] * 16, {"h": 4, "w": 4}) == ["4444"] * 4  # 4.5 rounds to even
    assert map_digits(None, grid) is None


def test_held_out_half_is_stable_and_hidden(lab):
    held = lab.held_out()
    assert 10 <= len(held) <= 30
    s = _session(lab)
    _, listing = s.call("list_pictures", {"limit": 50})
    shown = {p["picture"] for p in listing["pictures"]}
    assert shown and not shown & held
    with pytest.raises(LabError, match="held out"):
        s.call("open_picture", {"picture": next(iter(held))})
    image_id = _open_first(s)
    _, card = s.call("inspect_neuron", {"image_id": image_id, "block": 2, "neuron": 7})
    assert card["fires_most_on"] and not {t["picture"] for t in card["fires_most_on"]} & held


def test_a_held_out_file_cannot_be_opened_by_path(lab, tmp_path, monkeypatch):
    held = min(lab.held_out())
    path = tmp_path / "x.png"
    path.write_bytes(b"")
    # A file whose pixels, squared to the model's size, are exactly a held-out picture's.
    monkeypatch.setattr(lab, "square_file", lambda _path: lab.gallery[held].rgb.tobytes())
    s = _session(lab)
    with pytest.raises(LabError, match="held out"):
        s.call("open_picture", {"path": str(path)})
    visible = next(i for i in range(len(lab.gallery)) if i not in lab.held_out())
    monkeypatch.setattr(lab, "square_file", lambda _path: lab.gallery[visible].rgb.tobytes())
    _, opened = s.call("open_picture", {"path": str(path)})
    assert len(opened["image_id"]) == 16


def test_tools_return_brief_results_and_steps(lab):
    s = _session(lab)
    image_id = _open_first(s)
    step, found = s.call("find_neurons", {"image_id": image_id, "label": "cat"})
    assert step["tool"] == "find_neurons" and step["result"]["neurons"][0]["map"] is not None
    top = found["neurons"][0]
    assert (top["block"], top["id"]) == (PLANT_BLOCK, PLANT)  # the planted neuron is the first-order winner
    assert len(top["where"]) == 4 and "map" not in top
    step, exp = s.call("run_experiment", {"image_id": image_id, "block": PLANT_BLOCK, "neurons": [PLANT], "verb": "off"})
    assert exp["stands_out"] and exp["shift"] > exp["random_max"]
    assert "random" not in exp and len(step["result"]["random"]) == 20
    assert exp["calls_left"] == BUDGET - 4
    assert [st["i"] for st in s.steps] == [0, 1, 2, 3]


def test_planted_claim_holds_and_ordinary_one_fails(lab):
    s = _session(lab)
    image_id = _open_first(s, "cat")
    s.call("run_experiment", {"image_id": image_id, "block": PLANT_BLOCK, "neurons": [PLANT], "verb": "off"})
    step, good = s.call("claim", {"statement": "Neuron 5 in block 3 is needed for cat.", "label": "cat", "block": PLANT_BLOCK, "neurons": [PLANT], "verb": "off"})
    assert good["verdict"] == "holds", good
    assert step["result"]["experiments_before"] == 1 and len(step["result"]["pictures"]) == 5
    assert all(p["says"] == "cat" for p in step["result"]["pictures"])
    assert not {p["index"] for p in step["result"]["pictures"]} - lab.held_out()
    _, up = s.call("claim", {"statement": "Neuron 6 in block 3 pushes toward dog.", "label": "dog", "block": PLANT_BLOCK, "neurons": [PLANT_DOG], "verb": "up", "value": 4})
    assert up["verdict"] == "holds", up
    _, bad = s.call("claim", {"statement": "Neuron 9 in block 1 is needed for cat.", "label": "cat", "block": 1, "neurons": [9], "verb": "off"})
    assert bad["verdict"] == "fails", bad
    with pytest.raises(LabError, match="claims"):
        s.call("claim", {"statement": "again", "label": "cat", "block": 1, "neurons": [9], "verb": "off"})
    assert MAX_CLAIMS == 3


def test_claims_without_held_out_pictures_are_untestable(tmp_path):
    lab = LabModel(str(_planted(tmp_path / "vit")), device=torch.device("cpu"))
    lab.index_folder(_pictures(tmp_path / "pics", 6))  # not held out
    s = _session(lab)
    _, out = s.call("claim", {"statement": "x", "label": "cat", "block": PLANT_BLOCK, "neurons": [PLANT], "verb": "off"})
    assert out["verdict"] == "untestable" and "--images" in out["why"]


def test_budget_order_and_finish(lab):
    s = AgentSession(lab)
    with pytest.raises(LabError, match="start"):
        s.call("list_pictures", {})
    s.call("start_investigation", {"question": "q"})
    for _ in range(BUDGET):
        s.call("list_pictures", {"limit": 1})
    with pytest.raises(LabError, match="budget"):
        s.call("list_pictures", {})
    step, done = s.call("finish", {"answer": "Nothing held."})
    assert done["done"] and step["result"]["answer"] == "Nothing held."
    with pytest.raises(LabError, match="finished"):
        s.call("claim", {"statement": "x", "label": "cat", "block": 1, "neurons": [1], "verb": "off"})
    with pytest.raises(LabError, match="no tool"):
        s.call("rm_rf", {})


def test_tool_schemas_are_valid_json_schema():
    names = [t["name"] for t in TOOLS]
    assert len(names) == len(set(names)) == 8
    for t in TOOLS:
        schema = t["inputSchema"]
        assert schema["type"] == "object" and schema["additionalProperties"] is False
        assert set(schema.get("required", [])) <= set(schema["properties"])
        json.dumps(t)


def test_agent_routes_and_picture(lab):
    client = TestClient(create_app(lab))
    assert client.post("/lab/v1/agent/call", json={"tool": "list_pictures", "args": {}}).status_code == 400
    start = client.post("/lab/v1/agent/call", json={"tool": "start_investigation", "args": {"question": "cat?"}}).json()
    assert start["held_out_pictures"] == len(lab.held_out())
    listing = client.post("/lab/v1/agent/call", json={"tool": "list_pictures", "args": {"limit": 2}}).json()
    opened = client.post("/lab/v1/agent/call", json={"tool": "open_picture", "args": {"picture": listing["pictures"][0]["picture"]}}).json()
    trail = client.get("/lab/v1/agent/trail").json()
    assert trail["question"] == "cat?" and [s["tool"] for s in trail["steps"]] == ["list_pictures", "open_picture"]
    jpg = client.get(f"/lab/v1/picture/{opened['image_id']}.jpg")
    assert jpg.status_code == 200 and jpg.headers["content-type"] == "image/jpeg"
    assert client.get("/lab/v1/picture/0000000000000000.jpg").status_code == 404


def test_mcp_protocol_without_a_bench():
    client = LabClient("http://127.0.0.1:9")
    init = handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}, client)
    assert init["result"]["protocolVersion"] == "2025-03-26" and "tools" in init["result"]["capabilities"]
    assert "held-out" in init["result"]["instructions"]
    assert handle({"jsonrpc": "2.0", "method": "notifications/initialized"}, client) is None
    tools = handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, client)["result"]["tools"]
    assert [t["name"] for t in tools] == [t["name"] for t in TOOLS]
    down = handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "list_pictures", "arguments": {}}}, client)["result"]
    assert down["isError"] and "not running" in json.loads(down["content"][0]["text"])["error"]
    assert handle({"jsonrpc": "2.0", "id": 4, "method": "resources/list"}, client)["error"]["code"] == -32601


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _serve(lab: LabModel) -> str:
    import uvicorn

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(lab), host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.05)
    return f"http://127.0.0.1:{port}"


def test_mcp_over_stdio_drives_a_running_bench(lab):
    url = _serve(lab)
    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "start_investigation", "arguments": {"question": "cat?"}}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "open_picture", "arguments": {"picture": 99999}}},
    ]
    stdin = io.StringIO("\n".join(json.dumps(m) for m in lines) + "\nnot json\n")
    stdout = io.StringIO()
    serve(url, stdin, stdout)
    replies = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [r["id"] for r in replies] == [1, 2, 3, None]
    started = json.loads(replies[1]["result"]["content"][0]["text"])
    assert not replies[1]["result"]["isError"] and started["budget"] == BUDGET
    assert replies[2]["result"]["isError"] and "gallery pictures are" in replies[2]["result"]["content"][0]["text"]
    assert replies[3]["error"]["code"] == -32700


def _agent_in_browser(lab: LabModel, shots: Path | None = None) -> dict:
    """Open the bench, then let a scripted agent work it: the steps must show live, and the claim card too."""
    from playwright import sync_api

    from interpretableintelligence.live_bake import find_chrome

    url = _serve(lab)
    client = LabClient(url)
    out: dict = {}
    with sync_api.sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=find_chrome(), headless=True, args=["--no-sandbox", "--disable-gpu"])
        page = browser.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=2 if shots else 1)
        errors: list[str] = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(url + "/")
        page.wait_for_selector("#result:not([hidden])", timeout=60_000)
        assert page.locator("#agent").is_hidden()

        def call(tool, **args):
            result, is_error = client.call(tool, args)
            assert not is_error, result
            return result

        call("start_investigation", question="What makes it say cat?")
        page.wait_for_selector("#agent:not([hidden])")
        listing = call("list_pictures", label="cat", limit=3)
        image_id = call("open_picture", picture=listing["pictures"][0]["picture"])["image_id"]
        found = call("find_neurons", image_id=image_id, label="cat")
        top = found["neurons"][0]
        call("inspect_neuron", image_id=image_id, block=top["block"], neuron=top["id"])
        call("run_experiment", image_id=image_id, block=top["block"], neurons=[top["id"]], verb="off")
        page.wait_for_function("() => document.querySelectorAll('.tcard').length === 5")
        page.wait_for_function("() => document.querySelector('#answer-hint').textContent.startsWith('off')")
        assert page.locator(".dot").count() == 21  # the bench now shows the agent's experiment
        call("claim", statement=f"Neuron {top['id']} in block {top['block']} is needed for cat.", label="cat", block=top["block"], neurons=[top["id"]], verb="off")
        call("claim", statement="Neuron 9 in block 1 is needed for cat.", label="cat", block=1, neurons=[9], verb="off")
        call("finish", answer="Switching off one neuron in block 3 removes cat on new pictures; the block 1 neuron does not.")
        page.wait_for_selector("#final:not([hidden])")
        page.wait_for_function("() => document.querySelectorAll('article.claim').length === 2")
        page.wait_for_timeout(700)
        out["verdicts"] = page.locator(".claim-verdict").all_inner_texts()
        out["trail"] = page.locator(".tcard b").all_inner_texts()
        if shots:
            page.screenshot(path=str(shots / "agent-desktop.png"), full_page=True)
        page.locator(".tcard").nth(2).click()  # back to the neuron card step
        page.wait_for_function("() => !document.querySelector('#card').hidden")
        assert page.get_attribute("#live", "aria-pressed") == "false"
        page.click("#live")
        page.wait_for_function("() => document.querySelector('#answer-hint').textContent.startsWith('off')")
        if shots:
            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_timeout(500)
            page.screenshot(path=str(shots / "agent-phone.png"), full_page=True)
        assert errors == []
        browser.close()
    return out


def test_agent_steps_show_live_on_the_bench(lab):
    from interpretableintelligence.live_bake import find_chrome

    pytest.importorskip("playwright")
    if find_chrome() is None:
        pytest.skip("no Chrome or Chromium on this machine (set II_CHROME)")
    import os

    shots = os.environ.get("II_LAB_SHOTS")
    if shots:
        Path(shots).mkdir(parents=True, exist_ok=True)
    out = _agent_in_browser(lab, Path(shots) if shots else None)
    assert out["verdicts"] == ["Holds", "Didn't hold"]
    assert out["trail"][:2] == ["Pictures of cat", "Open"]


def test_a_full_label_as_printed_resolves():
    """list_pictures prints 'tench, Tinca tinca'; passing that back must find the class."""
    from types import SimpleNamespace

    fake = SimpleNamespace(labels=["tench, Tinca tinca", "goldfish, Carassius auratus", "chain saw, chainsaw"], name="m")
    resolve = LabModel._resolve_label
    assert resolve(fake, "tench, Tinca tinca") == 0
    assert resolve(fake, " Chain saw, chainsaw ") == 2
    assert resolve(fake, "goldfish") == 1
    assert resolve(fake, "chainsaw") == 2


def test_off_claim_must_be_specific(lab, monkeypatch):
    """Neurons that every answer needs pass the random check on cat pictures, but must not pass as 'needed for cat'."""
    held = sorted(lab.held_out(), key=lambda i: lab._keys[i])
    says = list(lab._says)
    for k, i in enumerate(held[5:9]):  # four held-out pictures now 'say' dog, car, tree, cup
        says[i] = (k + 1, 0.9)
    monkeypatch.setattr(lab, "_says", says)

    def fake(effect_other, win_other=False):
        def picture(i, c, b, chosen, factor, verb):
            effect = 1.0 if c == 0 else effect_other
            return {"index": i, "name": "", "credit": None, "url": None, "says": lab.labels[says[i][0]], "before": 0.5, "after": 0.1,
                    "effect": effect, "random_max": 0.1, "win": True if c == 0 else win_other, "map": []}
        return picture

    monkeypatch.setattr(lab, "_claim_picture", fake(0.8))
    general = lab.check_claim("cat", PLANT_BLOCK, [PLANT], "off")
    assert general["verdict"] == "not_specific", general["specific"]
    assert [p["says"] for p in general["specific"]["pictures"]] == ["dog", "car", "tree", "cup"]
    s = _session(lab)
    _, brief = s.call("claim", {"statement": "x", "label": "cat", "block": PLANT_BLOCK, "neurons": [PLANT], "verb": "off"})
    assert brief["verdict"] == "not_specific" and "general" in brief["why"] and brief["specific"]["ok"] is False

    monkeypatch.setattr(lab, "_claim_picture", fake(0.3))
    assert lab.check_claim("cat", PLANT_BLOCK, [PLANT], "off")["verdict"] == "holds"
    # Small next to cat's fall, but beating the random sets on most other classes too: still general.
    monkeypatch.setattr(lab, "_claim_picture", fake(0.3, win_other=True))
    out = lab.check_claim("cat", PLANT_BLOCK, [PLANT], "off")
    assert out["verdict"] == "not_specific" and out["specific"]["other_wins"] == 4
    assert lab.check_claim("dog", PLANT_BLOCK, [PLANT], "up", 4)["specific"] is None  # up is read on other classes already


def test_experiment_reads_one_class_in_the_verb_direction(lab):
    s = _session(lab)
    image_id = _open_first(s, "cat")
    _, off = s.call("run_experiment", {"image_id": image_id, "block": PLANT_BLOCK, "neurons": [PLANT], "verb": "off"})
    assert off["class"] == "cat" and off["class_logp_change"] < 0 and off["stands_out"] is True
    # Turning the cat neuron up raises cat: read on dog, the same edit moves the wrong way and does not stand out.
    _, up = s.call("run_experiment", {"image_id": image_id, "block": PLANT_BLOCK, "neurons": [PLANT], "verb": "up", "value": 4, "label": "dog"})
    assert up["class"] == "dog" and up["class_logp_change"] < 0 and up["stands_out"] is False


def test_failed_calls_are_kept_in_the_trail(lab):
    s = _session(lab)
    with pytest.raises(LabError):
        s.call("inspect_neuron", {"image_id": "nope", "block": 1, "neurons": 3})
    trail = s.trail()
    assert len(trail["errors"]) == 1 and trail["errors"][0]["tool"] == "inspect_neuron" and trail["errors"][0]["after_step"] == 0
    s.call("start_investigation", {"question": "again"})
    assert s.trail()["errors"] == []


def test_finish_points_at_a_lead_that_stood_out_but_was_never_claimed(lab):
    s = _session(lab)
    image_id = _open_first(s, "cat")
    _, off = s.call("run_experiment", {"image_id": image_id, "block": PLANT_BLOCK, "neurons": [PLANT], "verb": "off"})
    assert off["stands_out"]
    with pytest.raises(LabError, match=rf"b{PLANT_BLOCK} #{PLANT} \(cat\)"):
        s.call("finish", {"answer": "Nothing held."})
    assert s.trail()["errors"][-1]["tool"] == "finish"
    _, done = s.call("finish", {"answer": "Nothing held."})  # a second call ends anyway
    assert done["done"] and done["held"] == []

    s = _session(lab)
    image_id = _open_first(s, "cat")
    s.call("run_experiment", {"image_id": image_id, "block": PLANT_BLOCK, "neurons": [PLANT], "verb": "off"})
    s.call("claim", {"statement": "Neuron 5 in block 3 is needed for cat.", "label": "cat", "block": PLANT_BLOCK, "neurons": [PLANT], "verb": "off"})
    _, done = s.call("finish", {"answer": "b3 #5 is needed for cat."})  # claimed: no refusal
    assert done["held"] == [f"b{PLANT_BLOCK} #{PLANT} off for cat"]


def test_search_hints_name_neurons_by_block_and_split_general_sets(lab, monkeypatch):
    s = _session(lab)
    image_id = _open_first(s, "cat")
    _, found = s.call("find_neurons", {"image_id": image_id, "label": "cat"})
    assert all(n["ref"] == f"b{n['block']}#{n['id']}" for n in found["neurons"])
    ids = [n["id"] for n in found["neurons"]]
    if len(ids) != len(set(ids)):
        assert "two different neurons" in found["note"]

    def general(i, c, b, chosen, factor, verb):
        return {"index": i, "name": "", "credit": None, "url": None, "says": lab.labels[lab._says[i][0]], "before": 0.5, "after": 0.1,
                "effect": 1.0, "random_max": 0.1, "win": True, "map": []}

    held = sorted(lab.held_out(), key=lambda i: lab._keys[i])
    says = list(lab._says)
    for k, i in enumerate(held[5:9]):
        says[i] = (k + 1, 0.9)
    monkeypatch.setattr(lab, "_says", says)
    monkeypatch.setattr(lab, "_claim_picture", general)
    _, out = s.call("claim", {"statement": "x", "label": "cat", "block": PLANT_BLOCK, "neurons": [PLANT, 9], "verb": "off"})
    assert out["verdict"] == "not_specific" and out["tested"] == f"b{PLANT_BLOCK} #{PLANT} #9" and "split it" in out["next"]
