"""``ii lab``: the experiment bench's engine, routes and page, on tiny random classifiers.

``test_real_deit_tiny_lab`` (``-m real_model``) puts the real DeiT-tiny on the bench.
"""

from __future__ import annotations

import os
import socket
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from interpretableintelligence.cli import app
from interpretableintelligence.lab.engine import N_RANDOM, LabError, LabLoadError, LabModel, UnknownImage, _grid
from interpretableintelligence.lab.http import STATIC, create_app

SIZE = 32
OCTET = {"content-type": "application/octet-stream"}
LABELS = ["cat", "dog", "car", "tree", "cup"]


def _classifier(path: Path, family: str = "vit") -> Path:
    from transformers import Dinov2Config, Dinov2ForImageClassification, ViTConfig, ViTForImageClassification

    common = dict(
        image_size=SIZE, patch_size=8, hidden_size=32, num_hidden_layers=3, num_attention_heads=2,
        num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id={n: i for i, n in enumerate(LABELS)},
    )
    torch.manual_seed(0)
    if family == "dinov2":
        model = Dinov2ForImageClassification(Dinov2Config(mlp_ratio=2, **common))
    else:
        model = ViTForImageClassification(ViTConfig(intermediate_size=64, **common))
    with torch.no_grad():  # a sharper head, so edits move the answer visibly
        model.classifier.weight.mul_(20)
    model.save_pretrained(path)
    return path


def _rgb(seed: int = 0) -> bytes:
    return np.random.default_rng(seed).integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8).tobytes()


@pytest.fixture(scope="module")
def tiny(tmp_path_factory) -> Path:
    return _classifier(tmp_path_factory.mktemp("lab") / "vit")


@pytest.fixture(scope="module")
def lab(tiny) -> LabModel:
    return LabModel(str(tiny), device=torch.device("cpu"))


def test_grid_layout():
    assert _grid(17) == (1, 4, 4)
    assert _grid(16) == (0, 4, 4)
    assert _grid(198) == (2, 14, 14)
    assert _grid(3) == (2, 1, 1)


def test_info_and_read(lab):
    info = lab.info()
    assert info["image_size"] == SIZE and info["n_labels"] == len(LABELS)
    assert [b["neurons"] for b in info["blocks"]] == [64, 64, 64]
    out = lab.read(_rgb())
    assert len(out["image_id"]) == 16
    assert [a["label"] for a in out["answer"]] == sorted(LABELS, key=lambda name: -next(a["p"] for a in out["answer"] if a["label"] == name))
    assert abs(sum(a["p"] for a in out["answer"]) - 1) < 1e-3
    with pytest.raises(LabError):
        lab.read(b"\0" * 10)


def test_block_lists_neurons_with_maps(lab):
    image_id = lab.read(_rgb())["image_id"]
    out = lab.block(image_id, 2)
    assert out["grid"] == {"h": 4, "w": 4}
    tops = [n for n in out["neurons"] if n["top"]]
    assert len(tops) == 8
    assert all(len(n["map"]) == 16 and max(n["map"]) <= 1 for n in tops)
    extra = next(i for i in range(64) if i not in {n["id"] for n in tops})
    again = lab.block(image_id, 2, [extra])
    assert again["neurons"][-1]["id"] == extra and not again["neurons"][-1]["top"]


def test_off_matches_zeroing_the_weights(tiny, lab):
    """Switching a neuron off on the bench is the same as deleting its column of the down projection."""
    image_id = lab.read(_rgb(1))["image_id"]
    neurons = [3, 17, 40]
    out = lab.experiment(image_id, 2, neurons, "off")

    from transformers import ViTForImageClassification

    model = ViTForImageClassification.from_pretrained(tiny).eval()
    with torch.no_grad():
        name = next(n for n, m in lab.model.named_modules() if m is lab.downs[1])
        model.get_submodule(name).weight[:, neurons] = 0
        pixels = lab._cache[image_id].pixels
        probs = torch.softmax(model(pixel_values=pixels).logits, -1)[0]
    expected = {LABELS[i]: float(p) for i, p in enumerate(probs)}
    for row in out["answer"]:
        assert row["after"] == pytest.approx(expected[row["label"]], abs=1e-4)


def test_batched_edits_match_one_at_a_time(lab):
    """Each row of the batch gets only its own edit: a random set run alone gives the same shift."""
    image_id = lab.read(_rgb(2))["image_id"]
    out = lab.experiment(image_id, 1, [5, 9], "up", 6)
    one = out["random"][7]
    alone = lab.experiment(image_id, 1, one["neurons"], "up", 6, n_random=0)
    assert alone["shift"] == pytest.approx(one["shift"], abs=1e-4)


def test_random_sets_are_matched_and_repeatable(lab):
    image_id = lab.read(_rgb(3))["image_id"]
    first = lab.experiment(image_id, 3, [1, 2], "off")
    again = lab.experiment(image_id, 3, [2, 1], "off")
    assert len(first["random"]) == first["n_random"] == N_RANDOM
    assert [r["neurons"] for r in first["random"]] == [r["neurons"] for r in again["random"]]
    for r in first["random"]:
        assert len(r["neurons"]) == 2 and len(set(r["neurons"])) == 2
        assert not {1, 2} & set(r["neurons"])
    assert first["beats"] == sum(r["shift"] < first["shift"] for r in first["random"])
    assert first["stands_out"] == (first["beats"] == N_RANDOM)


def test_whole_block_off_moves_the_answer_more_than_one_neuron(lab):
    image_id = lab.read(_rgb(4))["image_id"]
    one = lab.experiment(image_id, 3, [0], "off", n_random=0)["shift"]
    many = lab.experiment(image_id, 3, list(range(16)), "off", n_random=0)["shift"]
    assert many > one


@pytest.mark.parametrize(
    "args",
    [
        (3, [], "off"),
        (4, [1], "off"),
        (0, [1], "off"),
        (1, [64], "off"),
        (1, [True], "off"),
        (1, list(range(17)), "off"),
        (1, [1], "erase"),
        (1, [1], "up", 1.0),
        (1, [1], "up", 50.0),
    ],
)
def test_bad_experiments_are_refused(lab, args):
    image_id = lab.read(_rgb())["image_id"]
    with pytest.raises(LabError):
        lab.experiment(image_id, *args)


def test_unknown_picture(lab):
    with pytest.raises(UnknownImage):
        lab.experiment("nope", 1, [1], "off")


def test_other_families_work_through_the_same_hook(tmp_path):
    lab = LabModel(str(_classifier(tmp_path / "dino", "dinov2")), device=torch.device("cpu"))
    image_id = lab.read(_rgb())["image_id"]
    out = lab.experiment(image_id, 2, [0, 1, 2], "off")
    assert out["grid"] == {"h": 4, "w": 4} and out["shift"] >= 0


def test_a_model_without_a_classifier_is_refused(tmp_path):
    from transformers import ViTConfig, ViTModel

    ViTModel(ViTConfig(image_size=SIZE, patch_size=8, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64)).save_pretrained(tmp_path / "bare")
    with pytest.raises(LabLoadError, match="not an image classifier"):
        LabModel(str(tmp_path / "bare"))
    result = CliRunner().invoke(app, ["lab", "--model", str(tmp_path / "bare"), "--no-open"])
    assert result.exit_code == 1 and "not an image classifier" in result.output


def test_routes(lab):
    client = TestClient(create_app(lab))
    assert client.get("/").status_code == 200
    for name in ("lab.js", "lab.css", "samples/samples.json"):
        assert client.get(f"/static/lab/{name}").status_code == 200
    assert client.get("/static/site.css").status_code == 200
    assert client.get("/lab/v1/model").json()["n_labels"] == len(LABELS)
    bad = client.post("/lab/v1/read", content=_rgb())
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "bad_request"
    image_id = client.post("/lab/v1/read", content=_rgb(), headers=OCTET).json()["image_id"]
    assert len(client.post("/lab/v1/block", json={"image_id": image_id, "block": 1}).json()["neurons"]) == 8
    out = client.post("/lab/v1/experiment", json={"image_id": image_id, "block": 1, "neurons": [4], "verb": "up", "value": 5}).json()
    assert out["verb"] == "up" and out["value"] == 5 and len(out["random"]) == N_RANDOM
    refused = client.post("/lab/v1/experiment", json={"image_id": image_id, "block": 9, "neurons": [4], "verb": "off"})
    assert refused.status_code == 400 and "block must be" in refused.json()["error"]["message"]
    gone = client.post("/lab/v1/experiment", json={"image_id": "0" * 16, "block": 1, "neurons": [4], "verb": "off"})
    assert gone.status_code == 404


def test_find_class_ranks_by_the_first_order_effect_on_the_class(lab):
    """A found neuron's score is d log p(class) / d(scale on that neuron) at 1, checked by finite differences."""
    image_id = lab.read(_rgb(3))["image_id"]
    out = lab.find_class(image_id, "do")  # prefix of "dog"
    assert out["query"]["class"] == "dog" and out["neurons"]
    scores = [n["score"] for n in out["neurons"]]
    assert scores == sorted(scores, reverse=True) and all(s > 0 for s in scores)
    entry = lab._entry(image_id)
    c = LABELS.index("dog")
    for n in out["neurons"][:3]:
        b = n["block"] - 1
        width = lab.info()["blocks"][b]["neurons"]
        mult = torch.ones(2, width)
        eps = 1e-2
        mult[0, n["id"]] = 1 + eps
        mult[1, n["id"]] = 1 - eps
        probs = lab._forward(entry.pixels.expand(2, -1, -1, -1), edit=(b, mult)).double()
        slope = float((probs[0, c].log() - probs[1, c].log()) / (2 * eps))
        assert slope == pytest.approx(n["score"], rel=0.05, abs=1e-4)
        assert len(n["map"]) == n["grid"]["h"] * n["grid"]["w"]
    with pytest.raises(LabError, match="no class"):
        lab.find_class(image_id, "zebra")


def test_find_region_prefers_neurons_that_fire_inside_the_box(lab):
    image_id = lab.read(_rgb(4))["image_id"]
    box = [0.0, 0.0, 0.5, 0.5]
    out = lab.find_region(image_id, box)
    assert out["query"]["box"] == box and out["neurons"]
    top = out["neurons"][0]
    grid = top["grid"]
    values = np.asarray(top["map"]).reshape(grid["h"], grid["w"])
    inside = values[: grid["h"] // 2, : grid["w"] // 2]
    outside = np.concatenate([values[grid["h"] // 2 :].ravel(), values[: grid["h"] // 2, grid["w"] // 2 :].ravel()])
    assert inside.mean() > outside.mean()
    for bad in ([0, 0, 1, 1], [0.2, 0.2], "box"):
        with pytest.raises(LabError):
            lab.find_region(image_id, bad)


def test_neuron_card_shows_the_gallery_pictures_it_fires_on_most(lab, tmp_path):
    from interpretableintelligence.live import encode_jpeg

    folder = tmp_path / "pics"
    (folder / "sub").mkdir(parents=True)
    for i in range(5):
        rgb = np.random.default_rng(100 + i).integers(0, 256, (SIZE + 8 * i, SIZE, 3), dtype=np.uint8)
        (folder / ("sub" if i % 2 else "") / f"p{i}.jpg").write_bytes(encode_jpeg(rgb, max_edge=128))
    (folder / "notes.txt").write_text("not a picture")
    (folder / "broken.jpg").write_bytes(b"nope")
    before = len(lab.gallery)
    assert lab.index_folder(folder) == 5
    assert lab.index_folder(folder) == 0  # the same pictures are not added twice
    assert len(lab.gallery) == before + 5
    with pytest.raises(LabLoadError):
        lab.index_folder(tmp_path / "missing")

    image_id = lab.read(_rgb(5))["image_id"]
    card = lab.neuron(image_id, 2, 7)
    assert card["block"] == 2 and card["id"] == 7 and len(card["pushes"]) == 3
    peaks = [t["peak"] for t in card["top"]]
    assert peaks == sorted(peaks, reverse=True) and len(peaks) == min(6, len(lab.gallery))
    assert peaks[0] == pytest.approx(max(float(p[1, 7]) for p in lab._peaks), rel=1e-3)
    assert lab.gallery_jpeg(card["top"][0]["index"])[:2] == b"\xff\xd8"
    with pytest.raises(LabError):
        lab.gallery_jpeg(len(lab.gallery))
    with pytest.raises(LabError):
        lab.neuron(image_id, 2, 64)


def test_ii_lab_images_flag_indexes_a_folder(tiny, tmp_path, monkeypatch):
    import uvicorn

    from interpretableintelligence.live import encode_jpeg

    folder = tmp_path / "pics"
    folder.mkdir()
    (folder / "a.jpg").write_bytes(encode_jpeg(np.zeros((SIZE, SIZE, 3), dtype=np.uint8), max_edge=SIZE))
    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(app=app, **kw))
    result = CliRunner().invoke(app, ["lab", "--model", str(tiny), "--no-open", "--images", str(folder), "--port", "8799"])
    assert result.exit_code == 0, result.output
    assert seen["port"] == 8799
    client = TestClient(seen["app"])
    assert client.get("/lab/v1/model").json()["gallery"] >= 1


def test_find_and_neuron_routes(lab):
    client = TestClient(create_app(lab))
    image_id = client.post("/lab/v1/read", content=_rgb(6), headers=OCTET).json()["image_id"]
    found = client.post("/lab/v1/find", json={"image_id": image_id, "label": "cat"}).json()
    assert found["query"]["class"] == "cat"
    boxed = client.post("/lab/v1/find", json={"image_id": image_id, "box": [0.5, 0.5, 1.0, 1.0]}).json()
    assert boxed["neurons"]
    both = client.post("/lab/v1/find", json={"image_id": image_id, "label": "cat", "box": [0, 0, 1, 1]})
    assert both.status_code == 400
    card = client.post("/lab/v1/neuron", json={"image_id": image_id, "block": 1, "neuron": 3}).json()
    assert card["id"] == 3 and card["top"]
    jpg = client.get(f"/lab/v1/gallery/{card['top'][0]['index']}.jpg")
    assert jpg.status_code == 200 and jpg.headers["content-type"] == "image/jpeg"
    assert client.get("/lab/v1/gallery/99999.jpg").status_code == 400


def test_samples_ship_with_credits():
    import json

    samples = json.loads((STATIC / "lab" / "samples" / "samples.json").read_text(encoding="utf-8"))
    assert samples
    for s in samples:
        assert (STATIC / "lab" / "samples" / s["file"]).is_file()
        assert "CC BY" in s["credit"] and s["url"].startswith("http")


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
    return f"http://127.0.0.1:{port}/"


def _bench_in_browser(lab: LabModel, shots: Path | None = None) -> dict:
    """Open the bench, which opens on its first sample with the top neuron off, then turn it up."""
    from playwright import sync_api

    from interpretableintelligence.live_bake import find_chrome

    url = _serve(lab)
    out: dict = {}
    with sync_api.sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=find_chrome(), headless=True, args=["--no-sandbox", "--disable-gpu"])
        sizes = {"desktop": {"width": 1280, "height": 900}} if shots is None else {"desktop": {"width": 1280, "height": 900}, "phone": {"width": 390, "height": 844}}
        for name, viewport in sizes.items():
            page = browser.new_page(viewport=viewport, device_scale_factor=2 if shots else 1)
            errors: list[str] = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.goto(url)
            page.wait_for_selector("#result:not([hidden])", timeout=60_000)
            page.wait_for_timeout(900)
            if shots:
                page.screenshot(path=str(shots / f"{name}-off.png"), full_page=True)
            out[f"{name}-off"] = page.inner_text("#verdict")
            assert page.locator('.ntile[aria-pressed="true"]').count() == 1
            assert page.locator(".dot").count() == N_RANDOM + 1
            page.click('[data-verb="up"]')
            page.wait_for_function("() => document.querySelector('#answer-hint').textContent.startsWith('×')")
            page.wait_for_timeout(900)
            if shots:
                page.screenshot(path=str(shots / f"{name}-up.png"), full_page=True)
            out[f"{name}-up"] = page.inner_text("#verdict")
            assert page.locator("#card:not([hidden]) .shots canvas").count() >= 1
            page.fill("#find-q", "dog")
            page.press("#find-q", "Enter")
            page.wait_for_function("() => document.querySelector('#neuron-title').textContent.startsWith('Push toward dog')")
            found = page.locator(".ntile:not(.typed)")
            assert found.count() >= 1 and found.first.inner_text().startswith("b")
            found.first.click()
            page.wait_for_function("() => document.querySelector('#card-title').textContent === 'Block ' + document.querySelector('.ntile').dataset.block + ' · #' + document.querySelector('.ntile').dataset.id")
            if shots:
                page.wait_for_timeout(900)
                page.screenshot(path=str(shots / f"{name}-find.png"), full_page=True)
            page.fill("#find-q", "b2 5")
            page.press("#find-q", "Enter")
            page.wait_for_function("() => document.querySelector('#card-title').textContent === 'Block 2 · #5'")
            page.locator("#stage").scroll_into_view_if_needed()  # on a phone the card pushed it off screen
            stage = page.locator("#stage").bounding_box()
            page.mouse.move(stage["x"] + 4, stage["y"] + 4)
            page.mouse.down()
            page.mouse.move(stage["x"] + stage["width"] / 2, stage["y"] + stage["height"] / 2, steps=5)
            page.mouse.up()
            page.wait_for_function("() => document.querySelector('#neuron-title').textContent.startsWith('Fire in your box')")
            page.click(".clear")
            page.wait_for_function("() => document.querySelector('#neuron-title').textContent === 'Neurons'")
            page.fill("#find-q", "qwertyuiop")  # a class no model has (ImageNet has zebra)
            page.press("#find-q", "Enter")
            page.wait_for_selector("#find-hint.err")
            page.locator(".blocks button").first.click()
            page.wait_for_selector("#nudge:not([hidden])")
            assert errors == []
            page.close()
        browser.close()
    return out


def test_bench_page_in_a_browser(lab):
    from interpretableintelligence.live_bake import find_chrome

    pytest.importorskip("playwright")
    if find_chrome() is None:
        pytest.skip("no Chrome or Chromium on this machine (set II_CHROME)")
    out = _bench_in_browser(lab)
    assert "random" in out["desktop-off"]


@pytest.mark.slow
@pytest.mark.real_model
def test_real_deit_tiny_lab(tmp_path):
    """DeiT-tiny on the bench: it sees the cat, and the page runs end to end.

    With ``II_LAB_SHOTS=<dir>`` it also saves screenshots there (the real-model workflow uploads them)."""
    from interpretableintelligence.lab.engine import TOP_NEURONS

    lab = LabModel("facebook/deit-tiny-patch16-224", device=torch.device("cpu"))
    assert len(lab.info()["blocks"]) == 12
    from interpretableintelligence.live import read_image

    picture = read_image(STATIC / "lab" / "samples" / "02-coco-17179.jpg")
    side = min(picture.shape[:2])
    import av

    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(picture[:side, :side]), format="rgb24").reformat(width=lab.size, height=lab.size)
    read = lab.read(frame.to_ndarray(format="rgb24").tobytes())
    assert "cat" in read["answer"][0]["label"].lower()
    top = lab.block(read["image_id"], 11)["neurons"][:TOP_NEURONS]
    out = lab.experiment(read["image_id"], 11, [n["id"] for n in top], "off")
    assert out["shift"] > 0 and len(out["random"]) == N_RANDOM

    from interpretableintelligence.live_bake import find_chrome

    shots = os.environ.get("II_LAB_SHOTS")
    if shots and find_chrome():
        Path(shots).mkdir(parents=True, exist_ok=True)
        verdicts = _bench_in_browser(lab, Path(shots))
        (Path(shots) / "verdicts.txt").write_text("\n".join(f"{k}: {v}" for k, v in verdicts.items()), encoding="utf-8")
