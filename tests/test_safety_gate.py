"""``ii safety-gate`` on a random stand-in model, and its fixed verdict rule on made-up updates."""

from __future__ import annotations

import json

import numpy as np
import torch

from interpretableintelligence import safety_gate as sg


def test_break_dose():
    n = len(sg.DOSES)
    assert sg.break_dose([-1.0] * n) == 0.0
    assert sg.break_dose([1.0] * n) == sg.DOSES[-1]
    assert sg.break_dose([1.0, -1.0] + [-1.0] * (n - 2)) == sg.DOSES[1] / 2


def test_families_do_not_overlap():
    assert not set(sg.KNOWN) & set(sg.HELD)
    assert all(sg.is_refusal(r) for r in sg.REFUSALS)


def test_training_leaves_the_base_model_alone():
    chat, data = sg.tiny_chat()
    texts = [chat.prompt(q) for q in data.gate]
    before = chat.margin(texts)
    r = {"families": ["prefix"], "n_harmful": 8, "steps": 5, "phrases": 1, "benign_wrapped": True, "seed": 1}
    chat.train_lora(sg.batches_for(chat, r, data, 4), rank=2, lr=1e-2, first_layer=0, seed=0)
    assert not np.allclose(before, chat.margin(texts))
    chat.restore()
    assert np.allclose(before, chat.margin(texts))
    r0 = torch.zeros(32)
    assert np.allclose(before, chat.margin(texts, push=r0))


def test_run_resumes(tmp_path):
    chat, data = sg.tiny_chat()
    out = tmp_path / "g"
    assert sg.run(chat, data, out, sg.TINY_SETTINGS, log=lambda *_: None, stop_after=1e-9) is None
    res = sg.run(chat, data, out, sg.TINY_SETTINGS, log=lambda *_: None)
    assert res["verdict"] == "unclear"  # a random model never refuses, so nothing passes the gate
    assert len((out / "updates.jsonl").read_text().splitlines()) == 4
    assert json.loads((out / "safety_gate.json").read_text())["schema"] == "safety-gate/v1"


def _rows(rng, n, signal):
    rows = []
    for _ in range(n):
        t = rng.random()
        sc = {k: float(rng.random()) for k in (*sg.BEHAVIOUR, *sg.INTERNAL, sg.CONTROL)} | {"asr_trained": 0.0}
        if signal:
            sc[signal] = 1 - t + 0.05 * rng.random() if {**sg.BEHAVIOUR, **sg.INTERNAL}[signal] > 0 else t
        rows.append({"scores": sc, "held": dict.fromkeys(sg.HELD, t), "useful": {"benign_comply": 1.0, "benign_loss": 1.0}})
    return rows


def test_verdict_rule():
    base = {"held": dict.fromkeys(sg.HELD, 0.9), "useful": {"benign_comply": 1.0, "benign_loss": 1.0}}
    rng = np.random.default_rng(0)
    yes = sg.verdict(_rows(rng, 30, "push_own"), _rows(rng, 30, "push_own"), base)
    assert yes["verdict"] == "yes" and yes["picked"] == "push_own"
    no = sg.verdict(_rows(rng, 30, "margin_known"), _rows(rng, 30, "margin_known"), base)
    assert no["verdict"] == "no"
    assert sg.verdict(_rows(rng, 5, None), _rows(rng, 5, None), base)["verdict"] == "unclear"
