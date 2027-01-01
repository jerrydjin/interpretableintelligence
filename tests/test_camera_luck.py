"""``ii camera-luck``: the share measure on known answers, the fixed verdict rule, and one tiny run with LeRobot."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
import torch

from interpretableintelligence import camera_luck as cl


def test_share_knows_which_camera_is_followed():
    rng = np.random.default_rng(0)
    o, m, ep = rng.normal(size=(60, 3)), rng.normal(size=(60, 3)), np.arange(60) // 6
    follow_a = cl.shares(o, m, o, m, ep)
    assert follow_a["overall"]["share"] == pytest.approx(1) and follow_a["overall"]["lo"] == pytest.approx(1)
    assert cl.shares(o, o, m, m, ep)["overall"]["share"] == pytest.approx(0)
    assert cl.shares(o, (o + m) / 2, (o + m) / 2, m, ep)["overall"]["share"] == pytest.approx(0.5)
    mixed = np.array([1.0, 0.0, 0.0])  # dimension 0 from A, the rest from B
    split = cl.shares(o, o + (m - o) * mixed, m - (m - o) * mixed, m, ep)
    assert [round(d["share"], 6) for d in split["dims"]] == [1, 0, 0]


def _final(share, width=0.05, error=0.3):
    one = {"share": share, "lo": share - width, "hi": share + width}
    return {"overall": one, "dims": [one], "error": error}


def test_verdict_rule():
    assert cl.verdict([_final(x) for x in (0.1, 0.2, 0.3, 0.8, 0.9, 0.9)])["verdict"] == "yes"
    assert cl.verdict([_final(x) for x in (0.45, 0.5, 0.5, 0.55, 0.5, 0.6)])["verdict"] == "no"
    assert cl.verdict([_final(x) for x in (0.6, 0.7, 0.8, 0.9, 0.95, 0.95)])["verdict"] == "no"
    assert cl.verdict([_final(x) for x in (0.35, 0.5, 0.5, 0.55, 0.5, 0.65)])["verdict"] == "unclear"
    assert cl.verdict([_final(x, error=0.9) for x in (0.1, 0.1, 0.1, 0.9, 0.9, 0.9)])["verdict"] == "unclear"


def test_pair_verdict_rule():
    split, even = [_final(x) for x in (0.1, 0.2, 0.3, 0.8, 0.9, 0.9)], [_final(x) for x in (0.45, 0.5, 0.5, 0.55, 0.5, 0.6)]
    assert cl.pair_verdict(split, even)["verdict"] == "yes"
    assert cl.pair_verdict(split, split)["verdict"] == "no"
    assert cl.pair_verdict(even, even)["verdict"] == "no"
    assert cl.pair_verdict(split, [_final(x) for x in (0.2, 0.5, 0.5, 0.55, 0.5, 0.75)])["verdict"] == "unclear"
    assert cl.pair_verdict(split, even[:3])["verdict"] == "unclear"


def test_held_out_episodes_and_pairs():
    data = cl.tiny_data()
    o, m = cl.pairs(data, 50)
    assert data.held[o].all() and data.held[m].all() and (data.episode[o] != data.episode[m]).all()
    t = cl._targets(data, np.array([23]), 4, "cpu")  # last frame of episode 0
    assert t["action_is_pad"][0].tolist() == [False, True, True, True]
    assert torch.equal(t["action"][0, 3], data.action[23])


def test_tiny_run_resumes(tmp_path):
    pytest.importorskip("lerobot", reason="needs lerobot==0.7.0")
    result = cl.run(cl.tiny_data(), tmp_path, cl.TINY_SETTINGS, torch.device("cpu"), log=lambda *_: None)
    assert result["verdict"] == "unclear" and len(result["finals"]) == 2
    before = (tmp_path / "seed-0.json").stat().st_mtime_ns
    cl.run(cl.tiny_data(), tmp_path, cl.TINY_SETTINGS, torch.device("cpu"), log=lambda *_: None)
    assert (tmp_path / "seed-0.json").stat().st_mtime_ns == before
    assert json.loads((tmp_path / "camera_luck.json").read_text())["schema"] == "camera-luck/v1"


def test_tiny_diffusion_run(tmp_path):
    pytest.importorskip("lerobot", reason="needs lerobot[diffusion]==0.7.0")
    pytest.importorskip("diffusers", reason="needs lerobot[diffusion]==0.7.0")
    data, s = cl.tiny_data(scale=2), dataclasses.replace(cl.TINY_SETTINGS, policy="diffusion", seeds=1)
    result = cl.run(data, tmp_path, s, torch.device("cpu"), log=lambda *_: None)
    assert result["verdict"] == "unclear" and set(result["finals"]) == {"separate", "shared"}
    a, b = (cl.build(data, dataclasses.replace(s, shared=x)) for x in (False, True))
    assert len(a.diffusion.rgb_encoder) == 2 and not hasattr(b.diffusion.rgb_encoder, "__len__")
    o, m = cl.pairs(data, 4)
    again = [cl.answers(a, data, s, o, m, torch.device("cpu")) for _ in range(2)]
    assert torch.equal(*again)  # same pictures, same answer
    assert not torch.equal(again[0], cl.answers(a, data, s, o, m, torch.device("cpu"), draw=1))
