"""``ii action-circuit`` on the tiny stand-ins: the planted pathway is found, a spread-out one is not."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from interpretableintelligence.worldmodel import action_circuit as ac


def _run(mode, tmp_path):
    # The settings of the recorded positive control (`ii action-circuit --tiny planted`); a few minutes on CPU.
    pred, data, upred, udata = ac.tiny_setup(mode)
    return ac.run_action_circuit(pred, data, upred, udata, tmp_path / mode, width=1024, k_tc=8, tc_steps=1500,
                                 max_tokens=40000, n_rand=50, batch=64, log=lambda *a: None)


def test_forward_matches_module():
    pred, data, _, _ = ac.tiny_setup("planted", n_episodes=2, steps=2)
    x = data.feats_clean[:3]
    out, rec = ac.forward(pred, x, record=True)
    assert torch.allclose(out, pred(x))
    assert len(rec["o"]) == len(pred.transformer.layers)


def test_empty_patch_changes_nothing():
    pred, data, _, _ = ac.tiny_setup("planted", n_episodes=4, steps=2)
    eff = ac.patch_effects(pred, [ac.Transcoder(40, 40, 16, 2) for _ in range(3)], data, [[]], batch=4, device="cpu")
    assert np.all(eff[0, :, 0] == 0)


@pytest.mark.slow
def test_planted_pathway_is_found(tmp_path):
    res = _run("planted", tmp_path)
    assert res["verdict"] == "yes", res["why"]
    assert all(p["node"].startswith("L0.f") for p in res["trained"]["picks"][0][:5])
    saved = json.loads((tmp_path / "planted" / "action_circuit.json").read_text())
    assert saved["schema"] == ac.SCHEMA


@pytest.mark.slow
def test_diffuse_pathway_is_not_a_circuit(tmp_path):
    res = _run("diffuse", tmp_path)
    assert res["verdict"] != "yes"
    assert res["trained"]["top"]["recovery"] < 0.6
