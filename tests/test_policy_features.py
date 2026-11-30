"""``ii policy-features`` on the tiny stand-ins: a planted pathway is a yes, an action that ignores the features a no."""

from __future__ import annotations

import json

import numpy as np
import torch

from interpretableintelligence import policy_features as pf


def test_empty_removal_is_the_policy():
    h = pf.tiny_setup("planted", n_episodes=4, per_episode=3)
    toks = h.tokens(np.arange(5))
    w = {"W_dec": torch.randn(16, toks.shape[-1]), "norm_scale": torch.ones(1)}
    assert torch.equal(pf.removal(w, torch.ones(5, toks.shape[1], 16), []), torch.zeros_like(toks))


def test_folds_split_episodes():
    episode = np.repeat(np.arange(10), 3)
    fold = pf.folds(episode)
    for e in range(10):
        assert len(set(fold[episode == e])) == 1
    assert 0 < fold.mean() < 1


def test_planted_is_yes_and_ignores_is_no(tmp_path):
    planted = pf.run(pf.tiny_setup("planted"), tmp_path / "p", pf.TINY_SETTINGS, log=lambda *a: None)
    assert planted["verdict"] == "yes", planted["why"]
    saved = json.loads((tmp_path / "p" / "policy_features.json").read_text())
    assert saved["verdict"] == "yes" and (tmp_path / "p" / "sae" / "weights.safetensors").exists()
    ignores = pf.run(pf.tiny_setup("ignores"), tmp_path / "i", pf.TINY_SETTINGS, log=lambda *a: None)
    assert ignores["verdict"] == "no", ignores["why"]
