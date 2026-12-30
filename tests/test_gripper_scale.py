"""``ii gripper-scale``: planted models that see or miss the gripper get the right verdict; the RoboJEPA adapter's plumbing."""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest
import torch
from test_action_effects import _clips_with_states
from typer.testing import CliRunner

from interpretableintelligence.adapters.robojepa import model as rj
from interpretableintelligence.adapters.vjepa2ac.model import ACWorldModel
from interpretableintelligence.cli import app
from interpretableintelligence.worldmodel import gripper_scale as gs
from interpretableintelligence.worldmodel.action_effects import Trajectory


def _trajectories(n: int = 12) -> list[Trajectory]:
    """The arm moves 12 cm along x, then stops while the gripper closes. The pose is written into the pixels' place."""
    out = []
    for i in range(n):
        states = np.zeros((12, 7), dtype=np.float32)
        states[:, 0] = 0.4 + 0.04 * np.minimum(np.arange(12), 5)
        states[8:, 6] = 1.0
        frames = np.full((12, 8, 8, 3), i, dtype=np.uint8)
        frames[:, 0, 0, 0] = np.arange(12)
        out.append(Trajectory(clip_id=f"c{i}", episode=i, task="", frames=frames, states=states))
    return out


class _PoseModel(ACWorldModel):
    """Latents hold the pose, so the prediction is known: pose plus ``gain`` times the command."""

    trajectories: list[Trajectory] = []
    encoded = 0

    def encode_frames(self, frames, prev=None):
        type(self).encoded += len(frames)
        z = torch.zeros(len(frames), 4, 16)
        for j, f in enumerate(frames):
            z[j, :, :7] = torch.from_numpy(self.trajectories[f[1, 1, 0]].states[f[0, 0, 0]])
        return z

    def energy(self, z, state, goal, actions, *, per_token=False):
        y = z.expand(len(actions), -1, -1).clone()
        y[..., :7] += torch.tensor(self.info["gain"]) * actions.unsqueeze(1)
        return (y - goal).abs().mean(dim=(-1, -2))


def _model(name: str, *, arm: float, grip: float, **info) -> _PoseModel:
    gain = torch.tensor([arm] * 6 + [grip])
    return _PoseModel(encoder=None, predictor=None, device=torch.device("cpu"), name=name, info={"gain": gain.tolist(), **info})


def _run(tmp_path, *models, **kw) -> dict:
    trajectories = _trajectories()
    _PoseModel.trajectories, _PoseModel.encoded = trajectories, 0
    return gs.run_gripper_scale(lambda: models[0], [lambda m=m: m for m in models], trajectories, tmp_path, step_s=0.8, fps=4.0,
                                n_boot=50, say=lambda _: None, **kw)


@pytest.mark.parametrize(
    ("small", "large", "want"),
    [((1, 0), (1, 1), "emerges"), ((1, 1), (1, 1), "all_see"), ((1, 0), (1, 0), "blind"), ((1, 0), (-1, 1), "broken")],
)
def test_planted_models_get_the_right_verdict(tmp_path, small, large, want):
    result = _run(tmp_path, _model("small", arm=small[0], grip=small[1]), _model("large", arm=large[0], grip=large[1]))
    assert result["verdict"] == want
    assert result["models"][0]["gripper"]["n"] == 12 and result["models"][0]["arm"]["n"] == 12


def test_untrained_control_takes_no_part_in_the_verdict(tmp_path):
    result = _run(tmp_path, _model("small", arm=1, grip=0), _model("large", arm=1, grip=1),
                  _model("untrained", arm=0, grip=0, random_predictor=True))
    assert result["verdict"] == "emerges" and len(result["models"]) == 3


def _records(right: list[bool], none: list[bool]) -> list[dict]:
    """Two events per episode, a closing and an opening."""
    return [{"kind": "gripper", "episode": i // 2, "closing": i % 2 == 0, "prefers_correct": a, "beats_none": b}
            for i, (a, b) in enumerate(zip(right, none, strict=True))]


YES, NO, HALF = [True] * 40, [False] * 40, [True, False] * 20


@pytest.mark.parametrize(
    ("small", "large", "arm", "control", "want"),
    [
        ((YES, NO), (YES, YES), 0.9, NO, "yes"),
        ((YES, YES), (YES, YES), 0.9, NO, "unclear"),  # no change with size
        ((YES, NO), (NO, YES), 0.9, NO, "unclear"),  # any gripper command beats none, right or wrong
        ((YES, NO), (HALF, HALF), 0.9, NO, "unclear"),  # always "close"
        ((YES, NO), (YES, YES), 0.4, NO, "broken"),
        ((YES, NO), (YES, YES), 0.9, YES, "broken"),
    ],
)
def test_notices_rule(small, large, arm, control, want):
    out = gs.notices(_records(*small), _records(*large), {"lo": arm}, [_records(YES, control)], n_boot=50, seed=0)
    assert out["answer"] == want


def test_notices_is_reported(tmp_path):
    result = _run(tmp_path, _model("small", arm=1, grip=0), _model("large", arm=1, grip=1))
    assert result["notices"]["answer"] == "insufficient_data"  # these clips only close


def test_latents_are_cached_and_checked(tmp_path):
    a, b = _model("small", arm=1, grip=0), _model("large", arm=1, grip=1)
    cache = tmp_path / "z.safetensors"
    first = _run(tmp_path / "a", a, b, latents_file=cache)
    assert _PoseModel.encoded > 0
    second = _run(tmp_path / "b", a, b, latents_file=cache)
    assert _PoseModel.encoded == 0
    assert first["records"] == second["records"]
    with pytest.raises(ValueError, match="other frames"):
        gs.read_latents(cache, "something else")


def test_cli_tiny(tmp_path):
    clips = _clips_with_states(tmp_path, n=3)
    out = tmp_path / "gs"
    result = CliRunner().invoke(app, ["gripper-scale", "--clips", str(clips), "--out", str(out), "--tiny", "--bootstrap", "20"])
    assert result.exit_code == 0, result.output
    data = json.loads((out / "gripper_scale.json").read_text())
    assert data["schema"] == "gripper-scale/v1" and data["models"][0]["gripper"]["n"] == 3


def test_cli_names_missing_checkpoints(tmp_path):
    clips = _clips_with_states(tmp_path, n=1)
    result = CliRunner().invoke(app, ["gripper-scale", "--clips", str(clips), "--out", str(tmp_path / "o"), "--models", "2b,22m@10",
                                      "--code-dir", str(tmp_path), "--weights", str(tmp_path)])
    assert result.exit_code == 1
    assert "cooldown_22m_10k.pth.tar, cooldown_2b_450k.pth.tar" in result.output


def test_checkpoint_names():
    assert rj.parse_checkpoint("2B") == ("2b", 450) and rj.parse_checkpoint("2b@50") == ("2b", 50)
    assert rj.checkpoint_url("22m", 150).endswith("/wm-22m/cooldown_22m_150k.pth.tar")
    for bad in ("3b", "2b@x"):
        with pytest.raises(ValueError):
            rj.parse_checkpoint(bad)


FAKE_PREDICTOR = '''
import torch
class P(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(dim))
    def forward(self, x, actions, states=None, view_map=None, embodiment_ids=None):
        assert x.shape[1:5] == (1, 1, 2, 3) and actions.shape[1:] == (1, 64) and states.shape[1:] == (1, 64)
        assert view_map.shape == (len(x), 1) and embodiment_ids.tolist() == [1] * len(x)
        return x + self.w * actions[:, :, 6].view(-1, 1, 1, 1, 1, 1), None, None, None
def vit_predictor(**kw):
    assert kw["attn_impl"] == "sdpa" and not kw["use_activation_checkpointing"] and "encoder_version" not in kw
    return P(kw["embed_dim"])
'''


def test_load_predictor_from_a_checkout(tmp_path):
    pkg = tmp_path / "code/app/robo_jepa/robo_jepa/models"
    pkg.mkdir(parents=True)
    (pkg / "predictor.py").write_text(FAKE_PREDICTOR)
    config = {"grid_height": 2, "grid_width": 3, "embed_dim": 8, "action_dim": 64, "embodiment_list": ["other", "franka"],
              "encoder_version": "v21", "attn_impl": "fmha"}
    weights = {"module.w": torch.arange(8.0)}
    torch.save({"predictor": weights}, tmp_path / "ok.pt")
    torch.save({"predictor": {}}, tmp_path / "bad.pt")
    before = set(sys.modules)
    m = rj.load_predictor("22m", 150, "cpu", code_dir=tmp_path / "code", checkpoint=tmp_path / "ok.pt", config=config)
    assert not {k for k in set(sys.modules) - before if k.split(".")[0] in ("app", "src")}
    assert m.grid == (2, 3) and m.tokens_per_frame == 6
    z, s, a = torch.randn(5, 6, 8), torch.rand(5, 7), torch.rand(5, 7)
    m.predict_batch = 2
    y = m.predict_next(z, s, a)
    assert torch.allclose(y, z + torch.arange(8.0) * a[:, 6].view(-1, 1, 1))
    cost = m.energy(z[0], s[0], z[1], a)
    assert torch.allclose(cost[0], (y[0] - z[1]).abs().mean())
    with pytest.raises(ValueError, match="does not fit"):
        rj.load_predictor("22m", 150, "cpu", code_dir=tmp_path / "code", checkpoint=tmp_path / "bad.pt", config=config)


def test_preprocess_resizes_the_whole_frame():
    x = rj.preprocess(np.zeros((2, 180, 320, 3), dtype=np.uint8))
    assert x.shape == (2, 3, 1, 240, 320)


@pytest.mark.parametrize("name", ["predictor", "model"])
def test_fetch_keeps_only_the_weights_it_needs(tmp_path, name):
    src = tmp_path / "meta.pth.tar"
    torch.save({name: {"w": torch.ones(2)}, "optimizer": {"m": torch.ones(1000)}}, src)
    dest = rj.fetch_weights(src.as_uri(), tmp_path / "w" / "small.pt", rj.PREDICTOR_KEYS, say=lambda _: None)
    assert list(torch.load(dest)) == [name]
    assert [p.name for p in dest.parent.iterdir()] == ["small.pt"]


def test_fetch_says_what_a_file_holds_when_the_weights_are_missing(tmp_path):
    src = tmp_path / "meta.pth.tar"
    torch.save({"optimizer": {"m": torch.ones(1)}}, src)
    with pytest.raises(ValueError, match="only optimizer"):
        rj.fetch_weights(src.as_uri(), tmp_path / "w" / "small.pt", rj.PREDICTOR_KEYS, say=lambda _: None)
    assert list((tmp_path / "w").iterdir()) == []
