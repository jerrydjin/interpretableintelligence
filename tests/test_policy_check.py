"""``ii check-policy``: planted policies with known habits, and the LeRobot path on a tiny random two-camera policy."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from interpretableintelligence import policy_check as pc
from interpretableintelligence.cli import app

pytest.importorskip("PIL")

KINDS = {"observation.images.main": "image", "observation.images.wrist": "image", "observation.state": "state", "instruction": "text"}
SIDE = 24


class Planted:
    """Actions are a weighted sum of what each input says. A camera "says" how bright its top-left corner is."""

    def __init__(self, **weights: float) -> None:
        self.weights, self.kinds, self.noise = weights, dict(KINDS), 0.0

    def act(self, inputs, seeds):
        rows = []
        for x, seed in zip(inputs, seeds, strict=True):
            w = self.weights
            value = w.get("main", 0) * x["observation.images.main"][0, :, :4, :4].mean()
            value = value + w.get("wrist", 0) * x["observation.images.wrist"][0, :, :4, :4].mean()
            value = value + w.get("state", 0) * x["observation.state"][0, 0]
            value = value + w.get("text", 0) * (len(x["instruction"][0]) % 7) / 7
            start = self.noise * torch.randn(1, generator=torch.Generator().manual_seed(seed))
            rows.append((value + start).expand(3, 2))
        return torch.stack(rows)

    def normalised(self, inputs):
        return {"observation.state": inputs["observation.state"]}


def _states(policy: Planted, *, tasks: int = 4, episodes: int = 10) -> list[pc.State]:
    rng = np.random.default_rng(0)
    out = []
    for e in range(episodes):
        for f in range(2):
            inputs = {k: torch.zeros(1, 3, SIDE, SIDE) for k in list(KINDS)[:2]}
            for image in inputs.values():
                image[:, :, :4, :4] = float(rng.uniform())
            inputs["observation.state"] = torch.tensor(rng.uniform(size=(1, 2)), dtype=torch.float32)
            inputs["instruction"] = ["go " + "x" * (e % tasks)]
            clean = policy.act([inputs], [0])[0]
            out.append(pc.State(episode=e, frame=f, inputs=inputs, actions=clean.clone(), valid=torch.ones(3, dtype=torch.bool)))
    return out


def _run(policy, states, tmp_path, **kw):
    return pc.run(policy, states, tmp_path, n_boot=200, say=lambda _: None, **kw)


@pytest.mark.parametrize("ignored", ["main", "wrist", "state", "text"])
def test_names_the_one_input_a_policy_ignores(tmp_path, ignored) -> None:
    policy = Planted(**{k: 1.0 for k in ("main", "wrist", "state", "text") if k != ignored})
    result = _run(policy, _states(policy), tmp_path)
    got = [r["input"] for r in result["inputs"] if r["verdict"] == "ignored"]
    assert got == [{"main": "observation.images.main", "wrist": "observation.images.wrist", "state": "observation.state",
                    "text": "instruction"}[ignored]]


def test_sampling_noise_is_not_mistaken_for_an_input(tmp_path) -> None:
    policy = Planted(state=1.0)
    states = _states(policy)
    policy.noise = 5.0
    result = _run(policy, states, tmp_path)
    assert {r["input"] for r in result["inputs"] if r["verdict"] == "used"} == {"observation.state"}


def test_one_instruction_cannot_be_tested(tmp_path) -> None:
    policy = Planted(state=1.0, text=1.0)
    result = _run(policy, _states(policy, tasks=1), tmp_path)
    assert next(r for r in result["inputs"] if r["input"] == "instruction")["verdict"] == "not_testable"
    assert "Only one here" in (tmp_path / "index.html").read_text()


def test_blanking_an_input_is_noticed(tmp_path) -> None:
    policy = Planted(main=1.0, state=1.0)
    states = _states(policy)
    headline = pc.headline(_run(pc.Ignoring(policy, ["observation.state"]), states, tmp_path))
    assert headline.startswith("It leans most on the main camera.") and "the arm state" in headline.split("ignores")[1]
    with pytest.raises(ValueError, match="no input nope"):
        pc.Ignoring(policy, ["nope"])


def _row(name: str, kind: str, value: float, hi: float) -> dict:
    return {"input": name, "kind": kind, "verdict": "used", "share": {"value": value, "lo": value - 0.05, "hi": hi}}


def test_headline_does_not_pick_between_inputs_that_tie() -> None:
    cameras = [_row("observation.images.image", "image", 0.55, 0.61), _row("observation.images.image2", "image", 0.54, 0.62)]
    state = _row("observation.state", "state", 0.35, 0.44)
    assert pc.headline({"inputs": [*cameras, state]}) == "It leans about equally on camera 1 and camera 2."
    assert pc.headline({"inputs": [cameras[0], state]}) == "It leans most on the camera."


def test_picture_finds_the_square_that_matters(tmp_path) -> None:
    policy = Planted(main=1.0)
    result = _run(policy, _states(policy), tmp_path)
    main, wrist = result["pictures"]
    assert all(int(np.argmax(f["heat"])) == 0 for f in main["frames"])
    assert main["top_moved"] > 3 * main["random_moved"]
    assert wrist["top_moved"] == 0


def test_setup_problems(tmp_path) -> None:
    policy = Planted(state=1.0)
    states = _states(policy)
    good = _run(policy, states, tmp_path / "good")
    assert all(c["ok"] for c in good["setup"])
    policy.weights = {"state": 50.0}  # actions far outside what was recorded
    for s in states:
        s.inputs["observation.state"] = s.inputs["observation.state"] + 100.0  # wrong units
    bad = _run(policy, states, tmp_path / "bad", setup=pc.Setup(missing=["observation.images.top"]))
    assert {c["check"] for c in bad["setup"] if not c["ok"]} == {"inputs", "normalisation", "action_range", "beats_average"}
    text = (tmp_path / "bad" / "index.html").read_text()
    assert "observation.images.top" in text and text.index("Fix first") < text.index("What moves its actions")


def test_needs_two_episodes(tmp_path) -> None:
    policy = Planted(state=1.0)
    with pytest.raises(ValueError, match="2 episodes"):
        _run(policy, _states(policy, episodes=1), tmp_path)


# ----------------------------------------------------------------------------- the LeRobot path


@pytest.fixture(scope="module")
def two_cameras(tmp_path_factory):
    """A tiny random ACT and diffusion policy, and a local dataset whose wrist camera has another name."""
    pytest.importorskip("lerobot")
    pytest.importorskip("diffusers")
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors

    root = tmp_path_factory.mktemp("two")
    side = 64
    image = {"dtype": "image", "shape": (side, side, 3), "names": ["height", "width", "channel"]}
    vector = {"dtype": "float32", "shape": (2,), "names": None}
    ds = LeRobotDataset.create(repo_id="local/two", fps=10, root=root / "ds", use_videos=False,
                               features={"observation.images.main": image, "observation.images.hand": image,
                                         "observation.state": vector, "action": vector})
    rng = np.random.default_rng(0)
    for _ in range(4):
        for _t in range(12):
            pics = rng.integers(0, 255, size=(2, side, side, 3), dtype=np.uint8)
            state = rng.uniform(-1, 1, size=2).astype(np.float32)
            ds.add_frame({"observation.images.main": pics[0], "observation.images.hand": pics[1], "observation.state": state,
                          "action": state, "task": "push"})
        ds.save_episode()
    if hasattr(ds, "finalize"):
        ds.finalize()

    visual = PolicyFeature(type=FeatureType.VISUAL, shape=(3, side, side))
    io = {"input_features": {"observation.images.main": visual, "observation.images.wrist": visual,
                             "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,))},
          "output_features": {"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
          "pretrained_backbone_weights": None, "device": "cpu"}
    pic = {"mean": torch.full((3, 1, 1), 0.5), "std": torch.full((3, 1, 1), 0.3), "min": torch.zeros(3, 1, 1), "max": torch.ones(3, 1, 1)}
    vec = {"mean": torch.zeros(2), "std": torch.ones(2), "min": -torch.ones(2), "max": torch.ones(2)}
    stats = {"observation.images.main": pic, "observation.images.wrist": pic, "observation.state": vec, "action": vec}
    configs = {
        "act": (ACTPolicy, ACTConfig(**io, dim_model=32, n_heads=2, dim_feedforward=64, n_encoder_layers=1, n_decoder_layers=1,
                                     chunk_size=4, n_action_steps=4, use_vae=False)),
        "diffusion": (DiffusionPolicy, DiffusionConfig(**io, crop_shape=(56, 56), down_dims=(32, 64), diffusion_step_embed_dim=32,
                                                       n_action_steps=4, horizon=8)),
    }
    for name, (cls, config) in configs.items():
        torch.manual_seed(0)
        policy = cls(config)
        for part in (policy, *make_pre_post_processors(config, dataset_stats=stats)):
            part.save_pretrained(root / name)
    return root


@pytest.mark.parametrize("kind", ["act", "diffusion"])
def test_cli_on_a_two_camera_policy(two_cameras, tmp_path, kind) -> None:
    args = ["check-policy", str(two_cameras / kind), "--dataset", "local/two", "--root", str(two_cameras / "ds"), "--out", str(tmp_path),
            "--episodes", "4", "--rename", "observation.images.hand=observation.images.wrist", "--blank", "observation.images.hand"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    data = json.loads((tmp_path / "check_policy.json").read_text())
    rows = {r["input"]: r for r in data["inputs"]}
    assert set(rows) == {"observation.images.main", "observation.images.hand", "observation.state"}
    assert rows["observation.images.hand"]["share"]["value"] < 1e-3 and rows["observation.images.hand"]["verdict"] == "ignored"
    assert rows["observation.state"]["moved"] > 0
    assert data["setup"][0]["ok"]


def test_batches_do_not_change_the_answer(two_cameras) -> None:
    from interpretableintelligence.adapters.lerobot_check import LeRobotPolicy, load_states

    policy = LeRobotPolicy(str(two_cameras / "diffusion"), torch.device("cpu"), rename={"observation.images.hand": "observation.images.wrist"})
    states, setup = load_states(policy, "local/two", root=str(two_cameras / "ds"), episodes=2)
    assert not setup.missing
    inputs = [s.inputs for s in states]
    together = policy.act(inputs, list(range(len(inputs))))
    alone = torch.cat([policy.act([x], [i]) for i, x in enumerate(inputs)])
    assert torch.allclose(together, alone, atol=1e-4)
    assert not torch.allclose(policy.act(inputs[:1], [0]), policy.act(inputs[:1], [1]), atol=1e-3)


def test_a_camera_nothing_feeds_is_reported(two_cameras) -> None:
    from interpretableintelligence.adapters.lerobot_check import LeRobotPolicy

    policy = LeRobotPolicy(str(two_cameras / "act"), torch.device("cpu"))
    assert policy.match(["observation.images.main", "observation.images.hand", "observation.state"], tasks=True) == ["observation.images.wrist"]


def test_an_episode_in_a_file_not_downloaded_yet(two_cameras, monkeypatch) -> None:
    from lerobot.datasets import lerobot_dataset

    from interpretableintelligence.adapters.lerobot_check import LeRobotPolicy, load_states

    real, synced = lerobot_dataset.LeRobotDataset, []

    def flaky(*args, force_cache_sync=False, **kw):
        if not force_cache_sync:
            raise ValueError('Instruction "train" corresponds to no data!')
        synced.append(kw["episodes"])
        return real(*args, **kw)

    monkeypatch.setattr(lerobot_dataset, "LeRobotDataset", flaky)
    policy = LeRobotPolicy(str(two_cameras / "act"), torch.device("cpu"), rename={"observation.images.hand": "observation.images.wrist"})
    states, _ = load_states(policy, "local/two", root=str(two_cameras / "ds"), episodes=2)
    assert len(states) >= 2 and len(synced) == 2
