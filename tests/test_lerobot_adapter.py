"""The lerobot adapter on tiny random-weight LeRobot policies (diffusion and ACT), saved locally.

Skipped without LeRobot 0.7 (it is not in the default install). Episodes come from an in-memory source,
so no dataset is downloaded; ``fetch_episodes`` and the real Push-T run are checked on a machine with
Hugging Face access.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("lerobot")
pytest.importorskip("diffusers")

from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402

from interpretableintelligence.adapters import get_adapter  # noqa: E402
from interpretableintelligence.adapters.base import Clip  # noqa: E402
from interpretableintelligence.adapters.lerobot import (  # noqa: E402
    LeRobotAdapter,
    WINDOWS_PER_EPISODE,
    UnsupportedPolicy,
    default_layer,
    make_spec,
    parse_spec,
)

SIDE = 64


def _features():
    inputs = {
        "observation.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, SIDE, SIDE)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
    }
    return inputs, {"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))}


def _stats():
    one = {"mean": torch.zeros(2), "std": torch.ones(2), "min": -torch.ones(2), "max": torch.ones(2)}
    image = {"mean": torch.full((3, 1, 1), 0.5), "std": torch.full((3, 1, 1), 0.25),
             "min": torch.zeros((3, 1, 1)), "max": torch.ones((3, 1, 1))}
    return {"observation.state": one, "action": one, "observation.image": image}


def _save(policy, root: Path) -> str:
    pre, post = make_pre_post_processors(policy.config, dataset_stats=_stats())
    policy.save_pretrained(root)
    pre.save_pretrained(root)
    post.save_pretrained(root)
    return str(root)


@pytest.fixture(scope="module")
def diffusion_dir(tmp_path_factory) -> str:
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

    inputs, outputs = _features()
    config = DiffusionConfig(input_features=inputs, output_features=outputs, pretrained_backbone_weights=None,
                             crop_shape=(56, 56), down_dims=(32, 64, 128), diffusion_step_embed_dim=32,
                             n_action_steps=4, horizon=8, device="cpu")
    torch.manual_seed(0)
    return _save(DiffusionPolicy(config), tmp_path_factory.mktemp("diffusion"))


@pytest.fixture(scope="module")
def act_dir(tmp_path_factory) -> str:
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    inputs, outputs = _features()
    config = ACTConfig(input_features=inputs, output_features=outputs, pretrained_backbone_weights=None, dim_model=32,
                       n_heads=2, dim_feedforward=64, n_encoder_layers=1, n_decoder_layers=1, chunk_size=6,
                       n_action_steps=6, use_vae=False, device="cpu")
    torch.manual_seed(0)
    return _save(ACTPolicy(config), tmp_path_factory.mktemp("act"))


class FakeEpisodes:
    """A moving bright square and a state that follows it: enough for the policy to run on."""

    def observation(self, bundle, clip, frame):
        steps = bundle.delta_indices or [0]
        images, states = [], []
        for delta in steps:
            t = max(0, frame + delta)
            image = torch.zeros(3, SIDE, SIDE)
            x = (t * 3) % (SIDE - 8)
            image[:, 10:18, x : x + 8] = 1.0
            images.append(image)
            states.append(torch.tensor([x / SIDE, 0.3]))
        image = torch.stack(images) if bundle.n_obs > 1 else images[0]
        state = torch.stack(states) if bundle.n_obs > 1 else states[0]
        return {"observation.image": image.unsqueeze(0), "observation.state": state.unsqueeze(0)}


def _clip(name: str = "ep0", n: int = 12) -> Clip:
    return Clip(clip_id=name, path=Path(f"{name}.mp4"), frames=np.zeros((n, 8, 8, 3), np.uint8), fps=10.0, sha256="ab" * 32)


def _adapter(policy_dir: str, layer: int) -> LeRobotAdapter:
    adapter = LeRobotAdapter(policy_dir, layer, source=FakeEpisodes())
    adapter.load()
    return adapter


def test_spec_round_trip() -> None:
    assert parse_spec(make_spec("lerobot/diffusion_pusht")) == ("lerobot/diffusion_pusht", None)
    assert parse_spec("lerobot:x/y#model.backbone") == ("x/y", "model.backbone")
    assert get_adapter("lerobot:x/y").__name__ == "LeRobotAdapter"


@pytest.mark.parametrize("which", ["diffusion_dir", "act_dir"])
def test_capture_edit_and_controls(which, request) -> None:
    policy_dir = request.getfixturevalue(which)
    layer = default_layer(make_spec(policy_dir))
    adapter = _adapter(policy_dir, layer)
    grid = adapter.grid()
    assert grid.t == 1 and min(grid.h, grid.w) >= 2
    clip = _clip()
    windows = adapter.windows(clip)
    last = 12 - adapter.bundle.chunk
    assert [w.start_frame for w in windows] == np.rint(np.linspace(0, last, WINDOWS_PER_EPISODE)).astype(int).tolist()
    assert all(len(w.frames) == adapter.bundle.chunk for w in windows)
    window = windows[1]
    raw = adapter.raw_activations(clip, window)
    assert raw.shape == (1, grid.h, grid.w, adapter.d_model)
    # Same noise: the clean run is reproducible and an identity edit changes nothing.
    pred, target = adapter.predict_masked(clip, window, edit=lambda acts: acts)
    assert pred.shape == target.shape == (grid.h * grid.w, adapter.bundle.chunk * adapter.bundle.action_dim)
    assert torch.allclose(pred, target, atol=1e-5)
    # Zeroing the layer moves the actions.
    zeroed, _ = adapter.predict_masked(clip, window, edit=torch.zeros_like)
    assert float((zeroed - target).abs().max()) > 1e-4
    # Batched controls agree with one-at-a-time edits.
    edits = [lambda acts: acts, torch.zeros_like, lambda acts: acts * 0.5]
    many = adapter.predict_masked_many(clip, window, edits)
    for edit, row in zip(edits, many, strict=True):
        single, _ = adapter.predict_masked(clip, window, edit=edit)
        assert torch.allclose(row, single, atol=1e-4)
    # Hooks: capture sees the raw map; the baseline is one row per cell.
    with adapter.hook(layer, mode="capture") as handle:
        adapter.encode(clip, window)
    assert torch.equal(handle.captured[0], raw)
    assert adapter.visible_mean_baseline(clip, window).shape == target.shape
    # Gradients reach the features (output_sensitivity, the default attribution).
    acts = raw.clone().requires_grad_(True)
    pred, _ = adapter.predict_masked(clip, window, edit=lambda _x: acts)
    pred.sum().backward()
    assert acts.grad is not None and float(acts.grad.abs().sum()) > 0


def test_random_init_has_its_own_sha(diffusion_dir) -> None:
    trained = _adapter(diffusion_dir, 5)
    random = LeRobotAdapter(diffusion_dir, 5, source=FakeEpisodes())
    random.load(random_init=True)
    assert trained.model_sha() != random.model_sha()
    assert random.random_init


def test_a_missing_layer_or_policy_says_what_exists(diffusion_dir) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        _adapter(diffusion_dir, 40)
    with pytest.raises(ValueError, match="no module"):
        LeRobotAdapter(diffusion_dir, 0, module="diffusion.nope", source=FakeEpisodes()).load()


def test_unsupported_policy_type_is_a_clear_error(tmp_path, monkeypatch) -> None:
    from lerobot.configs.policies import PreTrainedConfig

    class Fake:
        type = "pi0"

    monkeypatch.setattr(PreTrainedConfig, "from_pretrained", classmethod(lambda cls, *_a, **_k: Fake()))
    with pytest.raises(UnsupportedPolicy, match="diffusion"):
        LeRobotAdapter("someone/pi0", 0, source=FakeEpisodes()).load()


def _tiny_dataset(root: Path, episodes: int = 20) -> str:
    """A local LeRobot dataset: a bright square that moves along the top of a 64 px frame.

    Episodes run 6 to 15 frames, uneven like real datasets (Push-T's run 49 to 205), so every clip must still
    give the same windows."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    features = {
        "observation.image": {"dtype": "image", "shape": (SIDE, SIDE, 3), "names": ["height", "width", "channel"]},
        "observation.state": {"dtype": "float32", "shape": (2,), "names": None},
        "action": {"dtype": "float32", "shape": (2,), "names": None},
    }
    ds = LeRobotDataset.create(repo_id="local/tiny", fps=10, features=features, root=root, use_videos=False)
    for episode in range(episodes):
        for t in range(6 + episode % 10):
            image = np.zeros((SIDE, SIDE, 3), np.uint8)
            x = (t * 3 + episode) % (SIDE - 8)
            image[10:18, x : x + 8] = 255
            state = np.array([x / SIDE, 0.3], np.float32)
            ds.add_frame({"observation.image": image, "observation.state": state, "action": state, "task": "push"})
        ds.save_episode()
    ds.finalize()
    return "local/tiny"


def test_episodes_to_a_scored_run(diffusion_dir, tmp_path, monkeypatch) -> None:
    """get-clips --dataset writes episodes, and `ii run lerobot` takes them to a valid, scored run folder."""
    pytest.importorskip("datasets")
    from interpretableintelligence import pipeline
    from interpretableintelligence.adapters.lerobot import fetch_episodes
    from interpretableintelligence.pipeline import execute_pipeline

    assert pipeline.concept_labelling(make_spec(diffusion_dir)) == "dense"
    monkeypatch.setattr(pipeline, "concept_labelling", lambda *_a, **_k: None)  # CLIP labels need a download
    from interpretableintelligence.validate import validate_run

    root = tmp_path / "dataset"
    repo = _tiny_dataset(root)
    clips = tmp_path / "clips"
    entries = fetch_episodes(repo, clips, n=20, root=str(root), say=lambda _line: None)
    assert len(entries) == 20 and sorted({e["n_frames"] for e in entries}) == list(range(6, 16))
    assert len(list(clips.glob("*.mp4"))) == 20
    spec = make_spec(diffusion_dir)
    out = tmp_path / "run"
    execute_pipeline(adapter_name=spec, clips_dir=clips, out_dir=out, layer=default_layer(spec), prefilter=2,
                     sae_features=64, serve=False, use_cache=False, log=lambda _line: None)
    assert validate_run(out) == []
    scoreboard = json.loads((out / "scoreboard.json").read_text())
    assert scoreboard["features"], "the scorer wrote no features"
