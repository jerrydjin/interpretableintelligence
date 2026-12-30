"""``ii get-clips``: cut per-episode mp4 clips out of one concatenated LeRobot video, offline."""

from __future__ import annotations

import json

import av
import huggingface_hub
import numpy as np
from typer.testing import CliRunner

from interpretableintelligence import sample_clips
from interpretableintelligence.cli import app
from interpretableintelligence.clips import list_clip_meta


def _write_source(path, seconds: int, fps: int = 15) -> None:
    with av.open(str(path), "w") as dst:
        stream = dst.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(seconds * fps):
            image = np.full((48, 64, 3), (i * 3) % 255, dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                dst.mux(packet)
        for packet in stream.encode():
            dst.mux(packet)


def _fake_dataset(monkeypatch, tmp_path):
    source = tmp_path / "source.mp4"
    _write_source(source, seconds=12)
    episodes = [
        {"episode": i, "task": f"task {i}", "file": (0, 0), "start": 3.0 * i, "end": 3.0 * (i + 1)}
        for i in range(4)
    ]
    monkeypatch.setattr(sample_clips, "_episodes", lambda: episodes)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: str(source))


def test_fetch_cuts_one_clip_per_episode(monkeypatch, tmp_path):
    _fake_dataset(monkeypatch, tmp_path)
    out = tmp_path / "clips"
    entries = sample_clips.fetch_droid_clips(out, n=3, seconds=2.0, say=lambda _: None)

    assert [e["episode"] for e in entries] == [0, 2, 3]  # spread over the dataset
    assert all(e["frames"] == 30 for e in entries)
    index = json.loads((out / "clips.json").read_text())
    assert index["source"] == sample_clips.DATASET and index["license"] == "MIT"
    meta = list_clip_meta(out)
    assert [m["clip_id"] for m in meta] == ["droid-000", "droid-002", "droid-003"]
    assert all(m["n_frames"] == 30 and m["fps"] == 15 for m in meta)
    assert sample_clips.clips_ready(out, 3)


def test_short_episode_keeps_whole_episode(monkeypatch, tmp_path):
    _fake_dataset(monkeypatch, tmp_path)
    entries = sample_clips.fetch_droid_clips(tmp_path / "c", n=1, seconds=10.0, say=lambda _: None)
    assert entries[0]["frames"] == 45


def test_cli_get_clips_points_at_next_step(monkeypatch, tmp_path):
    _fake_dataset(monkeypatch, tmp_path)
    out = tmp_path / "droid"
    result = CliRunner().invoke(app, ["get-clips", "--out", str(out), "--n", "2", "--seconds", "1"])
    assert result.exit_code == 0, result.output
    assert "wrote 2 clips" in result.output
    assert f"--clips {out}" in result.output
    # A second call reuses what is there.
    again = CliRunner().invoke(app, ["get-clips", "--out", str(out), "--n", "2", "--seconds", "1"])
    assert again.exit_code == 0 and "Downloading" not in again.output


def test_too_many_clips_is_a_clear_error(monkeypatch, tmp_path):
    _fake_dataset(monkeypatch, tmp_path)
    result = CliRunner().invoke(app, ["get-clips", "--out", str(tmp_path / "x"), "--n", "9"])
    assert result.exit_code == 1
    assert "between 1 and 4" in result.output


def test_new_episodes_leave_out_droid_100(monkeypatch, tmp_path):
    """The full dataset's tables are read as they are laid out, and an episode droid_100 has is not taken again."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    _write_source(tmp_path / "source.mp4", seconds=12)
    cam = f"videos/{sample_clips.FULL_CAMERA}"
    pq.write_table(pa.table({
        "episode_index": [500, 501, 502, 503], "tasks": [["a"], ["b"], [], ["d"]], "data/chunk_index": [0] * 4, "data/file_index": [7] * 4,
        f"{cam}/chunk_index": [0] * 4, f"{cam}/file_index": [2] * 4,
        f"{cam}/from_timestamp": [0.0, 3.0, 6.0, 9.0], f"{cam}/to_timestamp": [3.0, 6.0, 9.0, 12.0], "unused": [1] * 4,
    }), tmp_path / "meta.parquet")
    ids = np.repeat([500, 501, 502, 503], 45)
    pose = np.stack([np.linspace(e, e + 0.5, 45)[:, None] * np.ones(6) for e in range(4)]).reshape(-1, 6).astype(np.float32)
    pq.write_table(pa.table({
        "episode_index": ids, "timestamp": np.tile(np.arange(45) / 15.0, 4), "observation.state.cartesian_position": pose.tolist(),
        "observation.state.gripper_position": [[0.25]] * len(ids),
    }), tmp_path / "data.parquet")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda repo, name, **k: str(tmp_path / ("source.mp4" if name.endswith(".mp4") else "data.parquet")))

    class Fs:
        def glob(self, pattern):
            return [tmp_path / "meta.parquet"]

        def open(self, path):
            return open(path, "rb")

    monkeypatch.setattr(huggingface_hub, "HfFileSystem", Fs)
    known = np.concatenate([pose[45:90], np.zeros((45, 1), dtype=np.float32)], axis=1)  # episode 501, trimmed or not
    monkeypatch.setattr(sample_clips, "_episode_states", lambda: {0: (None, known[10:])})

    out = tmp_path / "c"
    said = []
    entries = sample_clips.fetch_droid_clips(out, n=3, seconds=1.0, say=said.append, with_states=True, new_episodes=True)
    assert [e["episode"] for e in entries] == [500, 502, 503] and any("1 left out" in s for s in said)
    states = np.load(out / entries[1]["states"])
    assert states.shape == (15, 7) and np.allclose(states[0, :6], pose[2 * 45 + 15]) and states[0, 6] == 0.25
    assert json.loads((out / "clips.json").read_text())["source"] == "lerobot/droid_1.0.1"
    again = CliRunner().invoke(app, ["get-clips", "--out", str(out), "--n", "3", "--with-states"])
    assert again.exit_code == 1 and "choose another --out" in again.output
