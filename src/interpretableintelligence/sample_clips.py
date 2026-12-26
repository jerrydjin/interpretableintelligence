"""Real sample clips for a first run on a real model.

A newcomer who has finished ``ii try`` usually has no folder of video to hand. ``ii get-clips``
downloads one camera of ``lerobot/droid_100`` (MIT licence: 100 real robot episodes in real kitchens
and offices, one 175 MB file) and cuts a short clip from the middle of each episode, where the arm is
working. Each clip keeps its task instruction in ``clips.json``.

With ``with_states`` each clip also gets ``<clip>.states.npy``: the arm's 7-D pose for every frame of
the mp4 (``x y z`` in metres in the robot base frame, extrinsic ``xyz`` Euler angles, gripper 0 open
to 1 closed), read from the dataset's ``observation.state`` at the nearest timestamp. That is the
state V-JEPA 2-AC conditions on (``ii action-effects``).

``new_episodes`` takes the clips from the full DROID dataset instead (``lerobot/droid_1.0.1``, 95,658 episodes),
leaving out every episode that is also in ``droid_100``: fresh data for a rule fixed on the first hundred. It
downloads a few of the dataset's 500 MB video files, spread over the dataset, not all of it.

The dataset stores every episode of a camera back to back in one AV1 file, with each episode's start
and end time in ``meta/episodes``. Clips are re-encoded as H.264 mp4 so any browser plays them.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

DATASET = "lerobot/droid_100"
CAMERA = "observation.images.exterior_image_1_left"
LICENSE = "MIT"
DEFAULT_N = 100
DEFAULT_SECONDS = 4.0
FULL_DATASET = "lerobot/droid_1.0.1"
FULL_CAMERA = "observation.images.exterior_1_left"
FULL_LICENSE = "Apache-2.0"
FULL_VIDEO_FILES = 3  # 300 or so episodes each
SAME_POSE = 1e-4  # metres and radians: two recordings never agree to this in all six numbers mid-episode
INDEX = "clips.json"
STATES_SUFFIX = ".states.npy"


def _episode_rows(files, camera: str, extra: tuple[str, ...] = ()) -> list[dict]:
    """Where each episode's video sits, from the dataset's ``meta/episodes`` tables (paths or open files)."""
    import pyarrow.parquet as pq

    video = [f"videos/{camera}/{k}" for k in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")]
    rows = [r for f in files for r in pq.read_table(f, columns=["episode_index", "tasks", *video, *extra]).to_pylist()]
    return [
        {
            "episode": int(r["episode_index"]),
            "task": (r["tasks"] or [""])[0],
            "file": (int(r[video[0]]), int(r[video[1]])),
            "start": float(r[video[2]]),
            "end": float(r[video[3]]),
            **{k: r[k] for k in extra},
        }
        for r in rows
    ]


def _episodes() -> list[dict]:
    from huggingface_hub import hf_hub_download

    return _episode_rows([hf_hub_download(DATASET, "meta/episodes/chunk-000/file-000.parquet", repo_type="dataset")], CAMERA)


def _full_episodes() -> list[dict]:
    """The full dataset's episode list, read over the network: only the few columns needed of 700 MB of tables."""
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{FULL_DATASET}/meta/episodes/*/*.parquet"))
    return _episode_rows([fs.open(f) for f in files], FULL_CAMERA, ("data/chunk_index", "data/file_index"))


def _full_states(episodes: list[dict]) -> dict[int, tuple]:
    """``episode -> (timestamps, poses [N, 7])`` for ``episodes``, in the layout of ``_episode_states``."""
    import numpy as np
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    want = {e["episode"] for e in episodes}
    pose, grip = "observation.state.cartesian_position", "observation.state.gripper_position"
    out = {}
    for chunk, file in sorted({(int(e["data/chunk_index"]), int(e["data/file_index"])) for e in episodes}):
        path = hf_hub_download(FULL_DATASET, f"data/chunk-{chunk:03d}/file-{file:03d}.parquet", repo_type="dataset")
        table = pq.read_table(path, columns=["episode_index", "timestamp", pose, grip], filters=[("episode_index", "in", want)])
        ids = np.asarray(table.column("episode_index").to_numpy(), dtype=np.int64)
        times = np.asarray(table.column("timestamp").to_numpy(), dtype=np.float64)
        states = np.concatenate([np.asarray(table.column(c).to_pylist(), dtype=np.float32).reshape(len(ids), -1) for c in (pose, grip)], axis=1)
        for ep in np.unique(ids):
            rows = np.flatnonzero(ids == ep)
            order = rows[np.argsort(times[rows])]
            out[int(ep)] = (times[order], states[order])
    return out


def in_droid_100(states, known) -> bool:
    """Is this episode one of ``droid_100``'s? Its middle pose is looked up among all of that dataset's poses."""
    import numpy as np

    return bool(np.any(np.abs(known[:, :6] - states[len(states) // 2, :6]).max(axis=1) < SAME_POSE))


def _new_episodes(n: int, say: Callable[[str], None]) -> tuple[list[dict], dict[int, tuple]]:
    """``n`` episodes of the full dataset that ``droid_100`` does not have, from a few video files spread over it."""
    import numpy as np

    every = _full_episodes()
    files = sorted({e["file"] for e in every})
    k = min(FULL_VIDEO_FILES, len(files))
    chosen = {files[int((i + 0.5) * len(files) / k)] for i in range(k)}
    pool = [e for e in every if e["file"] in chosen]
    states = _full_states(pool)
    known = np.concatenate([s for _, s in _episode_states().values()])
    fresh = [e for e in pool if e["episode"] in states and not in_droid_100(states[e["episode"]][1], known)]
    say(f"     {len(pool)} episodes in {k} of {len(files)} video files; {len(pool) - len(fresh)} left out (in {DATASET}, or without poses)")
    return _spread(fresh, n, FULL_DATASET), states


def _spread(episodes: list[dict], n: int, source: str) -> list[dict]:
    """``n`` episodes spread over the list, so a small n still sees many scenes."""
    if not 1 <= n <= len(episodes):
        raise ValueError(f"{source} has {len(episodes)} episodes; pass --n between 1 and {len(episodes)}")
    return [episodes[round(i * (len(episodes) - 1) / max(n - 1, 1))] for i in range(n)] if n > 1 else episodes[:1]


def _episode_states() -> dict[int, tuple]:
    """``episode -> (timestamps [N], states [N, 7])`` from the dataset's frame table."""
    import numpy as np
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(DATASET, "data/chunk-000/file-000.parquet", repo_type="dataset")
    table = pq.read_table(path, columns=["episode_index", "timestamp", "observation.state"])
    episodes = np.asarray(table.column("episode_index").to_numpy(), dtype=np.int64)
    times = np.asarray(table.column("timestamp").to_numpy(), dtype=np.float64)
    states = np.asarray(table.column("observation.state").to_pylist(), dtype=np.float32)
    out = {}
    for ep in np.unique(episodes):
        rows = np.flatnonzero(episodes == ep)
        order = rows[np.argsort(times[rows])]
        out[int(ep)] = (times[order], states[order])
    return out


def states_at(times, states, query):
    """Rows of ``states`` at the timestamps nearest to each of ``query``."""
    import numpy as np

    times = np.asarray(times, dtype=np.float64)
    query = np.asarray(query, dtype=np.float64)
    right = np.clip(np.searchsorted(times, query), 1, len(times) - 1)
    left = right - 1
    pick = np.where(np.abs(times[left] - query) <= np.abs(times[right] - query), left, right)
    return np.asarray(states)[pick]


def clips_ready(out_dir: Path, n: int, with_states: bool = False) -> bool:
    """True when ``out_dir`` already holds the ``n`` clips its index lists (and their states)."""
    index = Path(out_dir) / INDEX
    try:
        entries = json.loads(index.read_text()).get("clips", [])
    except (OSError, ValueError, AttributeError):
        return False
    files = [e.get("file", "") for e in entries]
    if with_states:
        files += [e.get("states", "") for e in entries]
    return len(entries) == n and all(f and (Path(out_dir) / f).is_file() for f in files)


def _cut(src, out_path: Path, start: float, end: float, times: list | None = None) -> int:
    """Decode ``[start, end)`` seconds of ``src`` into an H.264 mp4. Returns frames written.

    ``times``, when given, collects each written frame's time in the source file.
    """
    import av

    stream = src.streams.video[0]
    rate = stream.average_rate
    src.seek(int(max(start - 1.0, 0.0) / stream.time_base), stream=stream, backward=True)
    written = 0
    with av.open(str(out_path), "w") as dst:
        video = dst.add_stream("libx264", rate=rate)
        video.width = stream.codec_context.width
        video.height = stream.codec_context.height
        video.pix_fmt = "yuv420p"
        video.time_base = 1 / rate
        video.options = {"crf": "20", "preset": "veryfast", "movflags": "+faststart"}
        for frame in src.decode(stream):
            t = float(frame.pts * stream.time_base)
            if t < start - 1e-3:
                continue
            if t >= end - 1e-3:
                break
            if times is not None:
                times.append(t)
            image = frame.reformat(format="yuv420p")
            image.pts = written
            image.time_base = 1 / rate
            for packet in video.encode(image):
                dst.mux(packet)
            written += 1
        for packet in video.encode():
            dst.mux(packet)
    return written


def fetch_droid_clips(
    out_dir: Path,
    n: int = DEFAULT_N,
    seconds: float = DEFAULT_SECONDS,
    say: Callable[[str], None] = print,
    with_states: bool = False,
    new_episodes: bool = False,
) -> list[dict]:
    """Write ``n`` mp4 clips of ``seconds`` each (one per episode) to ``out_dir``. Idempotent.

    ``with_states`` also writes each clip's per-frame arm pose; ``new_episodes`` takes episodes ``droid_100``
    does not have (module docstring).
    """
    import av
    import numpy as np
    from huggingface_hub import hf_hub_download

    out_dir = Path(out_dir)
    source, camera, licence, size = (
        (FULL_DATASET, FULL_CAMERA, FULL_LICENSE, "500 MB") if new_episodes else (DATASET, CAMERA, LICENSE, "175 MB")
    )
    if clips_ready(out_dir, n, with_states=with_states):
        index = json.loads((out_dir / INDEX).read_text())
        if index.get("source", source) != source:
            raise ValueError(f"{out_dir} holds clips from {index['source']}; choose another --out")
        return index["clips"]
    say(f"     Reading the episode list of {source} from huggingface.co. No account is needed: a warning")
    say("     about HF_TOKEN only concerns rate limits and can be ignored.")
    if new_episodes:
        picks, states_by_episode = _new_episodes(n, say)
    else:
        picks = _spread(_episodes(), n, DATASET)
        states_by_episode = _episode_states() if with_states else {}
    out_dir.mkdir(parents=True, exist_ok=True)

    videos: dict[tuple[int, int], object] = {}
    entries = []
    try:
        for i, ep in enumerate(picks):
            key = ep["file"]
            if key not in videos:
                say(f"     Downloading {source} (one camera, about {size}, cached after the first time)")
                path = hf_hub_download(
                    source, f"videos/{camera}/chunk-{key[0]:03d}/file-{key[1]:03d}.mp4", repo_type="dataset"
                )
                videos[key] = av.open(path)
            length = ep["end"] - ep["start"]
            span = min(seconds, length)
            start = ep["start"] + (length - span) / 2
            name = f"droid-{ep['episode']:03d}.mp4"
            times: list[float] = []
            frames = _cut(videos[key], out_dir / name, start, start + span, times)
            entry = {"clip_id": name[:-4], "file": name, "episode": ep["episode"], "task": ep["task"], "frames": frames}
            if with_states:
                if ep["episode"] not in states_by_episode:
                    raise RuntimeError(f"{source} has no state rows for episode {ep['episode']}")
                ep_times, ep_states = states_by_episode[ep["episode"]]
                rel = np.asarray(times) - ep["start"]
                entry["states"] = name[:-4] + STATES_SUFFIX
                np.save(out_dir / entry["states"], states_at(ep_times, ep_states, rel).astype(np.float32))
            entries.append(entry)
            if (i + 1) % 20 == 0 or i + 1 == len(picks):
                say(f"     Cut {i + 1}/{len(picks)} clips")
    finally:
        for src in videos.values():
            src.close()
    index = {"source": source, "camera": camera, "license": licence, "seconds": seconds, "clips": entries}
    if with_states:
        index["states"] = "observation.state per mp4 frame: x y z (m), extrinsic xyz Euler (rad), gripper 0-1"
    (out_dir / INDEX).write_text(json.dumps(index, indent=2) + "\n")
    return entries
