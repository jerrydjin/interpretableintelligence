"""Model adapters. ``fake`` is the scoring acceptance test; ``vjepa2`` is V-JEPA 2.

``hf:<model>`` is the generic Hugging Face vision adapter (see ``adapters/hf.py``).
``lerobot:<policy>`` is any LeRobot diffusion or ACT policy on its own episodes (see ``adapters/lerobot.py``).
``groot:<checkpoint>`` is NVIDIA GR00T N1.7 through LeRobot (see ``adapters/groot/adapter.py``).
"""

from interpretableintelligence.adapters.base import Adapter, Clip, Grid, Window
from interpretableintelligence.adapters.fake import FakeAdapter

ADAPTERS: dict[str, type] = {"fake": FakeAdapter}


def get_adapter(name: str) -> type:
    if name.startswith("hf:"):
        from interpretableintelligence.adapters.hf import adapter_class

        return adapter_class(name)
    if name.startswith("lerobot:"):
        from interpretableintelligence.adapters.lerobot import adapter_class as lerobot_class

        return lerobot_class(name)
    if name.startswith("groot:"):
        from interpretableintelligence.adapters.groot.adapter import adapter_class as groot_class

        return groot_class(name)
    if name == "vjepa2" and name not in ADAPTERS:
        from interpretableintelligence.adapters.vjepa2 import VJEPA2Adapter

        ADAPTERS[name] = VJEPA2Adapter
    try:
        return ADAPTERS[name]
    except KeyError as exc:
        known = ", ".join(sorted(set(ADAPTERS) | {"vjepa2", "hf:<model>", "groot:<checkpoint>", "lerobot:<policy>"}))
        raise ValueError(f"unknown adapter {name!r}. Known adapters: {known}.") from exc


__all__ = ["Adapter", "Clip", "FakeAdapter", "Grid", "Window", "get_adapter"]
