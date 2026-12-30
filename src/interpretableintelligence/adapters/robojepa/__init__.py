"""RoboJEPA: Meta's action-conditioned robot world models at eight sizes on one frozen encoder (``ii gripper-scale``)."""

from interpretableintelligence.adapters.robojepa.model import RoboJepaModel, checkpoint_url, load_encoder, load_predictor

__all__ = ["RoboJepaModel", "checkpoint_url", "load_encoder", "load_predictor"]
