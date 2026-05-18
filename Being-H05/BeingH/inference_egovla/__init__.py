"""EgoVLA-compatible inference adapters for Being-H0.5."""

__all__ = ["EgoVLACompatibleBeingHPolicy"]


def __getattr__(name):
    if name == "EgoVLACompatibleBeingHPolicy":
        from .egovla_policy import EgoVLACompatibleBeingHPolicy

        return EgoVLACompatibleBeingHPolicy
    raise AttributeError(name)
