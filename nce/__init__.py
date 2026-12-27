"""Neural Character Engine: brings any rigged character to life."""

from .character import Character, load
from .motion import Motion

__all__ = ["Character", "Engine", "Motion", "load"]
__version__ = "0.2.0"


def __getattr__(name):  # the physics is only loaded when somebody needs it
    if name == "Engine":
        from .engine import Engine

        return Engine
    raise AttributeError(f"module 'nce' has no attribute {name!r}")
