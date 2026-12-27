"""Neural Character Engine: brings any rigged character to life."""

from .character import Character, load
from .motion import Motion

__all__ = ["Character", "Motion", "load"]
__version__ = "0.1.0"
