"""Neural Character Engine: brings any rigged character to life."""

from pathlib import Path

from .character import Character, load
from .motion import Motion
from .prepared import prepare

__all__ = ["Character", "Engine", "Motion", "example", "load", "prepare"]
__version__ = "0.2.0"


def example(name="alex"):
    """where the file of an example character lies: "alex" (CC BY 4.0) or "sam" (CC0); who made them is in CREDITS.md beside them"""
    here = Path(__file__).resolve().parent
    for folder in (here / "examples", here.parent / "examples"):  # installed, and in a copy of the repo
        if (folder / f"{name}.glb").is_file():
            return str(folder / f"{name}.glb")
    raise FileNotFoundError(f"there is no example character {name!r}; there are 'alex' and 'sam'")


def __getattr__(name):  # the physics is only loaded when somebody needs it
    if name == "Engine":
        from .engine import Engine

        return Engine
    raise AttributeError(f"module 'nce' has no attribute {name!r}")
