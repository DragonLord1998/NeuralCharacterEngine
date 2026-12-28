"""What the engine finds out about a character before it can move: how heavy each part is, from the volume of the skin, where it feels the floor,
how it stands. In a browser that takes seconds. So it can lie ready in a file beside the character, `alex.prepared.json` beside `alex.glb`:

    python -m nce prepare alex.glb

`nce.load` finds that file by itself. It is plain JSON and also holds what a page needs to show the character before the engine runs: the names
of its bones, their roles, and the first pose. The file says from which character and from which code it was made. If one of them is another one
now, the file is left aside and everything is worked out anew: that takes longer, but nothing goes wrong."""

import hashlib
import json
import pkgutil
from functools import lru_cache
from pathlib import Path

import numpy as np

FORMAT = 1  # counted up when the file gets another shape
MADE_BY = ("turns.py", "roles.py", "gltf.py", "character.py", "rig.py", "body.py")  # the numbers come out of these


def beside(path):
    """where the file for this character lies"""
    return Path(path).with_suffix(".prepared.json")


def sum_of(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(None)
def sum_of_code():
    """None if nobody can say whether a prepared file fits: only compiled files are there, without the sum that tools/freeze.mjs puts beside them"""
    try:
        return sum_of(b"".join(pkgutil.get_data(__package__, name).replace(b"\r\n", b"\n") for name in MADE_BY))
    except OSError:
        pass
    try:
        return pkgutil.get_data(__package__, "code.sum").decode()
    except OSError:
        return None


def prepare(character, to=None):
    """character: a .glb file. Writes what was found out beside it, or to another place, and says where"""
    from .character import load
    from .engine import Engine

    data = Path(character).read_bytes()
    c = load(data, prepared=False)
    e = Engine(c)
    e.place(0, 0, 0)
    b, plain = e.body, lambda x: np.asarray(x).tolist()
    d = dict(
        format=FORMAT,
        character=sum_of(data),
        code=sum_of_code(),
        bones=c.names,
        roles={k: int(j) for k, j in c.roles.items()},
        pose=np.round(e.matrices, 5).ravel().tolist(),
        stand=plain(e.rig.stand),
        base=plain(e.rig.base),
        weight=float(b.weight),
        doubt=float(b.doubt),
        parts=[[float(m), plain(at), plain(turning)] for m, at, turning in b.parts],
        touch=[plain(b.touch[k]) for k in range(len(b.parts))],
    )
    to = Path(to) if to else beside(character)
    to.write_text("{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in d.items()) + "\n}\n", encoding="utf-8")
    return to


def read(file, data, roles):
    """What a prepared file says, or None if it does not fit. file: its path or its content; data: the .glb; roles: those of the character"""
    try:
        if isinstance(file, (str, Path)) and not str(file).startswith("{"):
            file = Path(file).read_bytes()
        d = json.loads(file if isinstance(file, str) else bytes(file))
        fits = d["format"] == FORMAT and d["code"] == sum_of_code() and d["roles"] == roles and d["character"] == sum_of(data)
    except (OSError, ValueError, KeyError, TypeError):  # there is none, or it is broken
        return None
    return d if fits else None
