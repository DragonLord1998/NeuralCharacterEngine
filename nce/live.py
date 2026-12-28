"""What a page calls (js/start.js): one character on an empty floor. Plain text and bytes go in and out.

A page with a world of its own names another module with the same five functions; `startEngine` then calls that one."""

from . import Engine, Motion, load

ORDERS = ("play", "push", "take", "draw", "hold", "pull", "lead", "let_go", "walk", "look", "touch", "boxes", "place")
engine, time, given = None, 0.0, {}


def begin(files, options):
    """files: {"character": the .glb, "prepared": what `nce prepare` made of it, and movements by the names that `play` shall know}
    options: effort_every, and whatever a world wants to know"""
    global engine, time
    engine, time = Engine(load(files["character"], prepared=files.get("prepared")), effort_every=options.get("effort_every", 4)), 0.0
    for name in files.keys() - {"character", "prepared"}:
        give(name, files[name])


def give(name, data):
    """a file that comes later: a movement, which `play` then knows by this name. None: there is none"""
    if data is not None:
        given[name] = Motion.load(data)


def say(orders):
    """{"walk": [0, 2]}: the orders of docs/engine.md. An object holds the arguments by their names, true stands for none"""
    for name, value in orders.items():
        if name not in ORDERS:
            raise ValueError(f"nobody knows what {name!r} means; there are {', '.join(ORDERS)}")
        order = getattr(engine, name)
        if name == "play":
            value = dict(value) if isinstance(value, dict) else dict(motion=value)
            value["motion"] = given.get(value["motion"], value["motion"])
        order(**value) if isinstance(value, dict) else order() if value is True else order(value)


def step(dt):
    global time
    engine.step(dt)
    time += dt


def news():
    """-> [(head, bytes or None), ...] since the last time. What has t = "moment" becomes `onmoment` of the page"""
    e = engine
    head = dict(t="moment", time=round(time, 4), state=e.state, events=e.events, breath=round(float(e.breath), 4))
    head |= dict(place=[round(float(v), 4) for v in e.place_and_heading], effort={k: round(float(v), 3) for k, v in e.effort.items()})
    return [(head, e.matrices.astype("<f4").tobytes())]
