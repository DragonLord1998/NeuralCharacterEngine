"""The engine: a character that stands, moves, is pushed, catches itself, falls, gets up, walks, and looks at things.

    engine = Engine(nce.load(nce.example("alex")))
    engine.play("wave")
    engine.push("chest", force=[0, 0, 300])
    engine.step(1 / 60)
    engine.turns, engine.places

Metres, seconds, newtons and radians of the room go in and come out. Inside, everybody is 1.65 m tall and weighs 60 kg, see rig.py."""

from pathlib import Path

import numpy as np

from . import moves
from .body import BONES, PARTS, Body, Work
from .limbs import Fade
from .living import FALL, LIFT, Living
from .many import Skin, joints
from .motion import Motion, matrices, rows
from .rig import HIPS, LEGS, Rig, placed
from .rise import Routes, Up
from .soul import Soul, freedom, marks
from .turns import heading, length, level, unit, wrap
from .walk import Walk

FADE = 0.8  # seconds from one movement into the next
EARLY, GENTLE = 0.45, 0.25  # seconds before a hand is at the face that the head begins to come to rest, and how gently
AWAY, ROUND = 0.25, 0.6  # metres, radians: a movement that ends further from its beginning than this has taken the character somewhere else
SLOWEST, FASTEST = 0.25, 3.0  # times the usual speed of a movement
STANDING = {"idle": None, "stand": None, None: None}


class Playing:
    """a movement as this character does it: its feet neither above nor in the floor, whatever the length of its legs"""

    def __init__(self, rig, motion):
        self.rig, self.motion, self.t, self.leaving = rig, motion, 0.0, False
        self.speed, self.again = 1.0, False  # times its own speed; does it begin anew when it is over?
        self.stay = motion.parts.get("loop")  # pictures between which it goes round until it is asked for something else
        feet = np.flatnonzero(np.isin(rig.main, [j for l in LEGS for j in rig.kids(l[2])]))
        some = np.r_[feet[:: max(1, len(feet) // 300)], np.arange(0, len(rig.v), max(1, len(rig.v) // 500))]
        n, c = len(motion.hips), rig.c
        self.bone = rig.real.copy()  # the bone of the character that each bone here goes along with
        for j in np.flatnonzero(rig.real < 0):  # a collar bone or toes that this character does not have
            self.bone[j] = self.bone[rig.up[j]]
        R = np.concatenate((matrices(motion.turns), np.broadcast_to(np.eye(3), (n, 1, 3, 3))), 1)[:, rows(c, motion.bones)[self.bone]]
        P = joints(rig, R, motion.hips * c.tall / rig.size)
        low = Skin(rig, some).heights(R, P).min(1)  # in every picture
        still = low - np.percentile(low, 20)  # it stands on the floor for a good part of the time; jumps stay jumps
        up = np.maximum(0.0, -still)
        near = [
            np.roll(up, k) if motion.loop else np.r_[np.repeat(up[0], max(k, 0)), up, np.repeat(up[-1], max(-k, 0))][max(-k, 0) :][:n]
            for k in (-2, -1, 0, 1, 2)
        ]
        self.lift = np.sum([a * w for a, w in zip(near, (0.1, 0.2, 0.4, 0.2, 0.1))], 0) - np.percentile(low, 20)

        # a hand at the face: the head is still before it comes, and until it has gone
        beside = lambda k: (np.arange(n)[:, None] + k) % n if motion.loop else np.clip(np.arange(n)[:, None] + k, 0, n - 1)
        early, gentle = (np.arange(-m, m + 1) for m in (round(EARLY * motion.fps), round(GENTLE * motion.fps)))
        weight = 1 + np.cos(np.pi * gentle / (gentle[-1] + 1))
        self.free = freedom(marks(rig), R, P)[beside(early)].min(1)[beside(gentle)] @ (weight / weight.sum())

    def begin(self):
        self.t, self.leaving = 0.0, False

    def run(self, dt):
        self.t += dt * self.speed
        if self.stay and not self.leaving:
            a, b = (k / self.motion.fps for k in self.stay)
            if self.t >= b > a:
                self.t = a + (self.t - b) % (b - a)

    @property
    def way_out(self):
        """sitting, lying, holding something: it has to get out of that first"""
        return bool(self.stay) and "out" in self.motion.parts and not self.leaving

    def left(self):
        """seconds until it ends"""
        return np.inf if self.motion.loop or self.stay and not self.leaving else (self.motion.seconds - self.t) / self.speed

    def raw(self, t):
        R, h = self.motion.on(self.rig.c, t)
        return R[self.bone], h / self.rig.size

    def between(self, v, t):
        """a number of every picture, at t seconds"""
        n, s = len(v), t * self.motion.fps
        s = s % n if self.motion.loop else min(max(s, 0.0), n - 1)
        a, b = int(s) % n, (int(s) + 1) % n if self.motion.loop else min(int(s) + 1, n - 1)
        return v[a] + (v[b] - v[a]) * (s - int(s))

    def at(self, t):
        R, h = self.raw(t)
        return R, h + [0.0, self.between(self.lift, t), 0.0]


class Engine:
    """
    turns     how every bone of the character is turned in the room: bones x 3 x 3
    places    where every bone begins: bones x 3, metres
    state     'standing', 'playing', 'walking', 'led', 'balancing', 'stepping', 'falling', 'lying' or 'getting up'
    effort    how hard every joint works, 0 to 1 of what it can: {'shin_l': 0.2, ...}; a joint has the name of the bone it moves
    torque    the same in newton metres
    breath    how far it has breathed in: 0 to about 1 at rest, more after hard work
    events    what happened in the last step: [(name, details), ...]
    weight    kilograms, from the volume of the skin
    """

    def __init__(self, character, seed=1, effort_every=1):
        """seed: for whatever happens by chance; effort_every: how hard the joints work is looked at in every so many steps, see `Work`"""
        self.character = character
        rig = self.rig = Rig(character)
        self.body = Body(rig)
        self.weight, self.closed = self.body.weight, self.body.doubt < 0.005
        self.living, self.walker, self.soul, self.worker = Living(self.body), Walk(rig), Soul(rig, seed), Work(self.body, effort_every)
        self.routes, self.up = Routes(self.body), None  # the ways from the floor, and the one it is on while it gets up
        self.spot = (0.0, 0.0, 0.0)  # where it stands: x, z, angle
        self.now, self.then, self.old, self.fade, self.mix, self.long = None, None, None, None, 1.0, FADE
        self.made, self.things, self.pushes, self.waiting = {}, np.zeros((0, 7)), [], None
        self.last = self.before = placed(rig, rig.stand, rig.base, self.spot)
        self.tick, self.time = 1 / 60, 0.0
        self.state, self.events, self.told = "standing", [], []
        self.settling = False  # after a push: the feet are being put side by side
        self.taken = np.zeros(3)  # from the place where somebody has taken hold of it to the hand that is led
        self.aim = None  # where a walk is to end
        self.show(1 / 60)

    # ---- what one can ask for ----
    def play(self, motion, fade=None, then=None, speed=1.0, again=False):
        """a movement: a Motion, a .motion.json file, one of nce.moves.ALL, or None: just stand. fade: seconds until it is fully there.
        speed: times its own. again: when it is over it begins anew, where it has ended.
        A movement with the parts in, loop and out stays in its loop until the next one is asked for, and goes through its way out first.
        Lying on the floor or off balance, it begins when the character stands again"""
        motion, self.waiting = self.motion(motion), None
        if motion:
            motion.speed, motion.again = min(max(float(speed), SLOWEST), FASTEST), again
        if self.busy or self.now and self.now.way_out and self.mix >= 1:
            self.then = motion
            if self.now:
                self.now.leaving = True
            return
        if self.walker.on:
            self.spot = self.walker.spot
            self.walker.stop()
        self.change(motion, fade)

    def push(self, bone, point=None, force=(0, 0, 0), seconds=0.15):
        """a shove: which bone or role, where (in the room; None: its middle), how hard (newtons, in the room) and how long"""
        part, at = self.part(bone), None
        force = np.asarray(force, float)
        at = self.inside(part, point)
        self.unsettle()
        self.pushes = [p for p in self.pushes if p[0] != part] + [[part, at, force / self.body.force, seconds / self.rig.beat]]
        self.tell("pushed", bone=PARTS[part][0], force=length(force))

    def hold(self, bone, point=None):
        """a hand takes hold of it there; then `pull`, and `let_go`"""
        part = self.part(bone)
        at = self.inside(part, point)
        self.unsettle()
        self.living.take(part, at)
        self.tell("held", bone=PARTS[part][0])

    def pull(self, to):
        """the hand that holds is now here: the further it goes, the harder it pulls"""
        if self.living.on:
            self.living.drag(np.asarray(to, float) / self.rig.size)

    def take(self, bone, point=None, lead=True):
        """Somebody takes hold of it there. By a hand or a forearm it is led; so is somebody who walks, wherever one takes hold of them: by the
        nearer hand. Everything else is pulled, and if `lead` is False an arm as well. Then `draw`, and `let_go`"""
        part, hands = self.part(bone), [self.places[self.character.roles[f"hand_{s}"]] for s in "lr"]
        name, side = PARTS[part][0], None
        at = self.shown[1][BONES[part]] * self.rig.size if point is None else np.asarray(point, float)
        if name.startswith(("hand", "forearm")):
            side = "lr".index(name[-1])
        elif self.walker.on and not self.settling:
            side = int(length(hands[1] - at) < length(hands[0] - at))
        if side is None or self.busy or not lead:
            self.hold(bone, point)
            return
        self.taken = hands[side] - at
        self.lead("lr"[side], hands[side])

    def draw(self, to):
        """the hand that took hold of it is now here"""
        if self.walker.held:
            self.lead("lr"[self.walker.held[0]], np.asarray(to, float) + self.taken)
        else:
            self.pull(to)

    def let_go(self):
        """whoever holds or leads it lets go"""
        if self.living.on:
            self.living.drop()
        if self.walker.held:
            self.walker.drop()
        self.tell("let go")

    def lead(self, hand, to):
        """by the hand ('l' or 'r') to this place: it comes along, walking if it must. to = None: let go"""
        side = 0 if str(hand).endswith("l") else 1
        if to is None:
            self.walker.drop()
            return
        if self.busy:
            return
        w = self.walker
        if not w.held or w.held[0] != side:
            w.take(side, (0.0, 0.0, 0.0), *self.whole())
            self.aim, self.settling = None, False
            self.put_away()
            self.tell("led", hand="lr"[side])
        w.lead(np.asarray(to, float) / self.rig.size)

    def walk(self, to, facing=None):
        """to a place on the floor (x, z), or along several; facing: where it looks when it is there: an angle, 0 is +z.
        A box in the way stops it, it looks for no way round: the event "arrived" tells how many metres it is short of the place"""
        points = np.atleast_2d(np.asarray(to, float)) / self.rig.size
        if self.busy or self.now and self.now.way_out and self.mix >= 1:
            self.waiting = points, facing
            if self.now:
                self.now.leaving = True
            return
        self.walker.go(points, facing, *self.whole())
        self.aim, self.settling = points[-1], False
        self.put_away()

    def look(self, at=None):
        """at a place in the room; None: nowhere in particular"""
        self.soul.at = None if at is None else np.asarray(at, float) / self.rig.size

    def touch(self, bone, point=None):
        """a light touch: it looks there, and what is touched gives way a little"""
        part = self.part(bone)
        R, P = self.shown
        j = BONES[part]
        point = P[j] if point is None else np.asarray(point, float) / self.rig.size
        away = level(P[HIPS] - point)
        self.soul.touch(j, point, unit(away, -(R[HIPS] @ [0, 0, 1])))
        self.tell("touched", bone=PARTS[part][0])

    def boxes(self, rows):
        """what stands around, to bump into and to walk round: rows of x, y, z of the middle, width, height, depth, angle"""
        rows = np.asarray(rows, float).reshape(-1, np.shape(rows)[-1] if len(rows) else 7)[:, :7]
        self.things = rows / [*(self.rig.size,) * 6, 1.0]
        self.living.things = self.walker.things = self.things

    def place(self, x, z, facing=0.0):
        """stands there at once"""
        self.living.stop()
        self.walker.stop()
        self.put_away()
        self.up, self.pushes, self.waiting, self.settling = None, [], None, False
        self.spot = (x / self.rig.size, z / self.rig.size, facing)
        self.last = self.before = placed(self.rig, self.rig.stand, self.rig.base, self.spot)
        self.worker.forget()
        self.show(1 / 60)

    @property
    def busy(self):
        """off balance, on the floor or on the way up: everything else has to wait"""
        return self.living.on or self.up is not None

    @property
    def matrices(self):
        """for a graphics card: bones x 3 x 4, they move the points of the file"""
        return self.character.matrices(self.turns, self.places)

    @property
    def place_and_heading(self):
        """where it stands: x, z in metres, and the angle"""
        x, z, a = self.where()
        return x * self.rig.size, z * self.rig.size, a

    # ---- inside ----
    def motion(self, m):
        if m is None or isinstance(m, str) and m in STANDING:
            return None
        if isinstance(m, str) and m in moves.ALL:
            key, get = m, lambda: moves.make(self.rig, m)
        elif isinstance(m, Motion):
            key, get = id(m), lambda: m
        else:
            key, get = str(Path(m)), lambda: Motion.load(m)
        if key not in self.made:
            self.made[key] = Playing(self.rig, get())
        return self.made[key]

    def part(self, bone):
        """the number of a part of the body, from a role, the name of a bone, or its number"""
        c, rig = self.character, self.rig
        if isinstance(bone, str) and bone in rig.at:
            return int(self.body.part_of[rig.at[bone]])
        if isinstance(bone, str):
            if bone not in c.names:
                raise ValueError(f"no bone and no role is called {bone!r}")
            bone = c.names.index(bone)
        return int(self.body.part_of[rig.own[int(bone)]])

    def inside(self, part, point):
        """a place of the room as a place on a part, in the axes of its bone"""
        if point is None:
            return self.body.parts[part][1]
        R, P = self.shown
        j = BONES[part]
        return R[j].T @ (np.asarray(point, float) / self.rig.size - P[j])

    def whole(self):
        return self.last, self.before, self.tick

    def put_away(self):
        """no other movement goes on"""
        self.now, self.old, self.mix, self.fade, self.then = None, None, 1.0, None, None

    def unsettle(self):
        """from now on its own strength moves it"""
        if not self.living.on:
            self.then = self.now or self.then
            if self.walker.on and not self.walker.held and not self.settling:
                self.tell("interrupted")  # it does not go on by itself: what it wanted there may have changed
            self.settling = False
            self.living.begin(*self.whole())
            self.living.steps = 0
            self.walker.stop()
            self.now, self.old, self.mix, self.up = None, None, 1.0, None

    def change(self, motion, fade=None, spot=None):
        """from whatever it does now into a movement, or into standing. spot: where that begins"""
        self.old = (self.now, None, self.spot) if self.mix >= 1 and self.now is not motion else (None, self.last, self.spot)
        self.spot = spot or self.where()
        self.now, self.mix, self.long, self.fade = motion, 0.0, max(1e-3, (FADE if fade is None else fade) / self.rig.beat), Fade(self.rig)
        if motion:
            motion.begin()

    def tell(self, name, **more):
        self.told.append((name, more))

    def where(self, pose=None):
        """the spot where it stands, or to which a movement has taken it"""
        if self.walker.on:
            return self.walker.spot
        R, h = pose or self.last
        x, z, a = self.spot
        b = heading(R[HIPS])
        return (float(h[0]), float(h[2]), b) if np.hypot(h[0] - x, h[2] - z) > AWAY or abs(wrap(b - a)) > ROUND else self.spot

    def pose(self, playing, spot):
        """the pose of a movement, or of standing, at a spot"""
        return placed(self.rig, *(playing.at(playing.t) if playing else (self.rig.stand, self.rig.base)), spot)

    # ---- one moment further ----
    def step(self, dt):
        """goes on by dt seconds. -> turns and places of all bones"""
        self.time += dt
        t = dt / self.rig.beat
        if self.living.on:
            R, h = self.balance(t)
        elif self.up:
            was = self.up.t
            R, h = self.up.run(t)
            if self.up.t and not was:
                self.tell("getting up", way=self.up.name.split()[0])
            self.state = "getting up" if self.up.t else "lying"
            if self.up.over:
                self.spot, self.up = self.up.spot, None
                self.tell("standing")
                self.resume()
        elif self.walker.on:
            R, h = self.walker.run(t)
            self.state = "led" if self.walker.held else "balancing" if self.settling else "walking"
            if not self.walker.on:
                self.spot = self.walker.spot
                self.state = "standing"
                if self.settling:
                    self.tell("standing")
                else:
                    short = 0.0 if self.aim is None else float(np.hypot(*(self.aim - self.spot[:2]))) * self.rig.size
                    self.tell("arrived", short=round(short, 3))
                self.aim, self.settling = None, False
                self.resume()
        else:
            R, h = self.move(dt, t)
        self.before, self.last, self.tick = self.last, (R, h), t
        self.show(dt)
        return self.turns, self.places

    def move(self, dt, t):
        """standing, a movement, or on the way from one to the other"""
        for p in {id(p): p for p in (self.now, self.old[0] if self.old else None) if p}.values():
            p.run(dt)
        self.state = "playing" if self.now else "standing"
        if self.now and self.now.left() <= self.long * self.rig.beat and self.mix >= 1:
            self.tell("done", motion=self.now.motion.name)
            if self.waiting:
                self.resume()
                return self.walker.run(t)
            then, self.then = self.then or (self.now if self.now.again else None), None
            self.now.t, now = self.now.motion.seconds, self.now.t
            end = self.where(self.pose(self.now, self.spot))
            self.now.t = now
            self.change(then, spot=end)
        A = self.pose(self.now, self.spot)
        if self.mix < 1:
            self.mix = min(1.0, self.mix + t / self.long)
            now, frozen, spot = self.old
            old = frozen or self.pose(now, spot)
            A = self.fade.mix(old, A, self.mix)
            if self.mix >= 1:
                self.old = self.fade = None
        return A

    def balance(self, t):
        """its own strength against somebody's hands, or until it has found its balance again"""
        L = self.living
        steps, was = L.steps, L.phase
        for p in self.pushes:
            L.push(p[0], p[1], p[2] if p[3] > 0 else None)
            p[3] -= t
        self.pushes = [p for p in self.pushes if p[3] > -t]
        R, h = L.run(t)
        if L.steps > steps:
            self.tell("step", foot="lr"[L.swing["foot"]] if L.swing else "")
        if L.phase == FALL and was != FALL:
            self.tell("falling")
        down = L.phase == FALL and L.t > 0.6
        self.state = "lying" if down else "falling" if L.phase == FALL else "stepping" if L.phase == LIFT else "balancing"
        if not L.over:
            return R, h
        if L.floor:
            self.up = Up(self.routes, R, h, self.things, L.down, L.landed)
            L.stop()
        else:  # firm again: the feet are put side by side by the rules of walking
            self.spot = L.spot()
            L.stop()
            self.walker.begin((R, h), self.last, t)
            self.settling = True
            self.tell("balanced")
        return R, h

    def resume(self):
        """goes on with what it did before it was disturbed"""
        if self.waiting:
            (points, facing), self.waiting = self.waiting, None
            self.walker.go(points, facing, *self.whole())
            self.aim = points[-1]
            self.put_away()
            return
        self.old, self.now, self.mix = None, None, 1.0
        then, self.then = self.then, None
        if then:
            self.change(then)

    def show(self, dt):
        """what one sees: the small things added, every bone of the character, the work of the joints"""
        R, h = self.last
        t = dt / self.rig.beat
        L = self.living
        if L.on:
            self.worker.forget()
            strong = L.C.effort * self.body.most
        else:
            strong = self.worker.see(R, h, t)
        share = np.minimum(1.0, strong / self.body.most)
        names, real = [p[0] for p in PARTS[1:]], self.body.force * self.rig.size
        self.effort = {n: float(v) for n, v in zip(names, share)}
        self.torque = {n: float(v * real) for n, v in zip(names, strong)}
        alert = 0.0 if self.state in ("falling", "lying") else 0.5 if self.state == "getting up" else 1.0
        still = self.state == "standing" and self.mix >= 1
        free = float(self.now.between(self.now.free, self.now.t)) if self.now else 1.0
        R, h = self.soul.step(R, h, t, still, alert, float(share @ self.body.most) / float(self.body.most.sum()) * 3, free)
        self.breath = self.soul.breath
        P = self.rig.joints(R, h)
        self.shown = R, P
        self.turns, self.places = self.rig.all_turns(R), self.rig.all_places(R, P) * self.rig.size
        self.events, self.told = self.told, []
