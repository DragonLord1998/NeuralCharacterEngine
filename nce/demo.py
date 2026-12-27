"""Shows a character in the browser, where one can push it, pull it, lead it by the hand and let it walk.

    python -m nce.demo alex

The server moves the character, 60 times a second; the page draws it. Nothing but Python's own library is needed for that."""

import argparse
import base64
import hashlib
import json
import socket
import struct
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty, SimpleQueue

import numpy as np

from . import example, moves
from .body import PARTS
from .character import load
from .engine import Engine
from .motion import Motion

PAGE = Path(__file__).parent / "page"
KINDS = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8"}
RATE = 1 / 60  # seconds between two pictures
AT_ONCE = 4  # characters: every page that is open has its own
MOST = 900.0  # newtons that a page may ask for
ROOM = 6.0  # metres from the middle that one can walk to


# ---- WebSocket, as much of it as two sides that know each other need ----
class Socket:
    """the two ends talk in whole messages: bytes or text"""

    def __init__(self, connection):
        self.c, self.lock = connection, threading.Lock()

    def send(self, data, kind=None):
        kind = kind or (1 if isinstance(data, str) else 2)
        data = data.encode() if isinstance(data, str) else data
        n = len(data)
        head = (
            struct.pack("!BB", 0x80 | kind, n)
            if n < 126
            else struct.pack("!BBH", 0x80 | kind, 126, n)
            if n < 65536
            else struct.pack("!BBQ", 0x80 | kind, 127, n)
        )
        with self.lock:
            self.c.sendall(head + data)

    def take(self, n):
        out = b""
        while len(out) < n:
            part = self.c.recv(n - len(out))
            if not part:
                raise ConnectionError("the page is gone")
            out += part
        return out

    def read(self):
        """the next message as text"""
        text = b""
        while True:
            a, b = self.take(2)
            n = b & 127
            n = struct.unpack("!H", self.take(2))[0] if n == 126 else struct.unpack("!Q", self.take(8))[0] if n == 127 else n
            if n > 65536 or not b & 128:
                raise ConnectionError("no message of this page")
            mask, data = self.take(4), self.take(n)
            data = bytes(d ^ mask[k % 4] for k, d in enumerate(data))
            if a & 15 == 8:
                raise ConnectionError("the page is closed")
            if a & 15 == 9:
                self.send(data, 10)
            elif a & 15 < 3:
                text += data
                if a & 128:
                    return text.decode()


# ---- what the page draws ----
def mesh(c):
    """the skin for the page: how long the description is, the description, then the numbers"""
    used, faces = np.unique(c.faces, return_inverse=True)
    parts = []
    for name, a, b in c.parts:
        look = c.looks.get(name, dict(colour=(0.6, 0.6, 0.6), picture=None))
        parts.append(dict(name=name, start=3 * a, count=3 * (b - a), colour=look["colour"], picture=bool(look["picture"])))
    # where the eyeballs are in the file, and which way they look there: the page paints an iris on eyes that have no picture
    eyes = [c.roles.get(f"eye_{s}", 65535) for s in "lr"]
    eyes = [dict(bone=int(j), at=c.file_joints[j].tolist() if j < 65535 else [0, 0, 0]) for j in eyes]
    ahead = (c.made[c.roles["head"]].T @ [0, 0, 1]).tolist()
    head = dict(points=len(used), faces=len(c.faces), bones=len(c.names), parts=parts, height=c.height, eyes=eyes, ahead=ahead, hair=None)
    hair = np.zeros(0, "<i2")
    if c.hair:  # every second point is enough for lines
        x = c.hair["strands"][:, ::2]
        size = float(np.abs(x).max())
        hair = np.round(x / size * 32767).astype("<i2")
        bone = int(c.roles[c.hair["role"]])
        head["hair"] = dict(count=x.shape[0], points=x.shape[1], size=size, colour=c.hair["colour"], bone=bone)
    head = json.dumps(head).encode()
    head += b" " * (-len(head) % 4)
    arrays = c.file_points[used].astype("<f4"), c.uv[used].astype("<f4"), c.weights[used].astype("<f4"), faces.reshape(-1).astype("<u4")
    return struct.pack("<I", len(head)) + head + b"".join(a.tobytes() for a in (*arrays, c.bones[used].astype("<u2"), hair))


class Life:
    """one character, moved by one page"""

    def __init__(self, server, sock):
        self.sock, self.engine, self.inbox, self.open = sock, Engine(server.character), SimpleQueue(), True
        self.own = server.motions
        self.hands = {j: s for s in "lr" for j in range(len(server.character.names)) if self.on_arm(server.character, j, s)}
        self.led = None

    @staticmethod
    def on_arm(c, j, s):
        while j >= 0:
            if j == c.roles[f"forearm_{s}"]:
                return True
            j = c.parent[j]
        return False

    def listen(self):
        try:
            while True:
                self.inbox.put(json.loads(self.sock.read()))
        except (OSError, ValueError):  # gone, or no page of ours
            self.open = False

    def do(self, m):
        """what somebody did in the page"""
        e, kind = self.engine, m["do"]
        at = np.array(m["at"], float) if m.get("at") is not None else None
        if at is not None and not (np.isfinite(at).all() and np.abs(at).max() < 50 and at.shape == (2 if kind == "walk" else 3,)):
            raise ValueError("no place in the room")
        if kind == "push":
            way = np.array(m["way"], float)
            e.push(int(m["bone"]) if "bone" in m else "chest", at, way / max(np.linalg.norm(way), 1e-6) * min(abs(float(m["force"])), MOST))
        elif kind == "touch":
            e.touch(int(m["bone"]), at)
        elif kind == "take":  # a hand is led, everything else is pulled
            side = self.hands.get(int(m["bone"]))
            if side and not e.busy:
                self.led = side, e.places[e.character.roles[f"hand_{side}"]] - at
                e.lead(side, at + self.led[1])
            else:
                self.led = None
                e.hold(int(m["bone"]), at)
        elif kind == "to":
            if self.led:
                e.lead(self.led[0], at + self.led[1])
            else:
                e.pull(at)
        elif kind == "free":
            self.led = None
            e.let_go()
        elif kind == "walk":
            e.walk(at * min(1.0, ROOM / max(np.linalg.norm(at), 1e-6)))
        elif kind == "look":
            e.look(at)
        elif kind == "play":
            e.play(self.own.get(m["name"], m["name"]))

    def run(self):
        threading.Thread(target=self.listen, daemon=True).start()
        e, c = self.engine, self.engine.character
        part = e.body.part_of[e.rig.own]  # of every bone: whose joint moves it
        names = [p[0] for p in PARTS]
        movements = {k: v for k, v in moves.ALL.items() if k != "idle"} | {k: m.name or k for k, m in self.own.items()}
        self.sock.send(
            json.dumps(
                dict(
                    moves=movements, weight=e.weight, height=c.height, hands=list(self.hands), chest=int(c.roles["chest"]), hips=int(c.roles["hips"])
                )
            )
        )
        keys = {id(m): k for k, m in self.own.items()}
        told, last = None, time.perf_counter()
        while self.open:
            while True:
                try:
                    self.do(self.inbox.get_nowait())
                except Empty:
                    break
                except (KeyError, TypeError, ValueError) as wrong:
                    print("the page asked for something that cannot be done:", wrong)
            now = time.perf_counter()
            e.step(min(max(now - last, 1e-3), 0.05))
            last = now
            tell = dict(state=e.state, move=keys.get(id(e.now.motion), e.now.motion.name) if e.now else None)
            if e.events or tell != told:
                self.sock.send(json.dumps(tell | dict(events=[[n, m] for n, m in e.events])))
                told = tell
            work = np.array([e.effort.get(names[p], 0.0) for p in part])
            self.sock.send(np.concatenate(([now], work, e.matrices.ravel())).astype("<f4").tobytes())
            time.sleep(max(0.0, last + RATE - time.perf_counter()))


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/life":
            return self.live()
        if path == "/mesh":
            return self.answer(self.server.mesh, "application/octet-stream")
        if path.startswith("/picture/"):
            c = self.server.character
            n = path.rsplit("/", 1)[1]
            look = c.looks.get(c.parts[int(n)][0]) if n.isdigit() and int(n) < len(c.parts) else None
            return self.answer(look["picture"][1], look["picture"][0]) if look and look["picture"] else self.send_error(404)
        file = PAGE / ("index.html" if path == "/" else path[1:])
        if file.parent != PAGE or not file.is_file():
            return self.send_error(404)
        self.answer(file.read_bytes(), KINDS.get(file.suffix, "application/octet-stream"))

    def answer(self, data, kind):
        self.send_response(200)
        for k, v in (("Content-Type", kind), ("Content-Length", len(data)), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff")):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def live(self):
        key, from_page = self.headers.get("Sec-WebSocket-Key"), self.headers.get("Origin", "").split("//")[-1]
        if not key or from_page != self.headers.get("Host"):  # another web page must not reach in here
            return self.send_error(403)
        self.send_response(101)
        accept = base64.b64encode(hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()).decode()
        for k, v in (("Upgrade", "websocket"), ("Connection", "Upgrade"), ("Sec-WebSocket-Accept", accept)):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.flush()
        self.close_connection = True
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock = Socket(self.connection)
        if not self.server.seats.acquire(blocking=False):
            return sock.send(json.dumps(dict(full=AT_ONCE)))
        try:
            Life(self.server, sock).run()
        except OSError:
            pass  # the page was closed
        finally:
            self.server.seats.release()

    def log_message(self, *_):
        pass


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, character, motions=(), host="127.0.0.1", port=8800):
        super().__init__((host, port), Handler)
        self.character, self.mesh, self.seats = character, mesh(character), threading.Semaphore(AT_ONCE)
        self.motions = {Path(p).name.removesuffix(".motion.json"): Motion.load(p) for p in motions}


def main():
    a = argparse.ArgumentParser(prog="python -m nce.demo", description="Shows a character in the browser: push it, lead it, let it walk.")
    a.add_argument("character", nargs="?", default="alex", help="a rigged character, .glb, or one of the examples: alex, sam")
    a.add_argument("motions", nargs="*", help=".motion.json files to choose from in the page")
    a.add_argument("--port", type=int, default=8800)
    a.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to reach it from other devices at home")
    a.add_argument("--quiet", action="store_true", help="do not open a browser")
    a = a.parse_args()
    file = example(a.character) if a.character in ("alex", "sam") else a.character
    server = Server(load(file), a.motions, a.host, a.port)
    where = f"http://{'127.0.0.1' if a.host == '0.0.0.0' else a.host}:{server.server_port}/"
    print(f"{Path(file).name} is at {where}   (stop with Ctrl+C)", flush=True)
    if not a.quiet:
        webbrowser.open(where)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
