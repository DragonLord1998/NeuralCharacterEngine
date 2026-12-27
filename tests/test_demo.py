"""The page of `python -m nce.demo`, as far as it can be tried without a browser: files, the skin, and a push through the socket."""

import json
import os
import socket
import struct
import threading
import time
import urllib.error
import urllib.request

import numpy as np
from others import character

from nce.demo import Server


class Page:
    """the other end of the socket"""

    def __init__(self, port, origin=None):
        self.s = socket.create_connection(("127.0.0.1", port), timeout=30)
        head = f"GET /life HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: {origin or f'http://127.0.0.1:{port}'}\r\nUpgrade: websocket\r\n"
        self.s.sendall((head + "Connection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        self.answer = b""
        while not self.answer.endswith(b"\r\n\r\n"):
            self.answer += self.s.recv(1)

    def send(self, **what):
        data, mask = json.dumps(what).encode(), os.urandom(4)
        self.s.sendall(struct.pack("!BBH", 0x81, 0x80 | 126, len(data)) + mask + bytes(b ^ mask[k % 4] for k, b in enumerate(data)))

    def take(self, n):
        out = b""
        while len(out) < n:
            out += self.s.recv(n - len(out))
        return out

    def read(self):
        a, n = self.take(2)
        n = struct.unpack("!H", self.take(2))[0] if n == 126 else struct.unpack("!Q", self.take(8))[0] if n == 127 else n
        data = self.take(n)
        return json.loads(data) if a & 15 == 1 else np.frombuffer(data, "<f4")


def test_page():
    c = character("alex")
    server = Server(c, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    get = lambda path: urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}{path}", timeout=10).read()
    assert b"<canvas" in get("/") and b"import" in get("/page.js")
    for path in ("/../demo.py", "/%2e%2e/demo.py", "/nothing"):
        try:
            get(path)
            raise AssertionError(f"{path} was given away")
        except urllib.error.HTTPError as e:
            assert e.code == 404
    data = get("/mesh")
    n = struct.unpack("<I", data[:4])[0]
    head = json.loads(data[4 : 4 + n])
    hair = head["hair"]["count"] * head["hair"]["points"] * 6
    assert head["hair"]["count"] == len(c.hair["strands"]) and head["hair"]["bone"] == c.roles["head"]
    assert head["faces"] == len(c.faces) and len(data) == 4 + n + head["points"] * (12 + 8 + 16 + 8) + head["faces"] * 12 + hair
    skin = next(k for k, p in enumerate(head["parts"]) if p["picture"])
    assert get(f"/picture/{skin}")[:3] == b"\xff\xd8\xff", "the picture of the skin is a JPEG"

    assert b" 403 " in Page(server.server_port, "http://somewhere.else").answer, "another web page must not reach in"
    page = Page(server.server_port)
    assert b" 101 " in page.answer and b"s3pPLMBiTxaQ9kYGzzhZRbK+xOo=" in page.answer
    hello = page.read()
    assert "squat" in hello["moves"] and hello["height"] > 1.5
    page.send(do="nonsense")
    page.send(do="push", bone=hello["chest"], way=[0, 0, 1], force=300)
    seen, pictures, end = [], 0, time.time() + 30
    while "stepping" not in seen and time.time() < end:
        m = page.read()
        if isinstance(m, dict):
            seen.append(m["state"])
        else:
            pictures += 1
            assert len(m) == 1 + len(c.names) * 13 and np.isfinite(m).all()
    page.s.close()
    server.shutdown()
    print(f"      {pictures} pictures until the first step after a push; {seen}")
    assert "stepping" in seen


if __name__ == "__main__":
    test_page()
    print("ok    test_page")
