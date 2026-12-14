"""Self-checks for the browser app backend. Run: python test_app.py   (uses demo/ files, no dataset needed)"""
import io
import json
import threading
import urllib.error
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer

from PIL import Image

from app import Handler, Inspector, MAX_UPLOAD, TRAIN_SIDE, tile_positions

# --- tile_positions: every pixel covered, tiles inside the image, no duplicates ---
assert tile_positions(1280, 960, 160) == [(x, y) for y in range(0, 960, 160) for x in range(0, 1280, 160)]
pos = tile_positions(1280, 1000, 160)  # 1000 isn't a multiple of 160 -> extra edge-aligned row
assert (0, 840) in pos and all(y + 160 <= 1000 for _, y in pos), pos[-3:]
assert len(pos) == len(set(pos)) == 8 * 7
for w, h in [(1280, 1000), (999, 161), (160, 160)]:
    covered = {(x + dx, y + dy) for x, y in tile_positions(w, h, 160) for dx in (0, 159) for dy in (0, 159)}
    assert (w - 1, h - 1) in covered and (0, 0) in covered, (w, h)
assert tile_positions(150, 900, 160) == []  # thinner than one tile
print("tile_positions: all checks passed")

# --- API, through a real server on a free port ---
Handler.inspector = Inspector("models/model.pt", "demo/tiles", "demo/photos", 160)
server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory="web"))
threading.Thread(target=server.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{server.server_port}"


def call(path, data=None, headers=None):
    req = urllib.request.Request(base + path, data=data, headers=headers or {}, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


s, info = call("/api/info")
assert s == 200 and info["good"] in info["classes"] and info["tiles"] == 200, info
s, t = call("/api/next")
assert s == 200 and t["image"].startswith("data:image/jpeg") and abs(sum(t["probs"].values()) - 1) < 1e-4

photo = open("demo/photos/4166.jpg", "rb").read()
s, r = call("/api/inspect", photo, {"X-Filename": "4166.jpg"})
assert s == 200 and (r["width"], r["height"]) == (1280, 960) and len(r["boxes"]) == 3, (s, r.get("width"))
assert all((x["p"] is None or 0 <= x["p"] <= 1) and x["x"] + 160 <= 1280 and x["y"] + 160 <= 960 for x in r["tiles"])
assert r["judged"] == sum(x["p"] is not None for x in r["tiles"]) > 0  # background tiles have p = None

# A big phone-style photo is scaled to the training size first (longer side 1280 px).
buf = io.BytesIO()
Image.open(io.BytesIO(photo)).resize((4000, 3000)).save(buf, "JPEG")
s, r = call("/api/inspect", buf.getvalue(), {"X-Filename": "phone.jpg"})
assert s == 200 and max(r["width"], r["height"]) == TRAIN_SIDE and r["boxes"] == [], r.get("width")

buf = io.BytesIO()
Image.open(io.BytesIO(photo)).resize((200, 120)).save(buf, "JPEG")  # small photos are not enlarged
s, r = call("/api/inspect", buf.getvalue())
assert s == 400 and "smaller than one" in r["error"], r
buf = io.BytesIO()
Image.new("L", (8000, 6000)).save(buf, "PNG")  # 48 MP in a tiny file: refused before decoding
assert call("/api/inspect", buf.getvalue())[0] == 400

assert call("/api/inspect", b"not an image")[0] == 400
assert call("/api/inspect", b"x", {"Content-Length": "abc"})[0] == 400
assert call("/api/inspect", b"", {})[0] == 413
assert call("/api/nope")[0] == 404
assert MAX_UPLOAD == 15 * 1024 * 1024
server.shutdown()
print("API: all checks passed")
