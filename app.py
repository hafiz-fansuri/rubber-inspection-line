"""Browser version of the inspection line. Run:  python app.py   then open http://127.0.0.1:8000

The AI runs here in Python; the web page (web/) draws the belt, sensor, arm and dashboard.
Uses only Python's built-in web server, so it works offline with no extra installs.

  GET  /api/info     model + dataset facts for the dashboard
  GET  /api/next     next unseen test tile + the model's class probabilities
  POST /api/inspect  a full photo -> defect probability for every tile (heat map)
"""
import argparse
import base64
import io
import json
import random
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from PIL import Image

from prepare_data import IMG_EXT, is_blank
from train import EVAL_TF, build_model

MAX_UPLOAD = 15 * 1024 * 1024  # 15 MB: reject anything bigger before reading it
TRAIN_SIDE = 1280              # longer side of the IRuDD photos the model was trained on


def tile_positions(w, h, t):
    """Top-left corners of t×t tiles covering a w×h image; the last row/column is aligned to the edge."""
    def starts(n):
        if n < t:
            return []
        s = list(range(0, n - t + 1, t))
        return s + [n - t] if s[-1] != n - t else s
    return [(x, y) for y in starts(h) for x in starts(w)]


class Inspector:
    def __init__(self, model_path, tiles_dir, photos_dir, tile):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(model_path, map_location=self.device)
        self.classes, self.good = ckpt["classes"], ckpt["good"]
        self.model = build_model(len(self.classes))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()
        self.lock = threading.Lock()  # one GPU job at a time
        self.tile, self.photos_dir = tile, Path(photos_dir)
        self.pool = [(p, c) for c in self.classes for p in sorted((Path(tiles_dir) / c).glob("*.jpg"))]
        if not self.pool:
            raise SystemExit(f"No tiles in {tiles_dir}/<class>/. Run prepare_data.py or use --tiles demo/tiles.")
        random.shuffle(self.pool)
        self.next_i = 0
        self.predict([Image.new("RGB", (tile, tile))])  # warm-up so the first real check isn't slow
        metrics = Path("results/metrics.txt")
        self.test_line = metrics.read_text().splitlines()[0] if metrics.exists() else ""

    def predict(self, images):
        """Class probabilities for a list of PIL images, plus milliseconds per image."""
        x = torch.stack([EVAL_TF(im) for im in images]).to(self.device)
        with self.lock, torch.no_grad():
            t0 = time.perf_counter()
            p = torch.softmax(self.model(x), 1)
            if self.device == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000 / len(images)
        return p.cpu().tolist(), ms

    def info(self):
        try:  # test-set trade-off written by make_charts.py; optional
            curve = json.loads(Path("results/threshold.json").read_text())
        except (OSError, ValueError):
            curve = None
        return {"classes": self.classes, "good": self.good, "device": self.device.upper(),
                "tiles": len(self.pool), "tile": self.tile, "test": self.test_line, "curve": curve}

    def next_tile(self):
        path, true = self.pool[self.next_i % len(self.pool)]
        self.next_i += 1
        im = Image.open(path).convert("RGB")
        (probs,), ms = self.predict([im])
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=90)
        return {"image": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
                "name": path.name, "true": true, "probs": dict(zip(self.classes, probs)), "ms": round(ms, 2)}

    def inspect_photo(self, data, filename):
        img = Image.open(io.BytesIO(data))
        if img.width * img.height > 40_000_000:  # a small file can hold a huge image; refuse before decoding it
            raise ValueError("image too large")
        img = img.convert("RGB")
        # Tiles only mean the same thing as in training if the photo is at the same scale (IRuDD: 1280 px wide).
        # Only shrink: enlarging a small photo would show the model blurry texture it never saw.
        # shortcut: assumes a camera view like IRuDD's (~25 cm above the part); calibrate px-per-mm for a real camera.
        scale = min(1, TRAIN_SIDE / max(img.size))
        if scale != 1:
            img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
        w, h, t = *img.size, self.tile
        spots, crops = [], []
        for x, y in tile_positions(w, h, t):
            crop = img.crop((x, y, x + t, y + t))
            if not is_blank(crop):  # same rule as training: background tiles aren't judged
                spots.append((x, y))
                crops.append(crop)
        tiles, ms = [{"x": x, "y": y, "p": None} for x, y in tile_positions(w, h, t)], 0.0
        if crops:
            probs, ms = self.predict(crops)
            gi = self.classes.index(self.good)
            p_by_spot = {s: round(1 - p[gi], 4) for s, p in zip(spots, probs)}  # probability of any fault
            for tile in tiles:
                tile["p"] = p_by_spot.get((tile["x"], tile["y"]))
        # If this is one of the bundled demo photos, also send the human-annotated boxes.
        boxes = []
        label = self.photos_dir / (Path(filename).stem + ".txt")
        if filename and label.exists():
            for line in label.read_text().splitlines():
                parts = line.split()
                if len(parts) == 5:
                    cx, cy, bw, bh = map(float, parts[1:])
                    boxes.append([cx - bw / 2, cy - bh / 2, bw, bh])  # fractions of width/height
        return {"width": w, "height": h, "tile": t, "tiles": tiles, "boxes": boxes,
                "judged": len(crops), "ms": round(ms, 2)}


class Handler(SimpleHTTPRequestHandler):
    inspector: Inspector = None

    def send_json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/info":
            return self.send_json(self.inspector.info())
        if self.path == "/api/next":
            return self.send_json(self.inspector.next_tile())
        if self.path.startswith("/demo/photos/"):  # bundled demo photos for the "Inspect a photo" tab
            name = Path(self.path).name
            p = self.inspector.photos_dir / name
            if p.suffix.lower() in IMG_EXT and p.is_file():
                data = p.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                return self.wfile.write(data)
            return self.send_json({"error": "not found"}, 404)
        if self.path == "/api/demo-photos":
            names = sorted(p.name for p in self.inspector.photos_dir.glob("*") if p.suffix.lower() in IMG_EXT)
            return self.send_json(names)
        if self.path.startswith("/api/"):
            return self.send_json({"error": "not found"}, 404)
        return super().do_GET()

    def do_POST(self):
        if self.path != "/api/inspect":
            return self.send_json({"error": "not found"}, 404)
        try:
            size = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return self.send_json({"error": "Bad Content-Length header."}, 400)
        if not 0 < size <= MAX_UPLOAD:
            return self.send_json({"error": "Photo must be between 1 byte and 15 MB."}, 413)
        data = self.rfile.read(size)
        try:
            result = self.inspector.inspect_photo(data, self.headers.get("X-Filename", ""))
        except Exception:  # not an image, or a damaged one
            return self.send_json({"error": "That file could not be read as an image."}, 400)
        if not result["tiles"]:
            return self.send_json({"error": f"Photo is smaller than one {result['tile']}px tile."}, 400)
        return self.send_json(result)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")  # browsers re-check web/ files, so an update shows at once
        super().end_headers()

    def log_message(self, fmt, *args):
        pass  # keep the console quiet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/model.pt")
    ap.add_argument("--tiles", default=None, help="folder with <class>/*.jpg (default: data/crops/test, else demo/tiles)")
    ap.add_argument("--photos", default="demo/photos")
    ap.add_argument("--tile", type=int, default=160)
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    tiles = args.tiles or ("data/crops/test" if Path("data/crops/test").is_dir() else "demo/tiles")

    Handler.inspector = Inspector(args.model, tiles, args.photos, args.tile)
    print(f"Model on {Handler.inspector.device.upper()}, {len(Handler.inspector.pool)} test tiles from {tiles}")
    print(f"Open http://127.0.0.1:{args.port}   (Ctrl+C to stop)")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory="web"))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
