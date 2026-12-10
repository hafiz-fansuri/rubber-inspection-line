"""Step 3: the virtual inspection line (top-down view).

  belt -> sensor beam -> camera + AI model -> pusher arm -> reject bin / pass exit
                                                  |
                                            dashboard (right)

Every item on the belt is a REAL test photo the model never saw in training, so the
AI decisions are genuine. Only the belt, sensor and arm are simulated.

Keys: SPACE pause | UP/DOWN belt speed | R reset counters | ESC quit
Usage: python line_sim.py      (options: --data data/crops --model models/model.pt --speed 150)
"""
import argparse
import random
import time
from pathlib import Path

import pygame
import torch
from PIL import Image

from train import EVAL_TF, build_model

W, H, PANEL_X = 1280, 720, 900
BELT_TOP, BELT_H = 230, 130
BELT_END = 870
SENSOR_X, ARM_X = 300, 600
ITEM = 96              # item size on screen (px)
SPACING = 180          # distance between items on the belt (px)
ARM_SPEED = 900        # pusher stroke speed (px/s)
BIN = pygame.Rect(ARM_X - 80, BELT_TOP + BELT_H + 70, 160, 120)

BG, BELT, ROLLER = (24, 27, 33), (58, 62, 70), (80, 85, 95)
TEXT, DIM = (230, 232, 236), (140, 146, 156)
GREEN, RED, AMBER, BLUE = (70, 200, 120), (235, 80, 80), (240, 180, 60), (90, 160, 240)


class Item:
    def __init__(self, path, true_idx, x):
        self.pil = Image.open(path).convert("RGB")
        self.surf = pygame.image.frombytes(self.pil.resize((ITEM, ITEM)).tobytes(), (ITEM, ITEM), "RGB")
        self.true_idx = true_idx
        self.x, self.y = float(x), BELT_TOP + BELT_H / 2   # centre position
        self.pred_idx = None    # set by the AI when the item passes the sensor
        self.conf = 0.0
        self.state = "belt"     # belt -> pushed -> falling -> done


class Line:
    def __init__(self, args):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(args.model, map_location=self.device)
        self.classes, self.good = ckpt["classes"], ckpt["classes"].index(ckpt["good"])
        self.model = build_model(len(self.classes))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()
        with torch.no_grad():  # warm-up so the first real check isn't slow
            self.model(torch.zeros(1, 3, 224, 224, device=self.device))

        test = Path(args.data) / "test"
        self.pool = [(p, i) for i, c in enumerate(self.classes) for p in sorted((test / c).glob("*.jpg"))]
        if not self.pool:
            raise SystemExit(f"No test images in {test}. Run prepare_data.py first.")
        random.shuffle(self.pool)
        self.speed = args.speed
        self.reset()

    def reset(self):
        self.items, self.next_pool = [], 0
        self.arm_ext, self.arm_target, self.arm_dir = 0.0, None, 0
        self.beam_flash = 0.0
        self.n = self.passed = self.rejected = self.correct = 0
        self.caught = self.escaped = self.false_rej = 0
        self.pred_counts = [0] * len(self.classes)
        self.infer_ms = []
        self.last = None
        self.sim_time = 0.0

    def spawn(self):
        path, idx = self.pool[self.next_pool % len(self.pool)]
        self.next_pool += 1
        self.items.append(Item(path, idx, -ITEM / 2))

    def inspect(self, it):
        """Sensor trigger -> camera grabs the image -> AI model classifies it."""
        x = EVAL_TF(it.pil).unsqueeze(0).to(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            prob = torch.softmax(self.model(x), 1)[0]
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.infer_ms.append((time.perf_counter() - t0) * 1000)
        it.conf, it.pred_idx = (v.item() for v in prob.max(0))
        self.n += 1
        self.correct += it.pred_idx == it.true_idx
        self.pred_counts[it.pred_idx] += 1
        self.beam_flash = 0.25
        self.last = it

    def update(self, dt):
        self.sim_time += dt
        dx = self.speed * dt
        if not self.items or self.items[-1].x - (-ITEM / 2) >= SPACING:
            self.spawn()
        self.beam_flash = max(0.0, self.beam_flash - dt)

        for it in self.items:
            if it.state == "belt":
                old = it.x
                it.x += dx
                if old < SENSOR_X <= it.x:
                    self.inspect(it)
                faulty = it.pred_idx is not None and it.pred_idx != self.good
                if faulty and old < ARM_X <= it.x and self.arm_target is None:
                    it.x, it.state = ARM_X, "pushed"   # arm grabs the item
                    self.arm_target, self.arm_dir = it, 1
                elif it.x - ITEM / 2 > BELT_END:
                    it.state = "done"
                    self.passed += 1
                    if it.true_idx != self.good:
                        self.escaped += 1          # defect slipped through
            elif it.state == "falling":
                it.y += 500 * dt
                if it.y > BIN.centery:
                    it.state = "done"
                    self.rejected += 1
                    if it.true_idx == self.good:
                        self.false_rej += 1        # good part thrown away
                    else:
                        self.caught += 1

        # Pusher arm: extend across the belt, shove the item into the bin, retract.
        if self.arm_dir:
            self.arm_ext += self.arm_dir * ARM_SPEED * dt
            stroke = BELT_H + 30
            if self.arm_dir == 1:
                it = self.arm_target
                it.y = max(it.y, BELT_TOP + self.arm_ext + ITEM / 2 - 10)
                if self.arm_ext >= stroke:
                    self.arm_ext, self.arm_dir = stroke, -1
                    it.state = "falling"
            elif self.arm_ext <= 0:
                self.arm_ext, self.arm_dir, self.arm_target = 0.0, 0, None
        self.items = [i for i in self.items if i.state != "done"]


def draw(screen, line, fonts, paused):
    f_big, f, f_small = fonts
    screen.fill(BG)

    # Belt with moving stripes to show motion
    pygame.draw.rect(screen, BELT, (0, BELT_TOP, BELT_END, BELT_H))
    off = int(time.time() * line.speed) % 40 if not paused else 0
    for x in range(-40 + off, BELT_END, 40):
        pygame.draw.line(screen, ROLLER, (x, BELT_TOP), (x, BELT_TOP + BELT_H), 2)
    screen.blit(f_small.render("CONVEYOR  ->", True, DIM), (10, BELT_TOP - 22))
    screen.blit(f_small.render("PASS ->", True, GREEN), (BELT_END - 60, BELT_TOP + BELT_H + 6))

    # Reject bin
    pygame.draw.rect(screen, (60, 30, 30), BIN, border_radius=6)
    pygame.draw.rect(screen, RED, BIN, 2, border_radius=6)
    screen.blit(f_small.render("REJECT BIN", True, RED), (BIN.x + 38, BIN.bottom + 6))

    # Sensor beam + camera
    beam = RED if line.beam_flash > 0 else (120, 70, 70)
    pygame.draw.line(screen, beam,(SENSOR_X, BELT_TOP - 40), (SENSOR_X, BELT_TOP + BELT_H + 10),
                     4 if line.beam_flash > 0 else 1)
    pygame.draw.rect(screen, BLUE, (SENSOR_X - 22, BELT_TOP - 78, 44, 34), border_radius=5)
    pygame.draw.circle(screen, BG, (SENSOR_X, BELT_TOP - 61), 9)
    screen.blit(f_small.render("SENSOR + CAMERA + AI", True, DIM), (SENSOR_X - 75, BELT_TOP - 102))

    # Items with their verdict tags
    for it in line.items:
        r = it.surf.get_rect(center=(int(it.x), int(it.y)))
        screen.blit(it.surf, r)
        if it.pred_idx is None:
            pygame.draw.rect(screen, DIM, r, 1)
        else:
            ok = it.pred_idx == line.good
            col = GREEN if ok else RED
            pygame.draw.rect(screen, col, r, 3)
            tag = f"{line.classes[it.pred_idx].upper()} {it.conf:.0%}"
            screen.blit(f_small.render(tag, True, col), (r.x, r.y - 18) if it.state == "belt" else (r.x, r.bottom + 2))

    # Pusher arm (drawn above the belt, extends downward across it)
    base = pygame.Rect(ARM_X - 30, BELT_TOP - 70, 60, 26)
    pygame.draw.rect(screen, AMBER, base, border_radius=4)
    pygame.draw.rect(screen, (200, 200, 210), (ARM_X - 5, base.bottom, 10, 16 + line.arm_ext))
    pygame.draw.rect(screen, AMBER, (ARM_X - 55, base.bottom + 16 + line.arm_ext, 110, 12), border_radius=3)
    screen.blit(f_small.render("PUSHER ARM", True, DIM), (ARM_X - 38, BELT_TOP - 94))

    # Dashboard panel
    pygame.draw.rect(screen, (32, 36, 44), (PANEL_X, 0, W - PANEL_X, H))
    x, y = PANEL_X + 20, 18
    screen.blit(f_big.render("Rubber Inspection Line", True, TEXT), (x, y)); y += 34
    screen.blit(f_small.render(f"Model: ResNet18 on {line.device.upper()}   |   "
                               f"{'PAUSED' if paused else 'RUNNING'}", True, AMBER if paused else DIM), (x, y)); y += 30

    elapsed = max(1e-6, line.sim_time)
    acc = line.correct / line.n if line.n else 0
    ms = sum(line.infer_ms[-50:]) / len(line.infer_ms[-50:]) if line.infer_ms else 0
    rows = [
        ("Inspected", f"{line.n}", TEXT),
        ("Passed", f"{line.passed}", GREEN),
        ("Rejected", f"{line.rejected}", RED),
        ("AI accuracy (live)", f"{acc:.1%}", TEXT),
        ("AI check time", f"{ms:.1f} ms", TEXT),
        ("Throughput", f"{line.n / elapsed * 60:.0f} items/min", TEXT),
        ("Belt speed", f"{line.speed} px/s", DIM),
    ]
    for label, val, col in rows:
        screen.blit(f.render(label, True, DIM), (x, y))
        screen.blit(f.render(val, True, col), (W - 20 - f.size(val)[0], y)); y += 27

    y += 8
    screen.blit(f.render("Outcomes", True, TEXT), (x, y)); y += 26
    for label, val, col in [("Defects caught", line.caught, GREEN),
                            ("Defects escaped", line.escaped, RED),
                            ("Good parts rejected", line.false_rej, AMBER)]:
        screen.blit(f_small.render(label, True, DIM), (x, y))
        screen.blit(f_small.render(str(val), True, col), (W - 20 - f_small.size(str(val))[0], y)); y += 21

    y += 10
    screen.blit(f.render("AI decisions by class", True, TEXT), (x, y)); y += 26
    top = max(1, max(line.pred_counts))
    for i, c in enumerate(line.classes):
        col = GREEN if i == line.good else RED
        screen.blit(f_small.render(c[:14], True, DIM), (x, y))
        bw = int(170 * line.pred_counts[i] / top)
        pygame.draw.rect(screen, col, (x + 120, y + 3, bw, 14), border_radius=3)
        screen.blit(f_small.render(str(line.pred_counts[i]), True, TEXT), (x + 126 + bw, y)); y += 21

    if line.last:
        y += 12
        it = line.last
        screen.blit(f.render("Last inspection", True, TEXT), (x, y)); y += 26
        big = pygame.image.frombytes(it.pil.resize((110, 110)).tobytes(), (110, 110), "RGB")
        ok = it.pred_idx == line.good
        screen.blit(big, (x, y))
        pygame.draw.rect(screen, GREEN if ok else RED, (x, y, 110, 110), 3)
        screen.blit(f_small.render(f"AI says: {line.classes[it.pred_idx]}", True, GREEN if ok else RED), (x + 122, y + 10))
        screen.blit(f_small.render(f"Confidence: {it.conf:.0%}", True, TEXT), (x + 122, y + 34))
        screen.blit(f_small.render(f"True label: {line.classes[it.true_idx]}", True, DIM), (x + 122, y + 58))
        hit = it.pred_idx == it.true_idx
        screen.blit(f_small.render("CORRECT" if hit else "WRONG", True, GREEN if hit else AMBER), (x + 122, y + 82))

    screen.blit(f_small.render("SPACE pause   UP/DOWN speed   R reset   ESC quit", True, DIM), (20, H - 50))
    screen.blit(f_small.render("Simulated: belt, sensor, arm.  Real: AI model trained on real rubber-part photos.",
                               True, DIM), (20, H - 28))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/crops")
    ap.add_argument("--model", default="models/model.pt")
    ap.add_argument("--speed", type=int, default=150, help="belt speed in pixels per second")
    ap.add_argument("--frames", type=int, default=0, help="(testing) quit after N frames")
    ap.add_argument("--screenshot", default=None, help="(testing) save the last frame to this file")
    args = ap.parse_args()

    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Virtual Rubber Product Inspection Line")
    fonts = (pygame.font.SysFont("segoeui", 26, bold=True),
             pygame.font.SysFont("segoeui", 19),
             pygame.font.SysFont("segoeui", 15))
    line = Line(args)
    clock, paused, frame = pygame.time.Clock(), False, 0

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit(); return
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_UP:
                    line.speed = min(350, line.speed + 25)
                elif e.key == pygame.K_DOWN:
                    line.speed = max(25, line.speed - 25)
                elif e.key == pygame.K_r:
                    line.reset()
        dt = 1 / 60 if args.frames else min(clock.tick(60) / 1000, 0.05)
        if not paused:
            line.update(dt)
        draw(screen, line, fonts, paused)
        pygame.display.flip()
        frame += 1
        if args.frames and frame >= args.frames:
            if args.screenshot:
                pygame.image.save(screen, args.screenshot)
            pygame.quit(); return


if __name__ == "__main__":
    main()
