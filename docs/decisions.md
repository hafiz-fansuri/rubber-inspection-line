# Decisions

Newest at the bottom. Replaced decisions are marked *superseded*, not deleted.

### D1 · Use IRuDD with a tile classifier (2026-12)
- **Options:** a detector (YOLO) on whole photos; a classifier on crops around each box; a classifier on fixed tiles.
- **Choice:** 160 px tiles, "defect" if ≥ 50 % of a box is inside, "good" if no box touches it.
- **Why:** the conveyor demo needs one decision per part, a classifier is simpler to train and explain, and tiles give real "good" examples (IRuDD has no defect-free photos).

### D2 · Drop blank tiles from both classes (2026-12)
- **Why:** 25 % of "good" tiles were mostly white background, so the model could learn "white = good". Filtering both classes removed the shortcut (25.3 % → 0.1 %).

### D3 · Browser app with a stdlib Python server (2026-12)
- **Options:** Pygame desktop app; Flask/FastAPI + React; Python standard library server + plain HTML/JS.
- **Choice:** standard library server + plain HTML/CSS/JS, no framework.
- **Why:** nothing extra to install, works offline (no CDN), easy to read for a non-software engineer.

### D4 · Remove the Pygame version (2026-12, this redesign)
- **Why:** two UIs to keep in step; the browser app now does everything the Pygame one did. Supersedes "keep Pygame as backup".

### D5 · Two thresholds for a whole photo (2026-12, this redesign)
- **Options:** one threshold (reject if any tile is flagged); average of tiles; tile threshold + stricter part threshold.
- **Choice:** suspicious-area threshold (shared with the line, default 50 %) + part reject threshold (default 90 %). Results: REJECT / CHECK / PASS.
- **Why:** with ~32 tiles per photo, a single threshold rejects almost every good part (see [audit A1](audit.md)). CHECK sends borderline parts to a person instead of scrapping them.
- **Limit:** cannot be measured on IRuDD (no good photos). 90 % is a starting point to be tuned on a real line.

### D6 · Scale uploads to the training size; edge-aligned tiles (2026-12, this redesign)
- **Why:** the model learned what a defect looks like at IRuDD's scale. A 4000 px phone photo tiled at 160 px shows the model tiny areas it never saw in training.
- **Limit:** assumes a similar camera distance. A real line should calibrate pixels per millimetre.

### D7 · Retrain on 6,000 photos; adopt only if better (2026-12, this redesign)
- **Why:** more data usually helps, but "usually" isn't proof. Both models are scored on the *same* new test set (photos neither model trained on), and the new one replaces the old one only if it scores higher.
- **Result:** 87.9 % vs 86.0 % on the same 4,818 tiles, fewer escapes and less scrap at 50 % and 75 %.
  Adopted. Details in the [changelog](changelog.md).

### D8 · Threshold presets with expected rates (2026-12, this redesign)
- **Choice:** High recall 25 % / Balanced 50 % / Low scrap 75 %, and a live line "catches ≈X % of defects, rejects ≈Y % of good parts" read from the test-set curve (`results/threshold.json`).
- **Why:** an operator thinks in "how many escapes, how much scrap", not in probabilities.
