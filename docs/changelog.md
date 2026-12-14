# Changelog

## 2026-12-15 — Redesign and audit

**Why:** a full audit ([audit.md](audit.md)) found the photo verdict almost always said REJECT, the
model was trained on 10 % of the data, uploads at other sizes were judged at the wrong scale, and the
page failed silently when the server stopped.

**Model**
- Retrained on 6,000 photos (29,880 tiles) instead of 2,000. `train.py` now loads training images on
  2 worker processes and uses mixed precision.
- Fair A/B test on the same 4,818 test tiles (photos neither model trained on):

  | | Old (2,000 photos) | New (6,000 photos) |
  |---|---|---|
  | Accuracy at 50 % | 86.0 % | **87.9 %** |
  | Caught / good rejected at 50 % | 89.7 % / 17.8 % | **92.3 % / 16.6 %** |
  | Caught / good rejected at 75 % | 76.8 % / 8.6 % | **79.4 % / 7.1 %** |
  | Caught / good rejected at 25 % | 96.3 % / 30.9 % | 97.9 % / 36.9 % |

  The new model is better at the default and stricter thresholds, so it replaced `models/model.pt`.
  Charts, demo tiles and `results/` were regenerated from it.

**App**
- Photo result is now REJECT / CHECK / PASS with a separate part threshold (default 90 %).
- Uploads larger than 1280 px are scaled down to the training size; edge-aligned tiles cover the whole photo.
- Offline banner with automatic retry; threshold presets with expected catch/scrap rates; 2×2 outcome
  grid; "mistakes only" log filter; click a suspicious area to highlight it; phone layout; screen-reader
  announcements; stronger button borders.
- Guards: bad `Content-Length` → 400, images over 40 MP refused, unknown `/api/` paths → JSON 404,
  server text escaped in the page, static files re-checked by the browser on every load.
- Pygame version (`line_sim.py`) removed.

**Tests and docs**
- New `test_app.py`: tile placement and every API endpoint, including bad input.
- New docs in `docs/` with three interactive diagrams; chart images moved to `docs/images/`.

**Problems met on the way** (details in [learning-notes.md](learning-notes.md))
- Training with 4 workers per loader used ~18 GB RAM (each Windows worker loads its own PyTorch) →
  2 workers, training loader only.
- The external E: drive reads only ~67 small files/s, so tiles were copied to C: for training (≈1–1.5 min per epoch).

**Not verified**
- Part-level accuracy (IRuDD has no defect-free photos).
- Behaviour with a real camera at a different distance (needs pixels-per-mm calibration).
- Diagrams passed automated checks only, not a visual review. Screen-reader behaviour was checked in
  code, not with NVDA.
