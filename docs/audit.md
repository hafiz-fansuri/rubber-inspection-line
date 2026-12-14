# Audit — December 2026

A full review of the program before the redesign: correctness, robustness, security, user experience.
Each finding has a severity, what was wrong, and what was done.

| # | Severity | Finding | Resolution |
|---|---|---|---|
| A1 | High | **Photo verdict almost always REJECT.** The part was rejected if *any* tile reached the tile threshold. With 32 judged tiles and 82 % good-tile accuracy, a perfect part passes only 0.82³² ≈ 0.2 % of the time. | Two thresholds: tiles ≥ the tile threshold are *suspicious*; the part is *rejected* only if a tile reaches the stricter part threshold (default 90 %). Three results: REJECT / CHECK / PASS. |
| A2 | High | **Model undertrained.** Only 2,000 of 20,828 photos used, and training loaded images on one CPU core while the GPU waited. | `train.py` loads images on 4 workers and uses mixed precision. Retrained on 6,000 photos and compared fairly against the old model (see [changelog](changelog.md)). |
| A3 | Medium | **Wrong scale for other cameras, and missed edges.** Uploads of other sizes were tiled at 160 px as-is, so a phone photo's tiles showed a much smaller area than in training. Photo edges that didn't fill a whole tile were never checked. | Larger uploads are scaled down so the longer side is 1280 px (IRuDD size); smaller ones are never enlarged. Images over 40 megapixels are refused before decoding. New `tile_positions()` adds an edge-aligned last row/column, so every pixel is covered. Tested in `test_app.py`. |
| A4 | Medium | **Silent failure when the server stops.** The page just froze; the tile prefetch gave up after one error and never retried. | Red "can't reach the AI server" banner, connection pill in the top bar, automatic retry every 2 s; the line resumes by itself. |
| A5 | Medium | **Phone layout untested; no screen-reader announcements.** | Checked at 375 px (no sideways scroll). Decisions are announced through an `aria-live` region. |
| A6 | Medium | **No API tests.** | `test_app.py` starts a real server on a free port and checks every endpoint, including bad input. |
| A7 | Low | **Pusher arm ignores a reject while busy.** Not reachable at the current speed limits (gap between parts ≥ 0.52 s, arm cycle 0.33 s). | Kept the logic; added a startup check (`console.assert`) that fails if someone raises the speed limit past what the arm can handle. |
| A8 | Low | **Malformed input.** A non-number `Content-Length` header crashed the request handler. Server text was inserted into the page as raw HTML. | Header parse guarded (returns 400). Server-provided strings are escaped before display. Unknown `/api/...` paths now answer with JSON 404. |
| A9 | Low | **Housekeeping.** Latency figure looked random (5–30 ms); a duplicate Pygame UI to maintain; the venv's `kaggle.exe` broke when the folder moved. | Latency explained (≈3 ms compute; 15–30 ms when the laptop GPU idles between parts — power saving, not a bug). Pygame version removed. Docs use `python -m kaggle`. |

## Security summary

The server binds to `127.0.0.1` only, so other computers can't reach it. Uploads are capped at
15 MB *before* reading the body, file names from the client are reduced to a bare stem before use,
and unreadable images return a clear 400 error. No secrets are stored in the repo (the Kaggle token
lives in the user profile and is git-ignored). No serious issues were found.

## Not verified

- Behaviour with a real camera at a different height: the 1280 px rescale assumes a view like IRuDD's
  (≈25 cm above the conveyor). A real line needs a pixels-per-mm calibration.
- Part-level accuracy: IRuDD has no defect-free photos, so REJECT/CHECK/PASS cannot be scored.
