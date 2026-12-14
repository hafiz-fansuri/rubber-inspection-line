# How it works

Diagrams (open in a browser; click a box for details):
[architecture](diagrams/architecture.html) ·
[one inspection](diagrams/inspection-sequence.html) ·
[data pipeline](diagrams/data-pipeline.html)

## The parts

| Part | File | Job |
|---|---|---|
| Data prep | `prepare_data.py` | Cuts each 1280 × 960 IRuDD photo into 160 px tiles, labels them from the annotation boxes, drops blank background tiles, balances classes per photo, splits 70/15/15 by photo. |
| Training | `train.py` | Fine-tunes an ImageNet ResNet18 for 15 epochs, keeps the epoch with the best validation accuracy, writes `models/model.pt`, `results/metrics.txt`, `results/history.csv`. |
| Report | `make_charts.py` | Scores the test set and draws the charts in `docs/images/`; writes `results/threshold.json` for the app. |
| Server | `app.py` | Loads the model once, serves the web page and a small JSON API on `127.0.0.1:8000`. |
| Page | `web/` | Animated conveyor, dashboard and photo inspection. Plain HTML/CSS/JS, no internet needed. |
| Checks | `test_prepare.py`, `test_app.py` | Self-checks for the tile rules, tile placement and every API endpoint. |

## A part on the line

1. The page keeps 3 tiles queued from `GET /api/next`. The server runs the model on each and sends
   back the picture, the class probabilities and the time taken.
2. When the part crosses the sensor line, the page computes *P(fault) = 1 − P(good)* and compares
   it with the threshold slider. Because the decision is made in the page, moving the slider changes
   the next decision instantly; the model doesn't run again.
3. A rejected part is pushed into the bin by the arm; a passed part runs off the end of the belt.
   The page compares each decision with the true label and updates the log, KPIs and outcome grid.

## A photo

1. `POST /api/inspect` sends the image. The server rejects files over 15 MB or that aren't images.
2. The photo is scaled so its longer side is 1280 px, the size the model was trained on.
3. `tile_positions()` covers it with 160 px tiles; where the size isn't a multiple of 160 the last
   row/column is aligned to the edge, so the edge strip is still checked.
4. Blank background tiles are skipped (same rule as training). The rest go through the model in one batch.
5. The page shows a heat map and decides: **REJECT** if any tile ≥ part threshold (90 %), **CHECK**
   if any tile ≥ the suspicious-area threshold, else **PASS**. See [decision D5](decisions.md).

## When something goes wrong

- Server stopped → red banner, connection pill turns red, the page retries every 2 s.
- Bad upload → a plain-language error under the drop zone; the server answers 400 or 413.
- Wrong `Content-Length` header → 400 instead of a crash.

## Sources

- IRuDD dataset: <https://www.kaggle.com/datasets/arashlagzian/irudd-industrial-rubber-defect-detection-dataset> (CC BY 4.0).
- ResNet: He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.
- PyTorch mixed precision: <https://pytorch.org/docs/stable/amp.html>.
