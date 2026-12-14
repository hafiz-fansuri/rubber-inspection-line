# Usage

All commands are PowerShell, run from the project folder.

## Run the app

```powershell
.\.venv\Scripts\python.exe app.py
```

Open <http://localhost:8000>. Without the dataset it uses the 200 bundled demo tiles in `demo/tiles`.

- **Line tab:** Start (Space), Step (S), Reset (R). Pick a threshold preset or drag the slider; the line
  under it shows the expected catch and scrap rates. Tick *Mistakes only* to see just the wrong
  decisions; *Export CSV* saves every decision.
- **Inspect a photo tab:** drop a photo or click a sample. Adjust the two thresholds; click a
  suspicious area to highlight it.

## Check that everything works

```powershell
.\.venv\Scripts\python.exe test_prepare.py
.\.venv\Scripts\python.exe test_app.py
```

Both print "all checks passed". `test_app.py` needs only the files in the repo.

## Retrain

```powershell
.\.venv\Scripts\python.exe prepare_data.py --raw data/raw/IRuDD --out data/crops --tile 160 --max-images 6000
.\.venv\Scripts\python.exe train.py --data data/crops --epochs 15
.\.venv\Scripts\python.exe make_charts.py
```

`make_charts.py` rewrites the images in `docs/images/` and `results/threshold.json` (the curve the app
uses for its "expected rates" line). Restart `app.py` afterwards.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Red "Can't reach the AI server" banner | `app.py` isn't running or crashed. Start it again; the page reconnects by itself. |
| "Run python make_charts.py…" under the threshold | `results/threshold.json` is missing. Run `make_charts.py`. |
| `kaggle.exe` fails after moving the folder | The venv's `.exe` launchers keep the old path. Use `python -m kaggle ...`. |
| Check time jumps between 3 and 30 ms | Laptop GPU power saving between parts. Not a bug. |
| Training runs out of RAM | Close other programs; workers are set in `train.py` (`workers = min(2, ...)`). Each one costs ~1.5 GB. |
| Training very slow (minutes per epoch) on an external drive | Copy `data/crops` to the internal SSD and pass `--data <that folder>`. |
| Port 8000 busy | `python app.py --port 8001` |

## Common changes

- **Default thresholds:** `value=` on `#thr` and `#pthr` in `web/index.html`.
- **Presets:** the `data-t` buttons in `web/index.html`.
- **Belt speed limit:** `max` on `#speed` and `MAX_SPEED` in `web/app.js` (the startup check tells you if the arm can't keep up).
- **Another camera:** `TRAIN_SIDE` in `app.py` sets the scale uploads are resized to.
