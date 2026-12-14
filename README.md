# Virtual Rubber Product Inspection Line

**An AI visual-inspection system for rubber surface defects, shown on a simulated factory line.**
A ResNet18 image classifier, trained on real production-line photos from the
[IRuDD dataset](https://www.kaggle.com/datasets/arashlagzian/irudd-industrial-rubber-defect-detection-dataset),
checks each patch of rubber surface. A virtual sensor triggers the check, a virtual pusher arm removes
rejected parts, and a browser dashboard shows every decision live.

![Line view of the browser app](docs/images/ui-line.jpg)

| What | Result |
|---|---|
| Test accuracy (4,818 unseen tiles) | **87.9 %** |
| Defects caught (recall) at the default 50 % threshold | **92.3 %** (2,224 / 2,409) |
| Good tiles wrongly rejected | 16.6 % (399 / 2,409) |
| Defects caught if you accept 37 % false rejects (threshold 25 %) | 97.9 % |
| Inference time, RTX 3050 laptop GPU | ≈ 3 ms per tile back-to-back, 15–30 ms when the GPU idles between parts (laptop power saving), ≈ 8 ms per tile (whole photo, batched) |

> **What is real and what is simulated?** The AI model and the photos are real. The conveyor belt,
> the sensor and the pusher arm are simulated in software. No hardware is involved.

---

## Contents

1. [Quick start (2 minutes, no dataset needed)](#1-quick-start)
2. [How the system works](#2-how-the-system-works)
3. [The data: IRuDD](#3-the-data-irudd)
4. [Turning photos into training data (tiles)](#4-turning-photos-into-training-data)
5. [The model and how it was trained](#5-the-model-and-training)
6. [Results](#6-results)
7. [The browser app](#7-the-browser-app)
8. [Reproduce everything from scratch](#8-reproduce-everything)
9. [Project structure](#9-project-structure)
10. [Limitations and next steps](#10-limitations-and-next-steps)
11. [Glossary](#11-glossary)
12. [Credits and licence](#12-credits-and-licence)

---

## 1. Quick start

The repo includes the trained model (`models/model.pt`, 43 MB), 200 demo tiles and 4 demo photos,
so you can run the app without downloading the 3.3 GB dataset.

```powershell
git clone https://github.com/hafiz-fansuri/rubber-inspection-line.git
cd rubber-inspection-line
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install pillow pyyaml scikit-learn
.\.venv\Scripts\python.exe app.py
```

Then open **http://127.0.0.1:8000** and press **Start**.

- No NVIDIA GPU? Use `pip install torch torchvision` without `--index-url`. It runs on the CPU, just slower.
- On macOS or Linux, use `.venv/bin/python` instead of `.\.venv\Scripts\python.exe`.

---

## 2. How the system works

### 2.1 The big picture

```mermaid
flowchart LR
    subgraph SIM["Simulated hardware (browser)"]
        BELT["Conveyor belt"] --> SENSOR["Photo-eye sensor"]
        SENSOR -->|trigger| CAM["Camera grab"]
        ARM["Pusher arm"] --> BIN["Reject bin"]
        BELT --> PASS["Pass exit"]
    end
    subgraph AI["Real AI (Python, app.py)"]
        MODEL["ResNet18 classifier<br/>(models/model.pt)"]
    end
    CAM -->|"tile image"| MODEL
    MODEL -->|"P(fault)"| DEC{"P(fault) ≥ threshold?"}
    DEC -->|yes| ARM
    DEC -->|no| PASS
    DEC --> DASH["Dashboard: counts, accuracy,<br/>log, CSV export"]
```

The control loop works like a PLC (programmable logic controller) station on a real line. A
photo-eye sees the part arrive, the camera takes a picture, the vision system returns a verdict,
and an actuator acts on it. Here the "vision system" is the neural network.

### 2.2 One inspection, step by step

```mermaid
sequenceDiagram
    participant B as Browser (web/app.js)
    participant S as Python server (app.py)
    participant M as ResNet18 model
    B->>S: GET /api/next (prefetch while the belt runs)
    S->>M: tile image (224×224, normalised)
    M-->>S: class probabilities {defect, good}
    S-->>B: image + probabilities + time in ms
    Note over B: item moves along the belt
    B->>B: item crosses the sensor → P(fault) = 1 − P(good)
    alt P(fault) ≥ reject threshold
        B->>B: pusher arm pushes the item into the reject bin
    else
        B->>B: item continues to the pass exit
    end
    B->>B: compare with the true label → caught / escaped / false reject / correct pass
```

The **reject threshold is applied in the browser at the moment of inspection**. That is why you can
move the slider while the line is running and watch the trade-off change straight away.

### 2.3 From raw photos to a running line

```mermaid
flowchart TD
    A["IRuDD download<br/>20,828 photos + YOLO box labels"] --> B["prepare_data.py --tile 160"]
    B --> C["Cut each photo into 160×160 tiles"]
    C --> D{"Label each tile"}
    D --> E["Drop blank tiles<br/>(background / flat colour)"]
    E --> F["Balance: as many good tiles<br/>as defect tiles per photo"]
    F --> G["Split 70/15/15 by photo<br/>train / val / test"]
    G --> H["train.py<br/>fine-tune ResNet18"]
    H --> I["models/model.pt<br/>results/metrics.txt"]
    I --> J["app.py + web/<br/>browser line & photo inspector"]
    I --> K["make_charts.py<br/>charts in docs/"]
```

---

## 3. The data: IRuDD

**IRuDD (Industrial Rubber Defect Detection Dataset)**: Lagzian, Mollaee, Shahi & Beigy, IEEE ICECCME 2026.

| Property | Value |
|---|---|
| Photos | 20,828 RGB, 1280 × 960 px |
| Source | 2 real production lines, 6 rubber product types, collected over 3 months |
| Camera | 5 MP industrial camera, about 25 cm above the conveyor, controlled lighting |
| Labels | 66,492 bounding boxes in YOLO format, **one class: `defect`** (cavities, bumps, scratches, burns, colour changes) |
| Defect size | small: mean box ≈ 17 × 31 px; 87.5 % are "small objects" (≤ 32 × 32 px) |
| Defect-free photos | **none**: every photo has at least one defect |
| Licence | CC BY 4.0 |

Sample tiles after preparation (top row: `defect`, bottom row: `good`):

![Sample tiles](docs/images/samples.jpg)

---

## 4. Turning photos into training data

The dataset was built for **object detection** ("draw a box around each defect"). This project uses
an **image classifier** ("is this picture good or defective?"). Classifiers are simpler, faster and
easier to explain. Three problems had to be solved to bridge the gap.

### 4.1 Problem: every photo contains a defect → cut photos into tiles

Each 1280 × 960 photo is cut into a grid of 8 × 6 = 48 tiles of 160 × 160 px. This is like a camera
that inspects one patch of surface at a time. Each tile gets a label from the human-drawn boxes:

```mermaid
flowchart TD
    T["160×160 tile"] --> Q1{"Is ≥ 50 % of any<br/>defect box inside the tile?"}
    Q1 -->|yes| DEF["label = defect"]
    Q1 -->|no| Q2{"Does any defect box<br/>touch the tile at all?"}
    Q2 -->|no| GOOD["label = good"]
    Q2 -->|"yes, only a sliver"| SKIP["skip: unclear label"]
    DEF --> Q3{"Blank? >50 % near-white pixels<br/>or almost one flat colour"}
    GOOD --> Q3
    Q3 -->|yes| DROP["drop: background, not rubber"]
    Q3 -->|no| KEEP["keep"]
```

Defects average 17 × 31 px, so a 160 px tile easily holds a whole defect while still showing enough
surface around it.

### 4.2 Problem: "white = good" shortcut → the blank-tile filter

The first version of the tiles had a hidden bias. **25.3 % of `good` tiles were mostly white
background, against only 3.2 % of `defect` tiles**, because defects sit on rubber, not on the
background. A model could score well just by learning "white means good", without ever looking at
the rubber. (It's like testing a proximity sensor on an empty belt: a perfect score that means nothing.)

The fix, `is_blank()` in `prepare_data.py`, drops any tile, from **both** classes, that is more than
50 % near-white or almost one flat colour (pixel standard deviation < 5):

| Share of tiles that are mostly white | Before filter | After filter |
|---|---|---|
| `good` tiles | 25.3 % | **0.1 %** |
| `defect` tiles | 3.2 % | **0.0 %** |

### 4.3 Problem: fair testing → balance and split by photo

- **Balanced classes:** in each photo, we keep a random sample of `good` tiles equal to the number of
  `defect` tiles. Otherwise the model could reach high accuracy just by always saying "good".
- **Split by photo, not by tile:** all tiles from one photo go to the same split (70 % train, 15 %
  validation, 15 % test). If tiles from one photo were in both train and test, the model would be
  tested on surfaces it had already seen, and the score would be too optimistic.
- **Subset:** 6,000 randomly chosen photos (fixed seed) gave 29,880 tiles. An earlier model trained
  on 2,000 photos scored 86.0 % on the same test tiles; the 6,000-photo model scores 87.9 %, so it
  replaced it (see [docs/changelog.md](docs/changelog.md)).

![Tiles per split](docs/images/dataset.png)

---

## 5. The model and training

| Choice | What it means | Why |
|---|---|---|
| **ResNet18**, pretrained on ImageNet | An 18-layer convolutional neural network that already learned general vision (edges, textures) from 1.2 M photos | **Transfer learning**: like re-calibrating a sensor that already works instead of building one. It needs far less data. |
| New final layer, 2 outputs | Replaces the 1,000-class ImageNet output with `defect` / `good` | Fits our task |
| Input 224 × 224, ImageNet normalisation | Tiles are resized and colour-scaled the way the pretrained network expects | Same preprocessing in training, testing and the app |
| Augmentation: random crop, flips, ±30° rotation, brightness/contrast jitter | Random changes to each training image | The model learns the *defect*, not one exact photo; rubber surfaces look valid in any orientation |
| Class-weighted cross-entropy loss | Mistakes on the rarer class count more | Protection if classes are ever unbalanced |
| AdamW, learning rate 3e-4, cosine schedule, 15 epochs, batch 32 | Standard fine-tuning settings | Stable and fast; about 1–1.5 minutes per epoch for 20,824 tiles on an RTX 3050 (4 GB), using mixed precision and 2 image-loading workers |
| Keep the best validation epoch | Save the model only when validation accuracy improves | Prevents keeping an over-trained final epoch |

![Training curve](docs/images/training.png)

Validation accuracy rose from 84 % to 88 % and peaked at epoch 8; later epochs added nothing, so
epoch 8 was kept. More data or a detector would add more than more epochs (see section 10).

---

## 6. Results

### 6.1 Test set (4,818 tiles the model never saw)

![Confusion matrix](docs/images/confusion.png)

| | Precision | Recall | F1 |
|---|---|---|---|
| defect | 0.85 | **0.92** | 0.88 |
| good | 0.92 | 0.83 | 0.87 |
| **Accuracy** | | | **0.879** |

The model leans towards rejecting. For quality control this is the safer side: a wrongly rejected
good part costs a re-check, while an escaped defect reaches the customer.

### 6.2 Choosing the reject threshold

The model outputs a probability, and the threshold turns it into a decision. Moving the threshold
trades **defects caught** against **good parts thrown away**:

![Threshold trade-off](docs/images/threshold.png)

| Threshold | Defects caught | Good tiles rejected | When you'd use it |
|---|---|---|---|
| 10 % | 99.6 % | 54.9 % | safety-critical parts; humans re-check the rejects |
| 25 % | 97.9 % | 36.9 % | high-recall screening |
| **50 % (default)** | **92.3 %** | **16.6 %** | balanced |
| 75 % | 79.4 % | 7.1 % | low scrap, cheap parts |
| 90 % | 60.3 % | 3.4 % | flag only very obvious defects |

In the app, the **Reject threshold** slider changes this live.

### 6.3 Shortcut check: is it really looking at the rubber?

![Edge vs surface](docs/images/edge_vs_surface.png)

On plain rubber surface the accuracy is 87.4 %, close to the overall score. So the model mostly
learned from the rubber itself, not from whether background is visible. Edge tiles (≥ 30 %
background) are a little easier (90.8 %): a small leftover bias, noted honestly.

### 6.4 What the mistakes look like

![Mistakes](docs/images/mistakes.jpg)

- **Top row: missed defects.** Very faint specks and pits that are hard to see even for a person.
- **Bottom row: false rejects.** Several of these "good" tiles show visible specks or marks, probably
  defects the annotators did not box, or dust. Others are bright, glare-like strips near an edge,
  where lighting rather than the rubber misleads the model. Some "false rejects" may therefore be the
  model being right and the label being incomplete, a normal issue with real factory data.

---

## 7. The browser app

```powershell
.\.venv\Scripts\python.exe app.py      # then open http://127.0.0.1:8000
```

### Line view

- **Start / Pause, Step, Reset.** Step runs until the next item is inspected and then pauses.
  It's useful for explaining one decision at a time.
- **Belt speed** and **Reject threshold** sliders.
- **Live dashboard:** inspected, passed and rejected counts, live accuracy, check time, throughput,
  an outcomes panel (caught / escaped / false reject / correct pass), and a running-accuracy chart.
- **Inspection log** with a thumbnail of each tile, and **Export CSV** of every decision for
  analysis in Excel.
- Keyboard: <kbd>Space</kbd> start/pause, <kbd>S</kbd> step, <kbd>R</kbd> reset.

### Inspect-a-photo view

Drop any rubber surface photo (or click a bundled sample) to get a **defect heat map**. The photo is
first scaled so its longer side is 1280 px (the training scale), then covered with 160 px tiles; the
last row and column are aligned to the edge so no strip is missed. Every tile is coloured by its fault
probability, tiles at or above the threshold get a white border, and background tiles are hatched and
not judged. For the bundled samples, the **human-annotated defects** are drawn as blue boxes, so you
can compare the AI with the ground truth.

The part result uses **two thresholds**, because a photo has dozens of tiles and one false alarm
should not scrap a good part:

| Result | Rule |
|---|---|
| ✕ **REJECT** | at least one tile ≥ the part reject threshold (default 90 %) |
| 👁 **CHECK** | no tile reaches 90 %, but some are ≥ the suspicious-area threshold: a person should look |
| ✓ **PASS** | no tile reaches the suspicious-area threshold |

Click an entry in the *Suspicious areas* list to highlight that tile on the photo. Part-level accuracy
cannot be measured on IRuDD, because every photo in it contains a defect.

![Photo inspection view](docs/images/ui-photo.jpg)

### Design notes

- Dark industrial dashboard with green, amber and red status colours. The design system came from the
  UI/UX Pro Max skill (palette, Fira typography, dense layout).
- Status is **never shown by colour alone**: every decision also has an icon and a text label (✓ Pass, ✕ Reject, ⚠ False reject).
- Buttons are at least 44 px tall, keyboard-operable tabs and drop zone, visible focus rings, and
  `prefers-reduced-motion` is respected.
- **Works offline:** no CDN, no web fonts downloaded, no JavaScript framework. That matters for a
  demo on factory Wi-Fi.

### API (served by `app.py`, localhost only)

| Endpoint | Returns |
|---|---|
| `GET /api/info` | classes, device, number of test tiles, test-accuracy line, threshold curve (from `results/threshold.json`) |
| `GET /api/next` | next test tile (base64 JPEG), true label, class probabilities, inference ms |
| `POST /api/inspect` | body = image bytes (≤ 15 MB) → list of tiles (`x`, `y`, fault probability or `null` for background), annotated boxes if it's a demo photo |
| `GET /api/demo-photos` | list of bundled sample photos |

If the server stops, the page shows a red banner and keeps retrying; the line resumes by itself when
the server is back. `test_app.py` starts a real server on a free port and checks every endpoint.

---

## 8. Reproduce everything

```powershell
# 1. Environment (see requirements.txt)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Download IRuDD (3.3 GB). Needs a Kaggle API token in %USERPROFILE%\.kaggle\
.\.venv\Scripts\python.exe -m kaggle datasets download arashlagzian/irudd-industrial-rubber-defect-detection-dataset -p data\raw --unzip

# 3. Cut tiles (≈ 10 min, faster on an SSD), check the tile rules, train (≈ 20 min on an RTX 3050)
.\.venv\Scripts\python.exe prepare_data.py --raw data/raw/IRuDD --tile 160 --max-images 6000
.\.venv\Scripts\python.exe test_prepare.py
.\.venv\Scripts\python.exe test_app.py
.\.venv\Scripts\python.exe train.py --epochs 15

# 4. Charts for this README, then the app
.\.venv\Scripts\python.exe make_charts.py
.\.venv\Scripts\python.exe app.py
```

Look at `data/crops/samples.jpg` after step 3 to check the tiles by eye before you train.

`prepare_data.py` also supports the original crop mode for Roboflow-style datasets, where each box
becomes one picture (for example an O-ring dataset with `good` / `breakage` classes): run
`prepare_data.py --raw <folder>` without `--tile`.

---

## 9. Project structure

```
rubber-inspection-line/
├── app.py              # browser app backend: model + JSON API (stdlib web server)
├── web/                # browser app frontend: index.html, app.css, app.js (no framework)
├── prepare_data.py     # detection labels → classifier tiles (tile rule, blank filter, balance, split)
├── test_prepare.py     # self-checks for the tile rule and blank filter
├── train.py            # fine-tune ResNet18, save best model + metrics + history
├── test_app.py         # self-checks for tile placement and every API endpoint
├── make_charts.py      # regenerate the charts in docs/images/ and results/threshold.json
├── models/model.pt     # trained model (43 MB)
├── results/            # metrics.txt (test report), history.csv (per-epoch numbers), threshold.json
├── demo/               # 200 test tiles + 4 unseen photos with labels, so the app runs without the dataset
├── docs/               # project docs (how it works, decisions, usage, audit...) and images/
└── data/               # (not in git) raw dataset and generated tiles
```

---

## 10. Limitations and next steps

**Limitations**

- The belt, sensor and arm are simulated. Real hardware brings timing, lighting changes, motion blur
  and mechanical tolerances.
- The tile **classification** accuracy here is not comparable with the paper's **detection** scores
  (e.g. YOLOv8 mAP@50 96.5 %): they measure different things.
- IRuDD has no defect-free photos. `good` tiles come from clean areas of defective photos, so a
  defect the annotators missed becomes a wrong `good` label (label noise).
- All defect types share one label. The model says *that* there is a defect, not *which kind*.
- Trained on 6,000 of 20,828 photos from two production lines. Results on other products, cameras or
  lighting may differ.

**Next steps**

1. Train on all 20,828 photos and try a larger backbone or input size for the tiny defects.
2. Train a detector (e.g. YOLO) to draw boxes around each defect and compare with the paper.
3. Retrain or fine-tune on images of the target factory's own products.
4. Connect a real industrial camera and a real photo-eye trigger, then drive a real reject actuator
   (e.g. through a PLC or microcontroller output).
5. Choose the threshold from the real costs of scrap versus escaped defects.

---

## 11. Glossary

| Term | Plain meaning |
|---|---|
| Classifier | A model that gives one label to a whole picture |
| Detector | A model that draws a box around each object in a picture |
| Tile | A small square cut from a larger photo |
| Transfer learning / fine-tuning | Start from a model already trained on general photos, then train it a little on your own images |
| Epoch | One pass through all training images |
| Validation set | Images used during training to pick the best version of the model |
| Test set | Images used once, at the end, for an honest score |
| Confusion matrix | Table of true class against predicted class; off-diagonal cells are mistakes |
| Precision | Of the tiles the model rejected, how many really had a defect |
| Recall | Of the tiles that really had a defect, how many the model caught |
| Threshold | The probability above which a tile is rejected |
| Label noise | Wrong or missing labels in the training data |

---

## 12. Credits and licence

- **Code:** MIT licence, © 2026 Muhammad Hafiz Hamzah. See [LICENSE](LICENSE).
- **Data:** IRuDD by A. Lagzian, S. Mollaee, L. Shahi and H. Beigy, *"IRuDD: A Large-Scale Real-World
  Dataset for Industrial Rubber Defect Detection"*, IEEE ICECCME 2026.
  [Kaggle](https://www.kaggle.com/datasets/arashlagzian/irudd-industrial-rubber-defect-detection-dataset) ·
  [GitHub](https://github.com/arashlagzian/IRuDD---ICECCME-IEEE-2026). Licensed **CC BY 4.0**. The
  demo tiles, demo photos, sample sheets and the trained model in this repo are derived from IRuDD
  under that licence.
- **Pretrained weights:** torchvision ResNet18 (ImageNet).
