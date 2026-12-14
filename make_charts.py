"""Make the README charts in docs/ from the trained model and the test tiles.

Usage:  python make_charts.py          (needs models/model.pt, results/history.csv, data/crops)
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix

from train import EVAL_TF, build_model

DOCS, DATA = Path("docs/images"), Path("data/crops")
BLUE, ORANGE, GREY = "#2563EB", "#EA580C", "#64748B"  # colour-blind-safe pair
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def predict_test():
    """P(fault) for every test tile, its true class index, and whether it's an edge tile."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load("models/model.pt", map_location=device)
    classes, gi = ckpt["classes"], ckpt["classes"].index(ckpt["good"])
    model = build_model(len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    rows = []
    for ci, c in enumerate(classes):
        files = sorted((DATA / "test" / c).glob("*.jpg"))
        for i in range(0, len(files), 64):
            ims = [Image.open(f).convert("RGB") for f in files[i:i + 64]]
            with torch.no_grad():
                p = torch.softmax(model(torch.stack([EVAL_TF(im) for im in ims]).to(device)), 1)[:, gi]
            for im, pg, f in zip(ims, p.tolist(), files[i:i + 64]):
                h = im.convert("L").histogram()
                rows.append({"p_fault": 1 - pg, "faulty": ci != gi, "edge": sum(h[231:]) >= 0.3 * sum(h),
                             "file": f})
    return rows


def training_curve():
    hist = list(csv.DictReader(open("results/history.csv")))
    ep = [int(r["epoch"]) for r in hist]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(ep, [float(r["train_loss"]) for r in hist], "o-", color=ORANGE, label="training loss")
    ax.set_xlabel("epoch"); ax.set_ylabel("training loss", color=ORANGE)
    ax2 = ax.twinx()
    ax2.plot(ep, [100 * float(r["val_acc"]) for r in hist], "s-", color=BLUE, label="validation accuracy")
    ax2.set_ylabel("validation accuracy (%)", color=BLUE); ax2.spines["top"].set_visible(False)
    best = max(hist, key=lambda r: float(r["val_acc"]))
    ax2.annotate(f"best {100 * float(best['val_acc']):.1f}% (saved)", (int(best["epoch"]), 100 * float(best["val_acc"])),
                 xytext=(-110, -30), textcoords="offset points", arrowprops={"arrowstyle": "->", "color": GREY})
    ax.set_title("Training: loss falls, validation accuracy rises then levels off")
    fig.tight_layout(); fig.savefig(DOCS / "training.png"); plt.close(fig)


def confusion(rows):
    y = [r["faulty"] for r in rows]
    yhat = [r["p_fault"] >= 0.5 for r in rows]
    cm = confusion_matrix(y, yhat, labels=[True, False])
    names = ["defect", "good"]
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum():.0%})", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
    ax.set_xticks([0, 1], [f"predicted\n{n}" for n in names]); ax.set_yticks([0, 1], [f"true {n}" for n in names])
    ax.set_title(f"Test set: {len(rows)} unseen tiles, threshold 50%")
    for s in ax.spines.values(): s.set_visible(False)
    fig.tight_layout(); fig.savefig(DOCS / "confusion.png"); plt.close(fig)


def threshold_tradeoff(rows):
    ts = [t / 100 for t in range(5, 96, 5)]
    faulty = [r for r in rows if r["faulty"]]
    good = [r for r in rows if not r["faulty"]]
    caught = [100 * sum(r["p_fault"] >= t for r in faulty) / len(faulty) for t in ts]
    false_rej = [100 * sum(r["p_fault"] >= t for r in good) / len(good) for t in ts]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot([100 * t for t in ts], caught, "o-", color=BLUE, label="defects caught (recall)")
    ax.plot([100 * t for t in ts], false_rej, "s--", color=ORANGE, label="good parts rejected")
    ax.axvline(50, color=GREY, lw=1, ls=":"); ax.text(51, 5, "default 50%", color=GREY)
    ax.set_xlabel("reject threshold: reject if P(fault) ≥ this (%)"); ax.set_ylabel("% of test tiles")
    ax.set_ylim(0, 102); ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.62, 0.5))
    ax.set_title("Threshold trade-off: defects caught vs good parts rejected")
    fig.tight_layout(); fig.savefig(DOCS / "threshold.png"); plt.close(fig)
    return list(zip(ts, caught, false_rej))


def dataset_bars():
    splits, classes = ["train", "val", "test"], ["defect", "good"]
    counts = {c: [len(list((DATA / s / c).glob("*.jpg"))) for s in splits] for c in classes}
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    for k, (c, col) in enumerate(zip(classes, [ORANGE, BLUE])):
        bars = ax.bar([i + (k - 0.5) * 0.38 for i in range(3)], counts[c], 0.38, color=col, label=c)
        ax.bar_label(bars, fontsize=9)
    ax.set_xticks(range(3), splits); ax.set_ylabel("tiles"); ax.legend(frameon=False)
    ax.set_title("Tiles per split (balanced per photo, split by photo)")
    fig.tight_layout(); fig.savefig(DOCS / "dataset.png"); plt.close(fig)
    return counts


def edge_vs_surface(rows):
    groups = {"surface tiles": [r for r in rows if not r["edge"]], "edge tiles\n(≥30% background)": [r for r in rows if r["edge"]]}
    accs = {k: 100 * sum((r["p_fault"] >= 0.5) == r["faulty"] for r in v) / len(v) for k, v in groups.items()}
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    bars = ax.barh(list(accs), list(accs.values()), color=[BLUE, GREY])
    ax.bar_label(bars, [f"{v:.1f}%  (n={len(groups[k])})" for k, v in accs.items()], padding=4)
    ax.set_xlim(0, 135); ax.set_xticks(range(0, 101, 25)); ax.set_xlabel("test accuracy (%)")
    ax.set_title("Shortcut check: accuracy on plain surface vs edge tiles")
    fig.tight_layout(); fig.savefig(DOCS / "edge_vs_surface.png"); plt.close(fig)
    return accs


def mistakes(rows):
    """Row 1: defects the model missed. Row 2: good tiles it rejected. Most confident first."""
    missed = sorted([r for r in rows if r["faulty"] and r["p_fault"] < 0.5], key=lambda r: r["p_fault"])[:8]
    false = sorted([r for r in rows if not r["faulty"] and r["p_fault"] >= 0.5], key=lambda r: -r["p_fault"])[:8]
    sheet = Image.new("RGB", (8 * 128, 256), "white")
    for row, group in enumerate([missed, false]):
        for col, r in enumerate(group):
            sheet.paste(Image.open(r["file"]).convert("RGB").resize((128, 128)), (col * 128, row * 128))
    sheet.save(DOCS / "mistakes.jpg", quality=90)


def main():
    DOCS.mkdir(parents=True, exist_ok=True)
    rows = predict_test()
    training_curve()
    confusion(rows)
    trade = threshold_tradeoff(rows)
    # The app reads this to show "at this threshold: catches X%, rejects Y% of good parts".
    Path("results/threshold.json").write_text(json.dumps(
        {f"{round(t * 100)}": [round(c, 1), round(f, 1)] for t, c, f in trade}))
    counts = dataset_bars()
    accs = edge_vs_surface(rows)
    mistakes(rows)
    Image.open(DATA / "samples.jpg").save(DOCS / "samples.jpg", quality=90)
    print("tiles per split:", counts)
    print("edge vs surface:", {k.split(chr(10))[0]: round(v, 1) for k, v in accs.items()})
    print("threshold  caught%  good-rejected%")
    for t, c, f in trade:
        print(f"  {t:.2f}     {c:5.1f}     {f:5.1f}")
    print(f"Charts -> {DOCS}/")


if __name__ == "__main__":
    main()
