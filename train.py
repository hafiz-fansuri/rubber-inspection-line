"""Step 2: fine-tune a pretrained image classifier on the cropped rubber images.

"Pretrained" = ResNet18 already learned general vision (edges, textures, shapes) from
ImageNet's 1.2 million photos. We replace its final layer with one that outputs our
classes and train briefly on rubber images - like re-calibrating a sensor that already
works, instead of building one from scratch.

Usage:  python train.py            (options: --epochs 15 --data data/crops --model models/model.pt)
Output: models/model.pt  and  results/metrics.txt (accuracy + confusion matrix on unseen test images)
"""
import argparse
import os
import time
from pathlib import Path

import torch
from torch import nn
from torchvision import datasets, models, transforms
from sklearn.metrics import classification_report, confusion_matrix

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet colour statistics

# Same preprocessing is used by app.py, so the simulator sees images exactly as in testing.
EVAL_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
# Training adds random changes (rotation, flips, lighting) so the model learns the
# fault, not the exact photo. O-rings and seals look the same when rotated.
TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(30),
    transforms.ColorJitter(0.3, 0.3, 0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def build_model(n_classes):
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            ps += model(x.to(device)).argmax(1).cpu().tolist()
            ys += y.tolist()
    return ys, ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/crops")
    ap.add_argument("--model", default="models/model.pt")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--good-class", default=None, help="name of the 'no defect' class (auto: contains 'good')")
    args = ap.parse_args()
    data = Path(args.data)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    train_ds = datasets.ImageFolder(data / "train", TRAIN_TF)
    val_ds = datasets.ImageFolder(data / "val", EVAL_TF)
    test_ds = datasets.ImageFolder(data / "test", EVAL_TF)
    classes = train_ds.classes
    assert val_ds.classes == classes == test_ds.classes, "every split needs the same class folders"
    good = args.good_class or next((c for c in classes if "good" in c.lower()), None)
    if good not in classes:
        raise SystemExit(f"Can't tell which class means 'good'. Classes: {classes}. Use --good-class.")
    print(f"Classes: {classes}   (good = '{good}')")

    # Worker processes decode/augment JPEGs in parallel so the GPU isn't left waiting on one CPU core.
    # Only for training, and only 2: on Windows each worker loads its own copy of PyTorch (~1.5 GB RAM).
    workers = min(2, os.cpu_count() or 1)
    loader = lambda ds, shuffle, n: torch.utils.data.DataLoader(
        ds, args.batch, shuffle=shuffle, num_workers=n, pin_memory=device == "cuda", persistent_workers=n > 0)
    train_dl, val_dl, test_dl = loader(train_ds, True, workers), loader(val_ds, False, 0), loader(test_ds, False, 0)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)  # downloads ~45 MB once
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.to(device)

    # If one class has far fewer pictures, give its mistakes more weight so the model
    # doesn't just learn "always say the common class".
    counts = torch.bincount(torch.tensor(train_ds.targets), minlength=len(classes)).float()
    weights = (counts.sum() / (len(classes) * counts.clamp(min=1))).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    best_acc, out = -1.0, Path(args.model)
    out.parent.mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    history = ["epoch,train_loss,val_acc"]
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total_loss = time.time(), 0.0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad()
            # Mixed precision: most maths in 16-bit on the GPU (faster), scaler keeps small gradients from vanishing.
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total_loss += loss.item() * len(y)
        sched.step()
        ys, ps = evaluate(model, val_dl, device)
        acc = sum(a == b for a, b in zip(ys, ps)) / max(1, len(ys))
        mark = ""
        if acc > best_acc:  # keep the version that does best on the validation set
            best_acc, mark = acc, "  <- saved"
            torch.save({"state_dict": model.state_dict(), "classes": classes, "good": good}, out)
        print(f"epoch {epoch:2d}  loss {total_loss / len(train_ds):.3f}  "
              f"val acc {acc:.1%}  ({time.time() - t0:.0f}s){mark}")
        history.append(f"{epoch},{total_loss / len(train_ds):.4f},{acc:.4f}")
        Path("results/history.csv").write_text("\n".join(history) + "\n")  # for make_charts.py

    # Final, honest score: the best model on test images it has never seen.
    ckpt = torch.load(out, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    ys, ps = evaluate(model, test_dl, device)
    acc = sum(a == b for a, b in zip(ys, ps)) / max(1, len(ys))
    cm = confusion_matrix(ys, ps, labels=range(len(classes)))
    lines = [
        f"Test accuracy: {acc:.1%}  ({sum(a == b for a, b in zip(ys, ps))}/{len(ys)} unseen images)",
        "",
        "Confusion matrix (rows = true class, columns = predicted class):",
        " " * 16 + "".join(f"{c[:12]:>14}" for c in classes),
        *[f"{c[:14]:<16}" + "".join(f"{v:>14}" for v in row) for c, row in zip(classes, cm)],
        "",
        classification_report(ys, ps, labels=range(len(classes)), target_names=classes, zero_division=0),
    ]
    Path("results/metrics.txt").write_text("\n".join(lines))
    print("\n" + "\n".join(lines))
    print(f"Model -> {out}   Metrics -> results/metrics.txt")


if __name__ == "__main__":
    main()
