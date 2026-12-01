"""Train, evaluate, audit data, or classify one real handwritten digit."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import time

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".cache" / "matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import DigitCNN, preprocess

ROOT = Path(__file__).resolve().parent
DATA, RESULTS = ROOT / "data", ROOT / "results"
CHECKPOINT = RESULTS / "best_model.pt"


def read_manifest():
    with (DATA / "manifest.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def audit():
    rows = read_manifest()
    arrays = {}
    for split in ("train", "val"):
        with np.load(DATA / f"{split}.npz") as archive:
            arrays[split] = {key: archive[key] for key in ("images", "labels")}
    seen = {}
    counts = {split: [0] * 10 for split in ("train", "val", "test")}
    identities = set()
    for row in rows:
        split, label = row["split"], int(row["label"])
        assert 0 <= label <= 9
        identity = (row["source"], row["source_index"])
        assert identity not in identities, f"Repeated source image: {identity}"
        identities.add(identity)
        if split == "test":
            with Image.open(DATA / row["path"]) as image:
                array = np.asarray(image.convert("L"))
                assert array.shape == (16, 16)
        else:
            index = int(row["path"].split(":")[1])
            array = arrays[split]["images"][index]
            assert int(arrays[split]["labels"][index]) == label
        digest = hashlib.sha256(array.tobytes()).hexdigest()
        assert digest == row["sha256"], f"Changed image: {row['path']}"
        assert digest not in seen or seen[digest] == split, "Image leaked between splits"
        seen[digest] = split
        counts[split][label] += 1
    assert counts == {"train": [1200] * 10, "val": [300] * 10, "test": [15] * 10}, counts
    assert len(list((DATA / "test").rglob("*.png"))) == 150
    print("Data audit passed: hashes, source IDs, labels, split sizes, no cross-split duplicates.")
    return counts


def load_split(split):
    if split == "test":
        rows = [row for row in read_manifest() if row["split"] == "test"]
        images, labels = [], []
        for row in rows:
            with Image.open(DATA / row["path"]) as image:
                images.append(preprocess(image))
            labels.append(int(row["label"]))
    else:
        with np.load(DATA / f"{split}.npz") as archive:
            images = [preprocess(Image.fromarray(array)) for array in archive["images"]]
            labels = archive["labels"].copy()
    return TensorDataset(torch.from_numpy(np.stack(images)), torch.tensor(labels, dtype=torch.long))


@torch.inference_mode()
def evaluate(model, dataset):
    model.eval()
    total_loss, targets, predictions, probabilities = 0.0, [], [], []
    for images, labels in DataLoader(dataset, batch_size=256):
        logits = model(images)
        total_loss += nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        targets.extend(labels.tolist())
        predictions.extend(logits.argmax(1).tolist())
        probabilities.extend(logits.softmax(1).max(1).values.tolist())
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (targets, predictions), 1)
    tp = np.diag(matrix)
    precision = tp / np.maximum(matrix.sum(0), 1)
    recall = tp / np.maximum(matrix.sum(1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    metrics = {"count": len(dataset), "loss": total_loss / len(dataset),
               "accuracy": float(tp.sum() / len(dataset)), "macro_f1": float(f1.mean()),
               "confusion_matrix": matrix.tolist(),
               "per_class": [{"digit": k, "precision": float(precision[k]),
                              "recall": float(recall[k]), "f1": float(f1[k]),
                              "support": int(matrix[k].sum())} for k in range(10)]}
    return metrics, predictions, probabilities


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def plot_matrix(matrix, name):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matrix, cmap="Blues")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(matrix[i][j]), ha="center", va="center", fontsize=8,
                    color="white" if matrix[i][j] > np.max(matrix) / 2 else "black")
    ax.set(xticks=range(10), yticks=range(10), xlabel="Predicted digit", ylabel="True digit", title=name)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(RESULTS / f"{name}_confusion.png", dpi=140)
    plt.close(fig)


def plot_examples(dataset, predictions, split, errors=False):
    targets = dataset.tensors[1].numpy()
    if errors:
        indices = np.flatnonzero(np.asarray(predictions) != targets)
    else:
        by_class = [np.flatnonzero(targets == digit)[:3] for digit in range(10)]
        indices = [group[row] for row in range(3) for group in by_class if len(group) > row]
    indices = indices[:30]
    fig, axes = plt.subplots(3, 10, figsize=(14, 5))
    for ax in axes.flat:
        ax.axis("off")
    for ax, index in zip(axes.flat, indices):
        ax.imshow(dataset[index][0][0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"true {targets[index]} / pred {predictions[index]}", fontsize=8,
                     color="green" if targets[index] == predictions[index] else "red")
    fig.suptitle(f"{split}: {'mistakes' if errors else 'predictions'} ({len(indices)} shown)")
    fig.tight_layout()
    fig.savefig(RESULTS / f"{split}_{'errors' if errors else 'predictions'}.png", dpi=140)
    plt.close(fig)


def test_model(model):
    dataset = load_split("test")
    metrics, predictions, probabilities = evaluate(model, dataset)
    save_json(RESULTS / "test_metrics.json", metrics)
    rows = [row for row in read_manifest() if row["split"] == "test"]
    with (RESULTS / "test_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["path", "true_label", "predicted_label", "confidence", "correct"])
        for row, prediction, probability in zip(rows, predictions, probabilities):
            writer.writerow([row["path"], row["label"], prediction, probability, int(prediction == int(row["label"]))])
    plot_matrix(metrics["confusion_matrix"], "test")
    plot_examples(dataset, predictions, "test")
    plot_examples(dataset, predictions, "test", errors=True)
    print(f"USPS test: accuracy={metrics['accuracy']:.4f}, macro-F1={metrics['macro_f1']:.4f}")
    return metrics


def train(args):
    audit()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    RESULTS.mkdir(exist_ok=True)
    train_set, val_set = load_split("train"), load_split("val")
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    model = DigitCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history, best_loss, best_epoch = [], float("inf"), 0
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for images, labels in loader:
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
        # Train and validation metrics measured in the same eval mode, without dropout.
        train_metrics, _, _ = evaluate(model, train_set)
        val_metrics, _, _ = evaluate(model, val_set)
        row = {"epoch": epoch, "train_loss": train_metrics["loss"], "val_loss": val_metrics["loss"],
               "train_accuracy": train_metrics["accuracy"], "val_accuracy": val_metrics["accuracy"]}
        history.append(row)
        print(f"Epoch {epoch:02d}: train loss={row['train_loss']:.4f} acc={row['train_accuracy']:.4f}; "
              f"val loss={row['val_loss']:.4f} acc={row['val_accuracy']:.4f}", flush=True)
        if val_metrics["loss"] < best_loss:
            best_loss, best_epoch = val_metrics["loss"], epoch
            torch.save({"state_dict": model.state_dict(), "epoch": epoch,
                        "config": vars(args), "classes": list(range(10))}, CHECKPOINT)
    seconds = time.perf_counter() - start
    with (RESULTS / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in zip(axes, ("loss", "accuracy")):
        for split in ("train", "val"):
            ax.plot([row["epoch"] for row in history], [row[f"{split}_{metric}"] for row in history], label=split)
        ax.axvline(best_epoch, linestyle="--", color="gray", label="best val loss")
        ax.set(xlabel="Epoch", ylabel=metric, title=metric)
        ax.legend()
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(RESULTS / "learning_curves.png", dpi=150)
    plt.close(fig)
    model = load_model()
    selected = {}
    for split, dataset in (("train", train_set), ("val", val_set)):
        metrics, predictions, _ = evaluate(model, dataset)
        selected[split] = metrics
        save_json(RESULTS / f"{split}_metrics.json", metrics)
        if split == "val":
            plot_matrix(metrics["confusion_matrix"], split)
            plot_examples(dataset, predictions, split)
    # The test set is read for evaluation only after checkpoint selection is complete.
    selected["test"] = test_model(model)
    save_json(RESULTS / "run.json", {"config": vars(args), "best_epoch": best_epoch,
              "training_seconds": seconds, "parameters": sum(p.numel() for p in model.parameters()),
              "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
              "device": "cpu", "threads": torch.get_num_threads(), "metrics": selected})
    print(f"Best epoch: {best_epoch}; training: {seconds:.1f}s; saved to {RESULTS}")


def load_model():
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = DigitCNN()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train_parser = sub.add_parser("train")
    train_parser.add_argument("--epochs", type=int, default=12)
    train_parser.add_argument("--batch-size", type=int, default=128)
    train_parser.add_argument("--lr", type=float, default=0.001)
    train_parser.add_argument("--seed", type=int, default=42)
    sub.add_parser("test")
    sub.add_parser("check-data")
    predict = sub.add_parser("predict")
    predict.add_argument("image", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.command == "train":
        if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
            parser.error("epochs, batch-size and lr must be positive")
        train(args)
    elif args.command == "check-data":
        audit()
    elif args.command == "test":
        audit()
        RESULTS.mkdir(exist_ok=True)
        test_model(load_model())
    else:
        with Image.open(args.image) as image:
            tensor = torch.from_numpy(preprocess(image))[None]
        with torch.inference_mode():
            probabilities = load_model()(tensor).softmax(1)[0]
        print(json.dumps({"digit": int(probabilities.argmax()), "confidence": float(probabilities.max()),
                          "probabilities": probabilities.tolist()}, indent=2))


if __name__ == "__main__":
    main()
