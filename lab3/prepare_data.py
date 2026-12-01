"""Download real MNIST/USPS images and collect fixed, disjoint splits."""
import bz2
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import urllib.error
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MNIST = "https://ossci-datasets.s3.amazonaws.com/mnist/"
USPS = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/usps.t.bz2"


def download(url):
    path = DATA / "raw" / url.rsplit("/", 1)[-1]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"Downloading {url}", flush=True)
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                payload = response.read()
        except urllib.error.URLError:
            # Windows curl uses the OS certificate store, which can resolve
            # intermediate certificates missing from an HTTPS server's chain.
            # Certificate verification remains enabled (no --insecure).
            print("urllib failed; retrying with system curl", flush=True)
            payload = subprocess.run(
                ["curl.exe" if os.name == "nt" else "curl", "--fail", "--location",
                 "--silent", "--show-error", "--max-time", "120", url],
                check=True, capture_output=True,
            ).stdout
        path.write_bytes(payload)
    return path


def prepare():
    image_file = download(MNIST + "train-images-idx3-ubyte.gz")
    label_file = download(MNIST + "train-labels-idx1-ubyte.gz")
    usps_file = download(USPS)
    images_raw = gzip.decompress(image_file.read_bytes())
    labels_raw = gzip.decompress(label_file.read_bytes())
    assert struct.unpack(">4I", images_raw[:16]) == (2051, 60000, 28, 28)
    assert struct.unpack(">2I", labels_raw[:8]) == (2049, 60000)
    images = np.frombuffer(images_raw, dtype=np.uint8, offset=16).reshape(-1, 28, 28)
    labels = np.frombuffer(labels_raw, dtype=np.uint8, offset=8)
    rng = np.random.default_rng(42)
    parts = {"train": [], "val": []}
    for digit in range(10):
        indices = rng.permutation(np.flatnonzero(labels == digit))
        parts["train"].extend(indices[:1200].tolist())
        parts["val"].extend(indices[1200:1500].tolist())
    manifest = []
    for split, indices in parts.items():
        rng.shuffle(indices)
        np.savez_compressed(DATA / f"{split}.npz", images=images[indices], labels=labels[indices])
        for local, index in enumerate(indices):
            manifest.append(dict(split=split, source="MNIST training", source_index=index,
                                 label=int(labels[index]), path=f"{split}.npz:{local}",
                                 sha256=hashlib.sha256(images[index].tobytes()).hexdigest()))
    candidates = {digit: [] for digit in range(10)}
    for index, line in enumerate(bz2.decompress(usps_file.read_bytes()).decode().splitlines()):
        fields = line.split()
        # LIBSVM maps original digits 0..9 to labels 1..10.
        digit = int(float(fields[0])) - 1
        vector = np.full(256, -1.0, dtype=np.float32)
        for field in fields[1:]:
            position, value = field.split(":")
            vector[int(position) - 1] = float(value)
        array = np.rint((vector.reshape(16, 16) + 1) * 127.5).clip(0, 255).astype(np.uint8)
        candidates[digit].append((index, array))
    for digit in range(10):
        selected = rng.choice(len(candidates[digit]), 15, replace=False)
        folder = DATA / "test" / str(digit)
        folder.mkdir(parents=True, exist_ok=True)
        for number, chosen in enumerate(selected):
            index, array = candidates[digit][chosen]
            path = folder / f"usps_{index:04d}.png"
            Image.fromarray(array).save(path)
            manifest.append(dict(split="test", source="USPS test", source_index=index, label=digit,
                                 path=path.relative_to(DATA).as_posix(),
                                 sha256=hashlib.sha256(array.tobytes()).hexdigest()))
    # A contact sheet of every collected test image, before network preprocessing.
    sheet = Image.new("RGB", (1000, 15 * 100), "white")
    draw = ImageDraw.Draw(sheet)
    for digit in range(10):
        rows = [row for row in manifest if row["split"] == "test" and row["label"] == digit]
        for number, row in enumerate(rows):
            with Image.open(DATA / row["path"]) as image:
                sheet.paste(image.resize((64, 64), Image.Resampling.NEAREST).convert("RGB"),
                            (digit * 100 + 18, number * 100))
            draw.text((digit * 100 + 5, number * 100 + 68), f"{digit}: #{row['source_index']}", fill="black")
    (ROOT / "results").mkdir(exist_ok=True)
    sheet.save(ROOT / "results" / "test_collection.png")
    with (DATA / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    sources = {path.name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
               for path in [image_file, label_file, usps_file]}
    (DATA / "sources.json").write_text(json.dumps({"seed": 42, "urls": [MNIST + image_file.name, MNIST + label_file.name, USPS],
                                                  "archives": sources}, indent=2) + "\n")
    print("Prepared: train=12000, val=3000, test=150 (15 real USPS images per digit).")


if __name__ == "__main__":
    prepare()
