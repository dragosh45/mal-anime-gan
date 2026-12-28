"""Audit an image ZIP without extracting paths. Keep one RGB sample per pixel hash."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
import torch

SEED = 28


def decode(raw):
    with Image.open(io.BytesIO(raw)) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        size = f"{rgb.width}x{rgb.height}"
        rgb = rgb.resize((64, 64), Image.Resampling.BILINEAR)
        pixels = np.array(rgb)
    return pixels, size


def fingerprint(pixels):
    return hashlib.sha256(pixels.tobytes()).hexdigest()


def difference_hash(pixels):
    small = Image.fromarray(pixels).convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    gray = np.asarray(small)
    return np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes().hex()


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def prepare(archive, output):
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    rows, unique, sizes = [], {}, Counter()
    with ZipFile(archive) as z:
        for i, member in enumerate(z.infolist()):
            if member.is_dir():
                continue
            row = dict(index=i, name=member.filename, size="", sha256="", dhash="", status="", split="")
            rows.append(row)
            if Path(member.filename).suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                row["status"] = "other"
                continue
            try:
                pixels, size = decode(z.read(member))
            except (OSError, ValueError, Image.DecompressionBombError):
                row["status"] = "corrupt"
                continue
            sizes[size] += 1
            key = fingerprint(pixels)
            row.update(sha256=key, dhash=difference_hash(pixels), size=size, status="duplicate" if key in unique else "keep")
            unique.setdefault(key, row)
    groups = {}
    for key in sorted(unique):
        groups.setdefault(unique[key]["dhash"], []).append(key)
    ordered = sorted(groups, key=lambda k: hashlib.sha256(f"{SEED}:{k}".encode()).digest())
    keys = [key for group in ordered for key in groups[group]]
    if len(keys) < 10:
        raise ValueError("Need at least ten unique, readable images for three splits")
    output.mkdir(parents=True, exist_ok=True)
    counts = {}
    a, b = 8 * len(keys) // 10, 9 * len(keys) // 10
    if len(groups) < 3:
        raise ValueError("Too few distinct perceptual groups")
    boundaries = np.cumsum([len(groups[g]) for g in ordered])[:-1].tolist()
    a = min(boundaries[:-1], key=lambda n: abs(n-a))
    b = min((n for n in boundaries if n>a), key=lambda n: abs(n-b))
    for name, subset in [("train", keys[:a]), ("validation", keys[a:b]), ("test", keys[b:])]:
        counts[name] = len(subset)
        for key in subset:
            unique[key]["split"] = name
        write_csv(output / f"{name}.csv", [unique[k] for k in subset])
    for row in rows:
        if row["sha256"]:
            row["split"] = unique[row["sha256"]]["split"]
    write_csv(output / "audit.csv", rows)
    summary = dict(archive_sha256=digest, seed=SEED, files=len(rows), groups=len(groups), sizes=dict(sizes),
                   status=dict(Counter(r["status"] for r in rows)), splits=counts)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


class TrainingImages(torch.utils.data.Dataset):
    """Single-process loader. Validation and test pixels never enter training."""
    def __init__(self, archive, manifests):
        self.zip = ZipFile(archive)
        self.members = self.zip.infolist()
        with (manifests / "train.csv").open() as stream:
            self.rows = list(csv.DictReader(stream))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        pixels, _ = decode(self.zip.read(self.members[int(row["index"])]))
        if row["split"] != "train" or fingerprint(pixels) != row["sha256"]:
            raise ValueError("Training manifest and ZIP disagree")
        return torch.from_numpy(pixels).permute(2, 0, 1).float().div_(127.5).sub_(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.archive, args.output), indent=2))
