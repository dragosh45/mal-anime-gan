"""Generate a private, side-balanced visual check from saved epoch-30 models."""
from collections import Counter
import json
from pathlib import Path
import secrets
import subprocess

import torch

from diagnose_quality import levels
from train_baseline import baseline_state, digest
from train_resize import run_folder
from verify_resize import rgb_save

WORK = Path("runs/clarity-pairs")
SEEDS = (28, 128)
ARMS = ("C", "C-R")
INPUT_SEED = 2819018


def review_order(path):
    """Reuse the local order so a reviewer can resume using the same pair IDs."""
    if not path.exists():
        rng = secrets.SystemRandom()
        rows = []
        for page in range(4):
            group = []
            for seed in SEEDS:
                sides = ["C", "C", "C-R", "C-R"]
                rng.shuffle(sides)
                for offset, left in enumerate(sides):
                    group.append(dict(seed=seed, index=4*page+offset, left=left))
            rng.shuffle(group)
            rows.extend(group)
        with path.open("x") as stream:
            json.dump(dict(input_seed=INPUT_SEED, pairs=rows), stream, indent=2)
    key = json.loads(path.read_text())
    rows = key["pairs"]
    expected = Counter((s, i) for s in SEEDS for i in range(16))
    if (key["input_seed"] != INPUT_SEED or
            Counter((r["seed"], r["index"]) for r in rows) != expected):
        raise ValueError("Unexpected or repeated review inputs")
    balance = Counter({(s, a): 2 for s in SEEDS for a in ARMS})
    for start in range(0, 32, 8):
        if Counter((r["seed"], r["left"]) for r in rows[start:start+8]) != balance:
            raise ValueError("Unbalanced page in saved review key")
    return rows


@torch.inference_mode()
def generate():
    torch.set_num_threads(1)
    summary = json.loads(Path("results/resize-30/summary.json").read_text())
    inputs = torch.randn(32, 32, 1, 1, generator=torch.Generator().manual_seed(INPUT_SEED))
    outputs = {}
    for seed, batch in zip(SEEDS, inputs.chunk(2), strict=True):
        for arm in ARMS:
            checkpoint = run_folder(Path("runs"), arm, seed) / "epoch-30.pt"
            if digest(checkpoint) != summary[f"{arm}-{seed}"]["checkpoint_sha256"]:
                raise ValueError("Checkpoint does not match the reviewed run")
            saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
            model = baseline_state(True, resize=arm == "C-R")[0]
            model.load_state_dict(saved["states"][0])
            pixels = model.eval()(batch)
            if pixels.shape != (16, 3, 64, 64) or not torch.isfinite(pixels).all():
                raise ValueError("Invalid generator output")
            outputs[seed, arm] = levels(pixels)
    return outputs


def build():
    WORK.mkdir(parents=True, exist_ok=True)
    order = review_order(WORK / "key.json")
    outputs = generate()
    for number, row in enumerate(order, 1):
        for arm in ARMS:
            side = "l" if arm == row["left"] else "r"
            rgb_save(outputs[row["seed"], arm][row["index"]], WORK / f"{number:02}-{side}.png")
    subprocess.run(["typst", "compile", "--root", ".", "docs/deliverables/clarity_pairs.typ",
                    str(WORK / "compare.pdf")], check=True)


if __name__ == "__main__":
    build()
