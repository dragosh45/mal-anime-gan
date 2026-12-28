"""Paired output-layer comparison, with and without translations."""
import argparse
from pathlib import Path
import json

from train_baseline import train, digest
from train_quality import Translations

ARMS = ("A-BN", "C", "R", "C-R")
SEEDS = (28, 128)


def run_folder(root, arm, seed):
    if arm not in ARMS or seed not in SEEDS:
        raise ValueError("Unknown model or training seed")
    if seed == 28 and arm in ("A-BN", "C"):
        return root / {"A-BN": "baseline-bn-30", "C": "quality-C-30"}[arm]
    return root / f"resize-{arm}-s{seed}"


def fit_resize(archive, manifests, root, arm, seed, resume=False, epochs=30):
    folder = run_folder(root, arm, seed)
    return train(archive, manifests, folder, epochs=epochs, resume=resume,
                 normalize=True, seed=seed, resize=arm in ("R", "C-R"),
                 trial=Translations(seed) if arm in ("C", "C-R") else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    archive, manifests = Path("data/anime-faces-v1.zip"), Path("data/grouped")
    ref = json.loads(Path("results/baseline-30/A-BN/config.json").read_text())
    if (digest(archive) != ref['archive_sha256'] or
            digest(manifests/'train.csv') != ref['train_sha256']):
        raise ValueError("Archive or training split changed")
    fit_resize(archive, manifests, Path("runs"), args.arm, args.seed, args.resume)
