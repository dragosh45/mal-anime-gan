"""Continue C from a verified checkpoint in its own directory, leaving the source intact."""
import argparse
import json
from pathlib import Path
import shutil

import torch

from train_baseline import digest, train
from train_quality import Translations
from train_resize import SEEDS, run_folder


def branch_folder(root, seed):
    if seed not in SEEDS:
        raise ValueError("Expected training seed 28 or 128")
    return root / f"duration-C-s{seed}"


def prepare_branch(root, seed, expected_sha, resume=False):
    """Use a copy, never a hard link. Bind every resume to the same parent."""
    source = run_folder(root, "C", seed) / "epoch-30.pt"
    dest = branch_folder(root, seed)
    if digest(source) != expected_sha:
        raise ValueError("Parent checkpoint differs from the verified epoch-30 result")
    saved = torch.load(source, weights_only=True, map_location="cpu")
    cfg = saved["config"]
    if (cfg["seed"] != seed or cfg["model"] != "C" or len(saved["history"]) != 30
            or saved["history"][-1]["epoch"] != 30 or len(saved["states"]) != 4
            or cfg["intervention"] != Translations(seed).config):
        raise ValueError("Expected a complete C checkpoint for this seed")
    parent = dict(seed=seed, epoch=30, checkpoint_sha256=expected_sha)
    if not dest.exists():
        dest.mkdir()
        (dest / "parent.json").write_text(json.dumps(parent, indent=2) + "\n")
        (dest / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        shutil.copyfile(source, dest / "latest.pt")
    elif not resume:
        raise FileExistsError("Branch already exists. Use --resume to continue it.")
    if (dest.is_symlink() or json.loads((dest / "parent.json").read_text()) != parent
            or json.loads((dest / "config.json").read_text()) != cfg):
        raise ValueError("Wrong branch metadata")
    current = torch.load(dest / "latest.pt", weights_only=True, map_location="cpu")
    if (current["config"] != cfg or current["history"][:30] != saved["history"]
            or len(current["history"]) > 60 or len(current["states"]) != 4
            or not torch.equal(current["fixed"], saved["fixed"])
            or (len(current["history"]) == 30 and digest(dest / "latest.pt") != expected_sha)):
        raise ValueError("Resume does not match the parent checkpoint")
    return dest


def continue_c(archive, manifests, root, seed, expected_sha, resume=False):
    dest = prepare_branch(root, seed, expected_sha, resume)
    return train(archive, manifests, dest, epochs=60, resume=True, normalize=True,
                 trial=Translations(seed), seed=seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    summary = json.loads(Path("results/resize-30/summary.json").read_text())
    continue_c(Path("data/anime-faces-v1.zip"), Path("data/grouped"), Path("runs"),
               args.seed, summary[f"C-{args.seed}"]["checkpoint_sha256"], args.resume)
