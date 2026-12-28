"""Audit checkpoint continuity and compare C at epochs 30 and 60 on validation only."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import torch

from train_baseline import baseline_state, digest, snapshot
from train_resize import SEEDS, run_folder
from train_duration import branch_folder
from verify_baseline import require
from verify_resize import check_epoch, expected_settings, read_artifact, probe_head
from evaluate_quality import evaluate
from diagnose_quality import LATENT_SEED


def check_adam(optimizer, expected_steps, cfg):
    """Check both moments and the counter for every trainable tensor."""
    group, = optimizer.param_groups
    require(group["lr"] == cfg["lr"] and list(group["betas"]) == cfg["betas"],
            "Adam settings changed")
    for p in group["params"]:
        state = optimizer.state[p]
        require(state.get("step") == expected_steps, "Unexpected Adam step")
        for key in ("exp_avg", "exp_avg_sq"):
            value = state[key]
            require(value.shape == p.shape and torch.isfinite(value).all(), "Bad Adam moment")
        require((state["exp_avg_sq"] >= 0).all(), "Negative second moment")


@torch.inference_mode()
def audit_duration(root, dest, parents):
    """Replay shuffles and latent draws, check every epoch and rebuild fixed previews."""
    torch.set_num_threads(1)
    reference = read_artifact(run_folder(root, "A-BN", 28) / "config.json")
    require(reference["train"] == 13623 and reference["batch"] == 32 and
            reference["torch"] == str(torch.__version__), "Unexpected reference")
    z = torch.randn(32, 32, 1, 1, generator=torch.Generator().manual_seed(LATENT_SEED))
    summary, matched, endpoints = {}, {}, {}
    for seed in SEEDS:
        name = f"C-{seed}"
        src = run_folder(root, "C", seed)
        branch = branch_folder(root, seed)
        out = dest / name
        out.mkdir(parents=True, exist_ok=True)
        parent_sha = parents[name]["checkpoint_sha256"]
        require(digest(src / "epoch-30.pt") == digest(src / "latest.pt") == parent_sha,
                "Original run changed")
        require(read_artifact(branch / "parent.json") ==
                dict(seed=seed, epoch=30, checkpoint_sha256=parent_sha), "Wrong branch")
        cfg = expected_settings(reference, "C", seed)
        require(read_artifact(src / "config.json") == read_artifact(branch / "config.json") == cfg,
                "Training settings changed")
        history = read_artifact(branch / "history.json")
        require(len(history) == 60 and history[:30] == read_artifact(src / "history.json"),
                "History differs at the branch point")
        require(digest(branch / "latest.pt") == digest(branch / "epoch-60.pt"),
                "Unexpected last checkpoint")
        torch.manual_seed(seed)
        state = baseline_state(True)
        g = state[0].eval()
        fixed = torch.randn(16, 32, 1, 1)
        checkpoints = {}
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "grid.png"
            for epoch, row in enumerate(history, 1):
                folder = src if epoch <= 30 else branch
                order = torch.randperm(cfg["train"])
                check_epoch(folder, row, hashlib.sha256(order.numpy().tobytes()).hexdigest(), epoch)
                for batch in order.split(cfg["batch"]):
                    torch.randn(len(batch), 32, 1, 1)
                if epoch not in (30, 31, 40, 50, 60):
                    continue
                file = folder / f"epoch-{epoch}.pt"
                saved = torch.load(file, map_location="cpu", weights_only=True)
                require(saved["config"] == cfg and saved["history"] == history[:epoch],
                        "Checkpoint metadata mismatch")
                require(torch.equal(fixed, saved["fixed"]) and
                        torch.equal(saved["rng"], torch.get_rng_state()), "Random stream changed")
                for obj, values in zip(state, saved["states"], strict=True):
                    obj.load_state_dict(values)
                for optimizer in state[2:]:
                    check_adam(optimizer, epoch * 426, cfg)
                snapshot(g, fixed, image)
                require(digest(image) == digest(folder / f"epoch-{epoch}.png"), "Grid mismatch")
                shutil.copyfile(image, out / f"epoch-{epoch}.png")
                checkpoints[str(epoch)] = digest(file)
                if epoch in (30, 60):
                    key = f"{name}-e{epoch}"
                    matched[key] = (folder, cfg)
                    endpoints[key] = epoch
                    probe_dir = out / f"layer-{epoch}"
                    probe_dir.mkdir(exist_ok=True)
                    probe = probe_head(g, False, z, probe_dir)
                    (probe_dir / "probe.json").write_text(json.dumps(probe, indent=2) + "\n")
        shutil.copyfile(branch / "history.json", out / "history.json")
        summary[name] = dict(seed=seed, epochs=len(history), checkpoint_sha256=checkpoints,
                             updates=sum(r["updates"] for r in history),
                             examples=sum(r["examples"] for r in history),
                             extra_seconds=sum(r["seconds"] for r in history[30:]),
                             extra_updates=sum(r["updates"] for r in history[30:]))
        print("Verified 60 epochs and 5 checkpoint grids for", name, flush=True)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary, matched, endpoints


def study_duration(archive, manifests, root, dest, previous):
    """Use the original evaluator, insisting on identical epoch-30 results."""
    from PIL import Image
    parents = read_artifact(previous / "summary.json")
    prior = read_artifact(previous / "validation/validation.json")
    summary, matched, endpoints = audit_duration(root, dest, parents)
    val = evaluate(archive, manifests, root, dest / "validation", matched=matched,
                   matched_epochs=endpoints)
    for field in prior.keys() - {"conditions"}:
        require(val[field] == prior[field], "Changed validation protocol or control: " + field)
    for name in summary:
        require(val["conditions"][name+"-e30"] == prior["conditions"][name],
                "Earlier validation measurements changed")
        for epoch in (30, 60):
            key = f"{name}-e{epoch}"
            row = val["conditions"][key]
            require(row["checkpoint_sha256"] == summary[name]["checkpoint_sha256"][str(epoch)],
                    "Wrong evaluation checkpoint")
            with Image.open(dest / "validation" / (key+".png")) as sheet, \
                    Image.open(dest / name / f"layer-{epoch}" / "portrait.png") as face:
                require(sheet.crop((0, 0, 64, 64)).tobytes() == face.tobytes(),
                        "Layer preview and validation input differ")
    return summary, val


if __name__ == "__main__":
    study_duration(Path("data/anime-faces-v1.zip"), Path("data/grouped"), Path("runs"),
                   Path("results/duration-60"), Path("results/resize-30"))
