"""One fixed held-out comparison. The pilot and freeze stages never score test images."""
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import torch
import torchvision
from PIL import Image

from anime_data import decode, difference_hash, fingerprint, TrainingImages
from train_baseline import digest, baseline_state
from train_resize import run_folder
from train_duration import branch_folder
from style_gan import style_state
from pilot import grid
from diagnose_quality import levels, measure
from evaluate_quality import train_index, compare_copies, column_alternation
from kid import INC_HASH, INC_WEIGHTS, SUBSETS, SIZE, feature_model, inception_features, kid_summary, subset_plan, feature_spread

N_FINAL = 1000
ARCHIVE_HASH = "b50c3f2e1bbad0d119f8c5748a0d01138cb56152fb8997ce5c8b139129bf3c23"
SPLIT_HASHES = {
    "train": "e806f27b4b0f194f54f2b444e273d4b0a4ffe72cf5c91b11b9bd33ae618f32fd",
    "validation": "9c90612a460844a75b45d2831da8f9ccc2ed24490ec073f433951af97ed5f6b4",
    "test": "a0e3d6ba9bea9d12eba6b6c9cc106b1efdcd0e82b951538aa73370c0139de5bd",
}
FINAL_SEEDS = dict(validation=282001, pilot_noise=282002, pilot_subsets=282003,
                   test=282004, noise=282005, subsets=282006)


def put_json(file, value):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def tensor_hash(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def fixed_noise(seed):
    return torch.randn(N_FINAL, 32, 1, 1, generator=torch.Generator().manual_seed(seed))


def reference_images(archive, manifests, split, count):
    if split not in ("validation", "test") or count > 1703:
        raise ValueError("Invalid reference")
    file = manifests / (split + ".csv")
    if digest(file) != SPLIT_HASHES[split]:
        raise ValueError("Changed reference manifest")
    with file.open() as stream:
        rows = list(csv.DictReader(stream))
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(FINAL_SEEDS[split]))
    images, seen = [], set()
    with ZipFile(archive) as z:
        members = z.infolist()
        for index in order.tolist():
            row = rows[index]
            if row["dhash"] in seen:
                continue
            rgb, _ = decode(z.read(members[int(row["index"])]))
            if (row["split"] != split or fingerprint(rgb) != row["sha256"]
                    or difference_hash(rgb) != row["dhash"]):
                raise ValueError("Incorrect real image")
            images.append(torch.from_numpy(rgb).permute(2, 0, 1))
            seen.add(row["dhash"])
            if len(images) == count:
                return torch.stack(images)
    raise ValueError("Insufficient distinct groups")


def final_conditions(root):
    for seed in (28, 128):
        names = ("A", "A-BN", "B", "C", "P", "R", "C-R") if seed == 28 else ("A-BN","C","R","C-R")
        initial = {"A": "baseline-30", "B": "style-30", "P": "quality-P-30"}
        for name in names:
            folder = root / initial[name] if name in initial else run_folder(root, name, seed)
            for psi in ((1.0, 0.7, 0.4) if name == "B" else (1.0,)):
                label = name if psi == 1 else f"B-{psi}"
                yield f"{label}-{seed}", folder / "epoch-30.pt", name, seed, 30, psi
    for seed in (28, 128):
        yield f"C-{seed}-e60", branch_folder(root, seed) / "epoch-60.pt", "C", seed, 60, 1.


def load_final(file, name, seed, epoch):
    state = torch.load(file, map_location="cpu", weights_only=True)
    cfg, history = state["config"], state["history"]
    if (cfg["seed"] != seed or cfg["model"] != ("pilot-A" if name == "A" else name)
            or cfg["archive_sha256"] != ARCHIVE_HASH or cfg["train_sha256"] != SPLIT_HASHES["train"]
            or cfg["batch"] != 32 or cfg["latent_dim"] != 32 or cfg["drop_last"]
            or cfg["lr"] != .0002 or cfg["betas"] != [.5, .999] or len(history) != epoch
            or any(h["epoch"] != i or h["examples"] != 13623 or h["updates"] != 426
                   for i, h in enumerate(history, 1))):
        raise ValueError("Unmatched endpoint " + file.parent.name)
    g = (style_state() if name == "B" else baseline_state(name != "A", resize=name in ("R","C-R")))[0]
    g.load_state_dict(state["states"][0])
    meta = dict(model=name, seed=seed, epoch=epoch, run=file.parent.name, config=cfg,
                checkpoint_sha256=digest(file), updates=epoch*426, training_seconds=sum(h["seconds"] for h in history),
                generator_parameters=sum(p.numel() for p in g.parameters()))
    return g.eval().requires_grad_(False), meta


def final_plan(archive, manifests, root, device):
    if digest(archive) != ARCHIVE_HASH or any(digest(manifests/(s+".csv")) != h for s,h in SPLIT_HASHES.items()):
        raise ValueError("Changed data or split")
    rows = {}
    for key, file, name, seed, epoch, psi in final_conditions(root):
        _, meta = load_final(file, name, seed, epoch)
        rows[key] = dict(**meta, psi=psi if name=="B" else None)
    if len(rows) != 15 or len({v["checkpoint_sha256"] for v in rows.values()}) != 13:
        raise ValueError("Missing or repeated endpoints")
    return dict(count=N_FINAL, seeds=FINAL_SEEDS, archive_sha256=ARCHIVE_HASH, splits=SPLIT_HASHES,
                real_order="randperm, first distinct dHash groups", weights=INC_WEIGHTS.url, sha256=INC_HASH,
                torch=str(torch.__version__), torchvision=str(torchvision.__version__), feature_device=device,
                preprocessing="uint8 RGB, bilinear 342, center 299, ImageNet normalize, transform_input=True",
                features="Inception v3 ImageNet V1, eval, 2048 pooled, CPU transforms, batches of 16",
                statistic="mean unbiased MMD^2, (1 + dot / 2048)^3, raw units, sample SD across subsets",
                subsets=SUBSETS, subset_size=SIZE, pairs="500 consecutive pairs of unit features",
                checks="first 16 vs training at 16px, exact training RGB vs all 1000",
                noise_sha256=tensor_hash(fixed_noise(FINAL_SEEDS["noise"])),
                indices_sha256=tensor_hash(subset_plan(N_FINAL, FINAL_SEEDS["subsets"])), conditions=rows)


@torch.inference_mode()
def draw_final(g, z, psi):
    center = g.mean_style(10000, 2801) if psi != 1 else None
    raw = torch.cat([g(batch) if center is None else g(batch, psi, center) for batch in z.split(32)])
    if not torch.isfinite(raw).all() or raw.abs().max() > 1:
        raise ValueError("Invalid generator output")
    return raw


@torch.inference_mode()
def validate_kid(archive, manifests, root, out, device):
    if (out/"locked.json").exists():
        raise FileExistsError("Pilot is locked. Use the existing pilot report.")
    torch.set_num_threads(1)
    plan = final_plan(archive, manifests, root, device)
    model = feature_model(root, device)
    drawings = reference_images(archive, manifests, "validation", 1400)
    f = inception_features(model, drawings)
    cpu = inception_features(feature_model(root, "cpu"), drawings[:4])
    delta = (f[:4]-cpu).abs().max().item()
    torch.testing.assert_close(f[:4], cpu, atol=1e-4, rtol=1e-4)
    generator, _ = load_final(run_folder(root,"C",28)/"epoch-30.pt","C",28,30)
    samples = draw_final(generator, fixed_noise(FINAL_SEEDS["pilot_noise"]), 1.)
    candidate = inception_features(model, levels(samples).byte())
    indices = subset_plan(700, FINAL_SEEDS["pilot_subsets"])
    other = kid_summary(f[:700], f[700:], indices)
    repeated = kid_summary(f[:700], f[700:701].expand(700,-1), indices)
    pilot = kid_summary(f[:N_FINAL], candidate, subset_plan(N_FINAL, FINAL_SEEDS["pilot_subsets"]))
    if not (repeated["pair_distance"] == 0 < other["pair_distance"] and other["kid"] < repeated["kid"]):
        raise ValueError("Validation controls failed")
    put_json(out/"pilot.json", dict(split="validation", control_count=700, real=other, repeated=repeated,
                                    C_28=pilot, cpu_max_abs=delta, plan=plan))
    print("Validation KID",other["kid"], repeated["kid"], pilot["kid"], "CPU error",delta)


def lock_final(archive, manifests, root, out, device, previous):
    torch.set_num_threads(1)
    plan = final_plan(archive, manifests, root, device)
    pilot = json.loads((out/"pilot.json").read_text())
    if plan != pilot["plan"] or pilot["repeated"]["pair_distance"] != 0 or pilot["real"]["kid"] >= pilot["repeated"]["kid"]:
        raise ValueError("Pilot mismatch")
    if previous is not None:
        for key,row in plan["conditions"].items():
            if row["checkpoint_sha256"] != previous[key]:
                raise ValueError("Endpoint differs from validation: "+key)
    lock = dict(**plan, pilot_sha256=digest(out/"pilot.json"))
    with (out/"locked.json").open("x") as stream:
        json.dump(lock, stream, indent=2)
        stream.write("\n")
    print("Frozen plan",digest(out/"locked.json"))


def previous_endpoints(quality, resize, duration):
    by_key = {k+"-28": r["checkpoint_sha256"] for k, r in quality["conditions"].items()}
    for key, row in resize["conditions"].items():
        if key in by_key and by_key[key] != row["checkpoint_sha256"]:
            raise ValueError("Inconsistent checkpoint")
        by_key[key] = row["checkpoint_sha256"]
    for key, row in duration["conditions"].items():
        if key.endswith("-e60"):
            by_key[key] = row["checkpoint_sha256"]
        elif by_key[key.removesuffix("-e30")] != row["checkpoint_sha256"]:
            raise ValueError("Inconsistent duration parent")
    return by_key


def check_lock(archive, manifests, root, out, device):
    lock = json.loads((out/"locked.json").read_text())
    current = final_plan(archive, manifests, root, device)
    if lock != dict(**current, pilot_sha256=digest(out/"pilot.json")):
        raise ValueError("The plan, pilot or checkpoint changed")
    return digest(out/"locked.json")


@torch.inference_mode()
def score_final(archive, manifests, root, out, device):
    torch.set_num_threads(1)
    lock_id = check_lock(archive, manifests, root, out, device)
    if (out/"scores.json").exists():
        raise FileExistsError("Use the existing final results")
    model = feature_model(root, device)
    bank, hashes = train_index(archive, manifests)
    work = root / "final-private" / lock_id
    work.mkdir(parents=True, exist_ok=True)
    # A content-bound local cache allows an interrupted run to finish with the same inputs.
    def encode(label, pixels):
        as_bytes = pixels.byte()
        file = work / (label+".pt")
        signature = tensor_hash(as_bytes)
        if file.exists():
            saved = torch.load(file, map_location="cpu", weights_only=True)
            result = saved["features"]
            if saved["input"] != signature or saved["output"] != tensor_hash(result):
                raise ValueError("Cached inputs or features differ")
            return result
        result = inception_features(model, as_bytes)
        tmp = file.with_suffix(".tmp")
        torch.save(dict(input=signature, features=result, output=tensor_hash(result)), tmp)
        tmp.replace(file)
        return result

    indices = subset_plan(N_FINAL, FINAL_SEEDS["subsets"])
    z = fixed_noise(FINAL_SEEDS["noise"])
    control = reference_images(archive, manifests, "validation", N_FINAL)
    other = encode("validation", control)
    test = reference_images(archive, manifests, "test", N_FINAL)
    ref = encode("test", test)
    const = other[:1].expand_as(ref)
    report = dict(lock_sha256=lock_id, reference=dict(pair_distance=feature_spread(ref),
                  column_alternation=column_alternation(test.float()), **measure(test.float())),
                  validation_control=kid_summary(ref, other, indices),
                  repeat_control=kid_summary(ref, const, indices), conditions={})
    print("Drawing control",report["validation_control"]["kid"], "Repeated",report["repeat_control"]["kid"],flush=True)
    neighbors = {}
    for key, file, name, seed, epoch, psi in final_conditions(root):
        g, meta = load_final(file, name, seed, epoch)
        raw = draw_final(g, z, psi)
        pixels = levels(raw)
        grid(raw, out/(key+".png"))
        f = encode(key, pixels)
        copies, ids = compare_copies(pixels, bank, hashes)
        neighbors[key] = ids.tolist()
        metrics = dict(**kid_summary(ref, f, indices), **measure(pixels), **copies,
                       column_alternation=column_alternation(pixels),
                       rgb_sha256=tensor_hash(pixels.byte()), features_sha256=tensor_hash(f))
        report["conditions"][key] = dict(**meta, psi=psi if name=="B" else None, **metrics)
        print(key, metrics["kid"], metrics["subset_sd"], metrics["pair_distance"], flush=True)
    put_json(work/"neighbors.json",neighbors)
    ds = TrainingImages(archive, manifests)
    try:
        for key, ids in neighbors.items():
            grid(torch.stack([ds[i] for i in ids]), work/(key+".png"))
    finally:
        ds.zip.close()
    if lock_id != check_lock(archive, manifests, root, out, device):
        raise ValueError("Changed inputs during evaluation")
    put_json(out/"scores.tmp",report)
    (out/"scores.tmp").replace(out/"scores.json")
    return report


def final_cli(phase, device):
    archive, manifests, root = Path("data/anime-faces-v1.zip"), Path("data/grouped"), Path("runs")
    dest = Path("results/final")
    if phase == "pilot":
        validate_kid(archive, manifests, root, dest, device)
    elif phase == "lock":
        previous = previous_endpoints(*(json.loads((Path("results")/name/"validation/validation.json").read_text())
                                        for name in ("quality-30","resize-30","duration-60")))
        lock_final(archive, manifests, root, dest, device, previous)
    elif phase == "score":
        score_final(archive, manifests, root, dest, device)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["pilot","lock","score"])
    parser.add_argument("--device",default="cpu",choices=["cpu","mps","cuda"])
    args = parser.parse_args()
    final_cli(args.phase, args.device)
