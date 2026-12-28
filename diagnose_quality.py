"""Exploratory validation diagnostics on frozen checkpoints. No training or test data."""
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import torch
from torch.nn import functional as F

from anime_data import decode, fingerprint
from pilot import grid
from style_gan import style_state
from train_baseline import baseline_state, digest

COUNT, LATENT_SEED, VALIDATION_SEED = 512, 2817, 2818
DEST = Path("results/quality-check")


def validation_images(archive, manifests, config, second_group=False):
    source = manifests/"validation.csv"
    if digest(archive) != config["archive_sha256"]:
        raise ValueError("Unexpected archive")
    with source.open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1703 or len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Unexpected validation manifest")
    train = source.with_name("train.csv")
    if digest(train) != config["train_sha256"]:
        raise ValueError("Unexpected training manifest")
    with train.open() as stream:
        training_hashes = {r["sha256"] for r in csv.DictReader(stream)}
    if training_hashes.intersection(r["sha256"] for r in rows):
        raise ValueError("Validation overlaps the training manifest")
    ids = torch.randperm(len(rows), generator=torch.Generator().manual_seed(VALIDATION_SEED))
    chosen = ids[:COUNT].tolist()
    if second_group:
        hashes = {rows[i]["dhash"] for i in chosen}
        chosen = [i for i in ids[COUNT:].tolist() if rows[i]["dhash"] not in hashes][:COUNT]
    if len(chosen) != COUNT:
        raise ValueError("Insufficient independent validation images")
    images = []
    with ZipFile(archive) as z:
        members = z.infolist()
        for i in chosen:
            row = rows[int(i)]
            pixels, _ = decode(z.read(members[int(row["index"])]))
            if row["split"] != "validation" or fingerprint(pixels) != row["sha256"]:
                raise ValueError("Validation image mismatch")
            images.append(torch.from_numpy(pixels).permute(2, 0, 1))
    return torch.stack(images).float(), digest(source)


def levels(x):
    return ((x + 1) * 127.5).clamp(0,255).round()


def measure(images):
    """8-bit RGB levels. Pairs use consecutive draws. Both directions count equally."""
    if images.shape[1:] != (3,64,64) or len(images) < 2 or len(images)%2:
        raise ValueError("Expected pairs of RGB images at 64x64")
    adjacent = (images.diff(dim=2).abs().mean() + images.diff(dim=3).abs().mean()) / 2
    coarse = F.avg_pool2d(images, 8)
    def spread(x):
        return float((x[::2] - x[1::2]).abs().mean())
    # Remove per-image channel means to suppress uniform color changes.
    layout = coarse - coarse.mean((2,3), keepdim=True)
    # Mean RGB for each of the four positions in the repeated 2x2 grid.
    # A consistent even/odd pattern survives averaging over many spatial positions.
    inner = images[:,:,4:-4,4:-4]
    means = inner.reshape(len(images),3,28,2,28,2).mean((2,4)).flatten(2)
    phase_range = (means.amax(dim=2)-means.amin(dim=2)).mean()
    return dict(parity_range=float(phase_range), adjacent_RGB=float(adjacent), pair_RGB=spread(images),
                pair_8x8_RGB=spread(coarse), pair_centered_8x8_RGB=spread(layout))


def translations(d, images):
    """Mean D probability and sensitivity to 1px and 2px shifts with reflected borders."""
    def score(x):
        return torch.cat([d(batch).sigmoid() for batch in x.split(32)])
    x = images / 127.5 - 1
    base = score(x)
    report = {"mean_p":float(base.mean())}
    for size in (1,2):
        padded = F.pad(x, (size,)*4, mode="reflect")
        offsets = ((0,size),(2*size,size),(size,0),(size,2*size))
        shifted = torch.stack([score(padded[:,:,i:i+64,j:j+64]) for i,j in offsets])
        report[f"shift_{size}"] = dict(mean_p=float(shifted.mean()),
                mean_absolute_change=float((shifted - base).abs().mean()))
    return report


def coarse_only(g, z, center, psi):
    w = g.styles(z)
    early = g.styles(z, psi, center)
    x = g.constant.expand(len(z), -1, -1, -1)
    for i, block in enumerate(g.blocks):
        x = block(x, early if i < 2 else w)
    return g.to_rgb(x)


@torch.inference_mode()
def diagnose():
    torch.set_num_threads(1)
    config = json.loads(Path("results/style-30/config.json").read_text())
    real, manifest = validation_images(Path("data/anime-faces-v1.zip"),Path("data/grouped"),config)
    z = torch.randn(COUNT,32,1,1,generator=torch.Generator().manual_seed(LATENT_SEED))
    result = dict(count=COUNT,latent_seed=LATENT_SEED,validation_seed=VALIDATION_SEED,
                  validation_sha256=manifest,checkpoints={},measurements={"validation":measure(real)},
                  translation={})
    baseline = json.loads(Path("results/baseline-30/summary.json").read_text())
    style = json.loads(Path("results/style-30/summary.json").read_text())
    DEST.mkdir(parents=True,exist_ok=True)
    for name, folder, summary in (("A","baseline-30",baseline["A"]),
                                  ("A-BN","baseline-bn-30",baseline["A-BN"]),
                                  ("B","style-30",style)):
        file = Path("runs")/folder/"epoch-30.pt"
        if digest(file) != summary["final_checkpoint_sha256"]:
            raise ValueError("Wrong checkpoint")
        result["checkpoints"][name] = summary["final_checkpoint_sha256"]
        saved = torch.load(file, weights_only=True)
        g,d,_,_ = style_state() if name=="B" else baseline_state(name=="A-BN")
        for model, weights in zip((g,d),saved["states"][:2]):
            model.load_state_dict(weights)
            model.eval()
        def render(fn):
            return torch.cat([fn(batch) for batch in z.split(32)])
        def record(key, sample):
            if not torch.isfinite(sample).all() or sample.shape != (COUNT,3,64,64):
                raise ValueError("Invalid sample")
            result["measurements"][key] = measure(levels(sample))
            grid(sample, DEST/(key+".png"))
        x = render(g)
        record(name,x)
        result["translation"][name] = {"validation":translations(d,real),
                                       "generated":translations(d,levels(x))}
        if name=="B":
            center = g.mean_style(10000, seed=2801)
            torch.testing.assert_close(render(lambda v:coarse_only(g,v,center,1)), x, rtol=0, atol=0)
            for psi in (0.7,0.4):
                record(f"B-all-{psi}",render(lambda v:g(v,psi,center)))
                record(f"B-early-{psi}",render(lambda v:coarse_only(g,v,center,psi)))
            same = g(z[:32],0,center)
            if measure(levels(same))["pair_RGB"] != 0:
                raise ValueError("Control should repeat the same image")
    (DEST/"summary.json").write_text(json.dumps(result,indent=2, allow_nan=False)+"\n")
    return result


if __name__=="__main__":
    print(json.dumps(diagnose(),indent=2))
