"""Time baseline A on a local archive. CPU replay uses one thread."""
import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from PIL import Image

from anime_data import TrainingImages, SEED

BATCH = 32


def models():
    G = nn.Sequential(
        nn.ConvTranspose2d(32, 64, 4), nn.ReLU(),
        nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(16, 8, 4, 2, 1), nn.ReLU(),
        nn.ConvTranspose2d(8, 3, 4, 2, 1), nn.Tanh(),
    )
    D = nn.Sequential(
        nn.Conv2d(3, 8, 4, 2, 1), nn.LeakyReLU(0.2),
        nn.Conv2d(8, 16, 4, 2, 1), nn.LeakyReLU(0.2),
        nn.Conv2d(16, 32, 4, 2, 1), nn.LeakyReLU(0.2),
        nn.Conv2d(32, 64, 4, 2, 1), nn.LeakyReLU(0.2),
        nn.Conv2d(64, 1, 4), nn.Flatten(),
    )
    return G, D


def grid(images, dest):
    # Four columns, four rows. Only the first 16 items, without curation.
    x = images[:16].detach().cpu().reshape(4, 4, 3, 64, 64)
    x = x.permute(0, 3, 1, 4, 2).reshape(256, 256, 3)
    Image.fromarray(((x + 1) * 127.5).round().clamp(0, 255).byte().numpy()).save(dest)


def setup():
    g, d = models()
    return g, d, *(torch.optim.Adam(m.parameters(), lr=0.0002, betas=(0.5, 0.999))
                   for m in (g, d))


def update(state, batch, transform=None, penalty=None):
    g, d, opt_g, opt_d = state
    criterion = nn.BCEWithLogitsLoss()
    opt_g.zero_grad(set_to_none=True)
    opt_d.zero_grad(set_to_none=True)
    fake = g(torch.randn(len(batch), 32, 1, 1))
    if transform is not None:
        batch, fake = transform(batch), transform(fake)
    pos, neg = d(batch), d(fake.detach())
    loss_d = (criterion(pos, torch.ones_like(pos)) + criterion(neg, torch.zeros_like(neg))) / 2
    loss_d.backward()
    assert all(p.grad is None for p in g.parameters())
    opt_d.step()
    opt_d.zero_grad(set_to_none=True)
    d.requires_grad_(False)
    try:
        score = d(fake)
        loss_g = criterion(score, torch.ones_like(score))
        if penalty is not None:
            adversarial = loss_g
            extra = penalty(batch, fake)
            loss_g = adversarial + extra
        loss_g.backward()
        assert all(p.grad is None for p in d.parameters())
        opt_g.step()
    finally:
        d.requires_grad_(True)
    if not torch.isfinite(torch.stack([loss_g, loss_d])).all():
        raise ValueError("Non-finite loss")
    losses = [loss_d.item(), loss_g.item()]
    if penalty is not None:
        losses.extend([adversarial.item(), extra.item()])
    return losses


def run(archive, manifests, out, steps=100, warmup=5, factory=setup):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    ds = TrainingImages(archive, manifests)
    if len(ds) < BATCH:
        raise ValueError("Need at least one full training batch")
    state = factory()
    fixed = torch.randn(16, 32, 1, 1)
    count = (warmup + steps + 1) * BATCH
    indices = torch.cat([torch.randperm(len(ds)) for _ in range((count+len(ds)-1)//len(ds))])
    def batch(ids):
        return torch.stack([ds[int(i)] for i in ids])
    grid(batch(indices[:BATCH]), out / "reference.png")
    with torch.no_grad():
        grid(state[0](fixed), out / "before.png")
    losses = []
    for i in range(warmup + steps):
        if i == warmup:
            start = time.perf_counter()
        losses.append(update(state, batch(indices[i*BATCH:(i+1)*BATCH])))
    elapsed = time.perf_counter() - start
    with torch.no_grad():
        grid(state[0](fixed), out / "after.png")
    checkpoint = out / "baseline.pt"
    torch.save(dict(states=[o.state_dict() for o in state], rng=torch.get_rng_state(),
                    order=indices, cursor=(i+1)*BATCH, fixed=fixed, step=i+1), checkpoint)
    # Execute one extra step twice, from uninterrupted and freshly restored state.
    expected = update(state, batch(indices[(i+1)*BATCH:(i+2)*BATCH]))
    saved = torch.load(checkpoint, weights_only=True)
    restored = factory()
    for obj, values in zip(restored, saved["states"]):
        obj.load_state_dict(values)
    torch.set_rng_state(saved["rng"])
    j = saved["cursor"]
    actual = update(restored, batch(saved["order"][j:j+BATCH]))
    assert expected == actual
    for original, reloaded in zip(state[:2], restored[:2]):
        for a, b in zip(original.parameters(), reloaded.parameters()):
            assert torch.equal(a, b)
    ds.zip.close()
    result = dict(device="cpu", threads=1, torch=str(torch.__version__), seed=SEED,
                  batch=BATCH, warmup=warmup, timed_steps=steps, seconds=elapsed,
                  seconds_per_update=elapsed/steps, next_step_matches=True,
                  last_losses_D_G=losses[-1], train_count=len(ds),
                  archive_sha256=json.loads((manifests/"summary.json").read_text())["archive_sha256"])
    (out / "losses.json").write_text(json.dumps(losses))
    (out / "pilot.json").write_text(json.dumps(result, indent=2)+"\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("archive", "manifests", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive, args.manifests, args.output), indent=2))
