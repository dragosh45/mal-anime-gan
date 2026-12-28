"""Reproduce pilot A from seed 28 and extend it to complete training epochs."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from anime_data import TrainingImages, SEED
from pilot import BATCH, grid, setup, update


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check_gradients(opt, args, kwargs):
    for group in opt.param_groups:
        for p in group['params']:
            if p.grad is None or not torch.isfinite(p.grad).all():
                raise RuntimeError("Missing or non-finite gradient")


RESIZE_HEAD = dict(mode="nearest", scale=2, kernel=3, stride=1, padding=1,
                   initialization_seed_offset=1000000)


def baseline_state(normalize, resize=False):
    if resize and not normalize:
        raise ValueError("The resize experiment requires the normalized generator")
    g, d, opt_g, opt_d = setup()
    if normalize:
        # Keep identical initial convolution weights, discriminator and RNG sequence.
        layers = []
        for layer in g:
            layers.append(layer)
            if isinstance(layer, torch.nn.ConvTranspose2d) and layer.out_channels != 3:
                layers.append(torch.nn.BatchNorm2d(layer.out_channels))
        if resize:
            # Leave D, all hidden layers and the subsequent training draws unchanged.
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(
                    torch.initial_seed() + RESIZE_HEAD["initialization_seed_offset"])
                conv = torch.nn.Conv2d(8, 3, 3, stride=1, padding=1)
            layers[-2:-1] = [torch.nn.Upsample(scale_factor=2, mode="nearest"), conv]
        g = torch.nn.Sequential(*layers)
        opt_g = torch.optim.Adam(g.parameters(), lr=0.0002, betas=(0.5, 0.999))
    return g, d, opt_g, opt_d


@torch.no_grad()
def snapshot(g, fixed, path):
    was_training = g.training
    try:
        g.eval()
        grid(g(fixed), path)
    finally:
        g.train(was_training)


def train(archive, manifests, out, epochs=30, resume=False, normalize=False, style_factory=None, trial=None,
          seed=SEED, resize=False):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    if resize and (style_factory is not None or (trial is not None and trial.name != "C")):
        raise ValueError("Resize is defined only for the A-BN and C comparisons")
    summary = json.loads((manifests/'summary.json').read_text())
    checks = json.loads((manifests/'checks.json').read_text())
    if (checks['cross_split_candidates'] or checks['exact_overlap']
            or checks['unique'] != summary['status']['keep']
            or digest(archive) != summary['archive_sha256']):
        raise ValueError('Check the archive and grouped split audit')
    ds = TrainingImages(archive, manifests)
    n = len(ds)
    if n != summary['splits']['train'] or len({r['sha256'] for r in ds.rows}) != n:
        raise ValueError('Incomplete training split or duplicate samples')
    config = dict(seed=seed, batch=BATCH, train=n, torch=str(torch.__version__),
                  device='cpu', threads=1, archive_sha256=summary['archive_sha256'],
                  train_sha256=digest(manifests/'train.csv'), lr=0.0002, betas=[0.5, 0.999],
                  latent_dim=32, model='A-BN' if normalize else 'pilot-A', drop_last=False)
    if style_factory is not None:
        if normalize:
            raise ValueError('Choose a single model')
        config['model'] = 'B'
        state = style_factory()
    else:
        state = baseline_state(normalize, resize=resize)
    if trial is not None:
        if not normalize or style_factory is not None:
            raise ValueError('Quality trials require A-BN')
        config.update(model=trial.name, intervention=trial.config)
    if resize:
        config.update(model="R" if trial is None else "C-R", output_layer=RESIZE_HEAD)
    for opt in state[2:]:
        opt.register_step_pre_hook(check_gradients)
    fixed = torch.randn(16, 32, 1, 1)
    history = []
    out.mkdir(parents=True, exist_ok=True)
    latest = out/'latest.pt'
    if resume:
        saved = torch.load(latest, weights_only=True)
        if saved['config'] != config:
            raise ValueError('Checkpoint configuration mismatch')
        for obj, values in zip(state, saved['states']):
            obj.load_state_dict(values)
        fixed, history = saved['fixed'], saved['history']
        torch.set_rng_state(saved['rng'])
    elif any(out.iterdir()):
        raise FileExistsError('Choose an empty directory or use --resume')
    else:
        (out/'config.json').write_text(json.dumps(config, indent=2)+'\n')
        snapshot(state[0], fixed, out/'epoch-00.png')
    if len(history) >= epochs:
        ds.zip.close()
        return history
    # Match the pilot's CHW float values. Decode only the training split, once.
    cache = torch.empty((n, 3, 64, 64))
    try:
        for i in range(n):
            cache[i].copy_(ds[i])
    finally:
        ds.zip.close()
    for epoch in range(len(history)+1, epochs+1):
        start = time.perf_counter()
        order = torch.randperm(n)
        losses = []
        options = trial.options(epoch) if trial is not None else {}
        for step, ids in enumerate(order.split(BATCH), 1):
            values = update(state, cache[ids], **options)
            d, g = values[:2]
            losses.append([len(ids), *values])
            if epoch == 1 and step == 105 and not normalize and style_factory is None:
                snapshot(state[0], fixed, out/'pilot-replay.png')
            if step % 100 == 0:
                print(f'Epoch {epoch} step {step} D={d:.4f} G={g:.4f}', flush=True)
        seconds = time.perf_counter()-start
        row = dict(epoch=epoch, updates=len(losses), examples=n, seconds=seconds,
                   mean_D=sum(v[0]*v[1] for v in losses)/n, mean_G=sum(v[0]*v[2] for v in losses)/n,
                   order_sha256=hashlib.sha256(order.numpy().tobytes()).hexdigest())
        if 'penalty' in options:
            row.update(mean_adversarial=sum(v[0]*v[3] for v in losses)/n,
                       mean_weighted_feature=sum(v[0]*v[4] for v in losses)/n)
        history.append(row)
        snapshot(state[0], fixed, out/f'epoch-{epoch:02}.png')
        (out/f'losses-{epoch:02}.json').write_text(json.dumps(losses)+'\n')
        tmp = out/'checkpoint.tmp'
        torch.save(dict(config=config, states=[o.state_dict() for o in state],
                        fixed=fixed, history=history, rng=torch.get_rng_state()), tmp)
        tmp.replace(latest)
        if epoch in (1, 5, 10, 15, 20, 30, 31, 40, 50, 60):
            (out/f'epoch-{epoch:02}.pt').write_bytes(latest.read_bytes())
        (out/'history.json').write_text(json.dumps(history, indent=2)+'\n')
        print(row, flush=True)
    return history


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=Path('data/anime-faces-v1.zip'))
    parser.add_argument('--manifests', type=Path, default=Path('data/grouped'))
    parser.add_argument('--out', type=Path, default=Path('runs/baseline-30'))
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--normalize', action='store_true', help='Add batch normalization to G hidden layers')
    args = parser.parse_args()
    train(args.archive, args.manifests, args.out, args.epochs, args.resume, args.normalize)
