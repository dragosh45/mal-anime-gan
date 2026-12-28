"""Audit both baseline runs and export generated-only images and measurements."""
import json
import math
import shutil
import tempfile
from pathlib import Path

import torch

from train_baseline import baseline_state, snapshot, digest

MILESTONES = (1, 5, 10, 15, 20, 30)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pixel_spread(images):
    """Mean absolute RGB distance over unordered pairs, scaled to 8-bit levels."""
    levels = ((images + 1) * 127.5).clamp(0, 255).round().flatten(1)
    return (torch.pdist(levels, p=1) / levels.shape[1]).mean().item()


def verify(root=Path('runs'), dest=Path('results/baseline-30')):
    torch.set_num_threads(1)
    fresh = torch.randn(16, 32, 1, 1, generator=torch.Generator().manual_seed(29))
    controls = {}
    report = {}
    for name, folder, bn in [('A', 'baseline-30', False), ('A-BN', 'baseline-bn-30', True)]:
        src = root/folder
        out = dest/name
        config = json.loads((src/'config.json').read_text())
        history = json.loads((src/'history.json').read_text())
        require(config['model'] == ('A-BN' if bn else 'pilot-A'), 'Wrong model')
        require(config['train'] == 13623 and config['batch'] == 32, 'Wrong batch or split')
        require(len(history) == 30, f'{name} has not finished')
        for epoch, row in enumerate(history, 1):
            values = json.loads((src/f'losses-{epoch:02}.json').read_text())
            require([v[0] for v in values] == [32]*425+[23], 'Wrong last batch')
            require(row['epoch'] == epoch and row['updates'] == 426 and row['examples'] == 13623,
                    'Wrong epoch count')
            for index, key in [(1, 'mean_D'), (2, 'mean_G')]:
                mean = sum(v[0]*v[index] for v in values)/13623
                require(math.isfinite(mean) and mean == row[key], 'Loss log mismatch')
        orders = [r['order_sha256'] for r in history]
        require(len(set(orders)) == 30, 'Repeated shuffle')
        common = {k:v for k,v in config.items() if k != 'model'}
        if not bn:
            controls.update(orders=orders, config=common)
        require(controls['orders'] == orders and common == controls['config'], 'Unmatched inputs')
        out.mkdir(parents=True, exist_ok=True)
        for file in ('history.json', 'config.json', 'epoch-00.png'):
            shutil.copyfile(src/file, out/file)
        g, d, _, _ = baseline_state(bn)
        g.eval()
        samples = {}
        for epoch in MILESTONES:
            file = f'epoch-{epoch:02}'
            checkpoint = torch.load(src/(file+'.pt'), weights_only=True)
            require(checkpoint['history'] == history[:epoch] and checkpoint['config'] == config,
                    'Wrong checkpoint')
            z = checkpoint['fixed']
            require(torch.equal(z, controls.setdefault('fixed', z)), 'Fixed inputs differ')
            require(torch.equal(checkpoint['rng'], controls.setdefault(epoch, checkpoint['rng'])),
                    'Training RNG streams diverged')
            g.load_state_dict(checkpoint['states'][0])
            d.load_state_dict(checkpoint['states'][1])
            with tempfile.TemporaryDirectory() as tmp:
                png = Path(tmp)/'replay.png'
                snapshot(g, z, png)
                require(digest(png) == digest(src/(file+'.png')), 'Grid mismatch')
                shutil.copyfile(png, out/(file+'.png'))
            with torch.no_grad():
                images = g(z)
                require(torch.isfinite(images).all() and images.shape == (16,3,64,64),
                        'Invalid generated images')
                samples[epoch] = pixel_spread(images)
                require(pixel_spread(images[:1].expand_as(images)) == 0, 'Control failed')
        snapshot(g, fresh, out/'fresh-29.png')
        report[name] = dict(epochs=len(history), updates=sum(r['updates'] for r in history),
                            training_examples=sum(r['examples'] for r in history),
                            training_seconds=sum(r['seconds'] for r in history),
                            generator_parameters=sum(p.numel() for p in g.parameters()),
                            discriminator_parameters=sum(p.numel() for p in d.parameters()),
                            mean_pairwise_RGB_difference=samples,
                            final_checkpoint_sha256=digest(src/'epoch-30.pt'))
    (dest/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
