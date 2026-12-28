"""Reproduce the style checkpoints and export a paired, generated-only comparison."""
import json
import math
import shutil
import tempfile
from pathlib import Path

import torch
from PIL import Image

from pilot import grid
from style_gan import style_state
from train_style import check_endpoints
from train_baseline import digest, baseline_state
from verify_baseline import MILESTONES, pixel_spread, require


@torch.no_grad()
def feature_maps(g, z, dest):
    """Trace the first sample, channel zero, after each style block."""
    w = g.styles(z)
    x = g.constant.expand(len(w), -1, -1, -1)
    records, maps = [], []
    for block in g.blocks:
        x = block(x, w)
        scale, shift = block.affine(w).chunk(2, 1)
        plane = x[0, 0].clone()
        maps.append(plane)
        records.append(dict(side=plane.size(0), channels=x.size(1), gain=float(1+scale[0,0]),
                            shift=float(shift[0,0]), values=plane.tolist()))
    require(torch.equal(g.to_rgb(x), g(z)), 'Trace differs from normal synthesis')
    # One shared linear scale. Mid-grey denotes zero, white the largest magnitude.
    bound = max(float(p.abs().max()) for p in maps)
    require(bound > 0 and math.isfinite(bound), 'Invalid activation scale')
    for plane in maps:
        grey = ((plane / bound + 1) * 127.5).round().byte()
        raster = grey.repeat_interleave(128//len(plane), 0).repeat_interleave(128//len(plane), 1)
        Image.fromarray(raster.numpy()).save(dest/f'map-{len(plane)}.png')
    rgb = ((g.to_rgb(x)[0]+1)*127.5).round().byte().permute(1,2,0)
    Image.fromarray(rgb.numpy()).save(dest/'first.png')
    trace = dict(sample=0, channel=0, symmetric_limit=bound, layers=records)
    (dest/'trace.json').write_text(json.dumps(trace, indent=2)+'\n')


@torch.no_grad()
def style_sensitivity(g, z, center, dest):
    """Replace styles for one group of blocks, keeping all other inputs fixed."""
    w = g.styles(z)
    def replace_at(sides):
        x = g.constant.expand(len(z), -1, -1, -1)
        for block, side in zip(g.blocks, (4, 8, 16, 32, 64), strict=True):
            x = block(x, center.expand_as(w) if side in sides else w)
            require(x.shape[-2:]==(side,side), 'Block size mismatch')
        return g.to_rgb(x)
    low, high = (4,8), (16,32,64)
    full = g(z)
    require(torch.equal(full, replace_at(())), 'Unmodified style mismatch')
    require(torch.equal(g(z, 0, center), replace_at(low+high)), 'All-mean style mismatch')
    def levels(x):
        return ((x+1)*127.5).clamp(0,255).round()
    result = {}
    for name, group in [('early',low), ('late',high)]:
        altered = replace_at(group)
        changes = (levels(full)-levels(altered)).abs().mean(dim=(1,2,3))
        require(torch.isfinite(changes).all(), 'Bad style sensitivity')
        result[name] = dict(sides=group, per_input=changes.tolist(), mean=changes.mean().item())
        grid(altered, dest/f'mean-{name}.png')
    return result


@torch.no_grad()
def verify_style(root=Path('runs'), dest=Path('results/style-30')):
    torch.set_num_threads(1)
    src, ref = root/'style-30', root/'baseline-bn-30'
    def read(folder, file):
        return json.loads((folder/file).read_text())
    config = read(src,'config.json')
    history, reference = (read(s,'history.json') for s in (src, ref))
    require(config['model']=='B' and dict(config, model='A-BN') == read(ref,'config.json'),
            'Configuration mismatch')
    require(len(history)==len(reference)==30 and config['train']==13623 and config['batch']==32,
            'Incomplete runs or wrong input size')
    for epoch, (row, old) in enumerate(zip(history, reference), 1):
        values = read(src, f'losses-{epoch:02}.json')
        require(row['epoch']==old['epoch']==epoch and row['updates']==old['updates']==426
                and row['examples']==old['examples']==13623 and
                row['order_sha256']==old['order_sha256'], 'Mismatched training order or budget')
        require([v[0] for v in values]==[32]*425+[23], 'Wrong batch sizes')
        for index, key in [(1,'mean_D'), (2,'mean_G')]:
            mean = sum(v[0]*v[index] for v in values)/13623
            require(math.isfinite(mean) and mean==row[key], 'Loss log mismatch')
    require(len({h['order_sha256'] for h in history})==30, 'Repeated shuffle')
    dest.mkdir(parents=True, exist_ok=True)
    if (root/'style-pilot'/'pilot.json').exists():
        pilot = read(root/'style-pilot','pilot.json')
        require(pilot['model']=='B' and pilot['next_step_matches']
                and pilot['archive_sha256']==config['archive_sha256']
                and pilot['seed']==config['seed'] and pilot['timed_steps']==100
                and pilot['warmup']==5, 'Wrong pilot record')
        require(read(root/'style-pilot', 'losses.json') ==
                [v[1:] for v in read(src, 'losses-01.json')[:105]], 'Pilot replay mismatch')
        shutil.copyfile(root/'style-pilot'/'pilot.json',dest/'pilot.json')
    for file in ('config.json','history.json'):
        shutil.copyfile(src/file, dest/file)
    g, d, _, _ = style_state()
    g.eval()
    spreads = {}
    fixed = None
    bn = baseline_state(True)[0].eval()
    for epoch in MILESTONES:
        stem = f'epoch-{epoch:02}'
        checkpoint, baseline = (torch.load(s/(stem+'.pt'), weights_only=True) for s in (src,ref))
        require(checkpoint['config']==config and checkpoint['history']==history[:epoch]
                and baseline['history']==reference[:epoch] and baseline['config']==dict(config,model='A-BN'),
                'Wrong checkpoint')
        z = checkpoint['fixed']
        if fixed is None:
            fixed = z
        require(torch.equal(z, fixed) and torch.equal(z, baseline['fixed']) and torch.equal(checkpoint['rng'], baseline['rng']),
                'Fixed input or training RNG mismatch')
        g.load_state_dict(checkpoint['states'][0])
        d.load_state_dict(checkpoint['states'][1])
        images = g(z)
        require(images.shape==(16,3,64,64) and torch.isfinite(images).all(), 'Bad images')
        with tempfile.TemporaryDirectory() as tmp:
            replay = Path(tmp)/'replay.png'
            grid(images, replay)
            require(digest(replay)==digest(src/(stem+'.png')), 'Grid mismatch')
            shutil.copyfile(replay, dest/(stem+'.png'))
            bn.load_state_dict(baseline['states'][0])
            grid(bn(z), replay)
            require(digest(replay)==digest(ref/(stem+'.png')), 'A-BN grid mismatch')
        spreads[epoch] = pixel_spread(images)
    endpoint = check_endpoints(g,z)
    feature_maps(g,z,dest)
    center = g.mean_style(10000, seed=2801)
    fresh = torch.randn(16,32,1,1,generator=torch.Generator().manual_seed(29))
    distances = {}
    for name, latent in [('fixed',z), ('fresh',fresh)]:
        row = {'A-BN': pixel_spread(bn(latent))}
        for psi in (1.0,0.7,0.4,0.0):
            sample = g(latent, psi, center)
            require(torch.isfinite(sample).all(), 'Invalid truncated sample')
            row[str(psi)] = pixel_spread(sample)
            if name=='fixed' and psi!=1:
                grid(sample, dest/f'psi-{round(10*psi):02}.png')
            if name=='fresh' and psi==1:
                grid(sample, dest/'fresh-29.png')
        require(row['0.0']==0, 'Identical-image control failed')
        distances[name] = row
    report = dict(style_sensitivity=style_sensitivity(g,z,center,dest),
                  epochs=len(history), updates=sum(h['updates'] for h in history),
                  training_examples=sum(h['examples'] for h in history),
                  training_seconds=sum(h['seconds'] for h in history),
                  generator_parameters=sum(p.numel() for p in g.parameters()),
                  discriminator_parameters=sum(p.numel() for p in d.parameters()),
                  mean_pairwise_RGB_difference=spreads, truncation_RGB_difference=distances,
                  psi_1_identical=True, psi_0_max_difference=endpoint, center_seed=2801,
                  center_count=10000, fresh_seed=29, final_checkpoint_sha256=digest(src/'epoch-30.pt'))
    (dest/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__ == '__main__':
    print(json.dumps(verify_style(),indent=2))
