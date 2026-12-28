"""Matched A-BN follow-ups. C shifts both sources. P adds a frozen feature loss."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from train_baseline import train, digest


def translate(batch, rng, radius=2):
    # Gather is differentiable in the original pixels. The offsets are constants.
    n, c, h, w = batch.shape
    padded = F.pad(batch, (radius,)*4, mode="reflect")
    dy, dx = torch.randint(0, 2*radius+1, (2,n,1,1), generator=rng)
    y = torch.arange(h)[None,:,None] + dy
    x = torch.arange(w)[None,None,:] + dx
    indices = (y*(w+2*radius) + x).reshape(n,1,h*w)
    return padded.flatten(2).gather(2,indices.expand(-1,c,-1)).reshape(n,c,h,w)


class Translations:
    name = "C"
    def __init__(self, seed=28):
        self.config = dict(radius=2, seed_base=1000 * seed, padding="reflect", reuse_fake_shift=True)

    def options(self, epoch):
        rng = torch.Generator().manual_seed(self.config['seed_base'] + epoch)
        return dict(transform=lambda batch: translate(batch,rng,self.config['radius']))


def quality_run(trial, resume=False):
    archive, manifests = Path("data/anime-faces-v1.zip"), Path("data/grouped")
    reference = json.loads(Path("results/baseline-30/A-BN/config.json").read_text())
    if (digest(archive) != reference['archive_sha256'] or
            digest(manifests/'train.csv') != reference['train_sha256']):
        raise ValueError('Data differ from A-BN')
    train(archive, manifests, Path('runs')/f'quality-{trial.name}-30',
          normalize=True, resume=resume, trial=trial)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',choices=['C','P'])
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.model == 'C':
        trial = Translations()
    else:
        from perceptual import Perceptual
        trial = Perceptual(1.6)
    quality_run(trial, args.resume)
