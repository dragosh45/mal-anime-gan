"""Use the same data, loss and epoch loop as A and A-BN."""
import argparse
import json
from pathlib import Path

import torch

from pilot import run
from style_gan import style_state
from train_baseline import train, digest, check_gradients


def validate_inputs(archive, manifests, reference):
    cfg = json.loads((reference/'config.json').read_text())
    if (digest(archive) != cfg['archive_sha256'] or
            digest(manifests/'train.csv') != cfg['train_sha256']):
        raise ValueError('Inputs differ from A-BN')


def pilot_state():
    state = style_state()
    for opt in state[2:]:
        opt.register_step_pre_hook(check_gradients)
    return state


def check_endpoints(g, z):
    with torch.inference_mode():
        center = g.mean_style()
        full = g(z)
        zero = g(z, 0, center)
        assert torch.equal(full, g(z, 1, center))
        torch.testing.assert_close(zero, zero[:1].expand_as(zero), atol=1e-5, rtol=0)
        assert (full.std(dim=0).mean() > 0).item()
        assert torch.equal(g.styles(z, 0, center), center.expand(len(z), -1))
        return float((zero - zero[:1]).abs().max())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    archive, manifests = Path('data/anime-faces-v1.zip'), Path('data/grouped')
    validate_inputs(archive, manifests, Path('results/baseline-30/A-BN'))
    if args.pilot:
        out = Path('runs/style-pilot')
        result = run(archive, manifests, out, factory=pilot_state)
        saved = torch.load(out/'baseline.pt', weights_only=True)
        g = style_state()[0].eval()
        g.load_state_dict(saved['states'][0])
        result.update(model='B', parameters=sum(p.numel() for p in g.parameters()),
                      psi_1_identical=True, psi_0_max_difference=check_endpoints(g, saved['fixed']))
        (out/'pilot.json').write_text(json.dumps(result, indent=2)+'\n')
        print(result)
    else:
        train(archive, manifests, Path('runs/style-30'), resume=args.resume, style_factory=style_state)
