"""Export one fixed-input feature map for the MAL study workbook."""
import json
from pathlib import Path

import torch

from train_baseline import baseline_state, digest


def trace():
    root = Path(__file__).resolve().parent
    checkpoint = root / 'runs/baseline-bn-30/epoch-30.pt'
    results = root / 'results/baseline-30'
    expected = json.loads((results/'summary.json').read_text())['A-BN']['final_checkpoint_sha256']
    if digest(checkpoint) != expected:
        raise ValueError('Unexpected checkpoint')
    torch.set_num_threads(1)
    saved = torch.load(checkpoint, weights_only=True)
    g = baseline_state(True)[0]
    g.load_state_dict(saved['states'][0])
    g.eval()
    with torch.inference_mode():
        z = saved['fixed']
        raw = g[0](z)
        bn = g[1](raw)
        active = g[2](bn)
        torch.testing.assert_close(active, bn.clamp_min(0))
        torch.testing.assert_close(g[3:](active), g(z))
        assert raw.shape == bn.shape == active.shape == (16, 64, 4, 4)
        report = dict(epoch=30, fixed_input=0, channel=0, mode='eval',
                      checkpoint_sha256=expected,
                      maps=[t[0, 0].tolist() for t in (raw, bn, active)])
    path = results/'A-BN'/'activation-example.json'
    path.write_text(json.dumps(report, indent=2)+'\n')
    print(torch.stack([raw[0,0], bn[0,0], active[0,0]]))


if __name__ == '__main__':
    trace()
