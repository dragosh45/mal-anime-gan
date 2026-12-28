"""Calibrate loss weight on training batches at the A-BN epoch 5 checkpoint."""
import json
import statistics
import time
from pathlib import Path
import torch
from torch.nn import functional as F
from anime_data import TrainingImages
from train_baseline import baseline_state
from perceptual import Perceptual
from pilot import update


def calibrate(archive, manifests, checkpoint):
    torch.set_num_threads(1)
    torch.manual_seed(28)
    trial = Perceptual(1.)
    ds = TrainingImages(archive,manifests)
    rng = torch.Generator().manual_seed(2820)
    ids = torch.randperm(len(ds),generator=rng)[:256]
    try:
        batches = [torch.stack([ds[int(j)] for j in batch]) for batch in ids.split(32)]
    finally:
        ds.zip.close()
    g,d,_,_ = baseline_state(True)
    saved = torch.load(checkpoint,weights_only=True)
    if saved["config"]["model"] != "A-BN" or len(saved["history"])!=5:
        raise ValueError("Expected A-BN at epoch 5")
    g.load_state_dict(saved["states"][0])
    d.load_state_dict(saved["states"][1])
    d.requires_grad_(False)
    rows = []
    for batch in batches:
        fake = g(torch.randn(32,32,1,1,generator=rng))
        adversarial = F.softplus(-d(fake)).mean()
        feature = trial.penalty(batch,fake)
        def norm(loss):
            gradients = torch.autograd.grad(loss, tuple(g.parameters()),retain_graph=True)
            return torch.stack([x.square().sum() for x in gradients]).sum().sqrt().item()
        a,b = norm(adversarial),norm(feature)
        rows.append(dict(adversarial=float(adversarial.detach()), feature=float(feature.detach()),
                         adv_norm=a, feature_norm=b, ratio=a/b))
    ratio = statistics.median(row['ratio'] for row in rows)
    # Aim for half the adversarial gradient norm at this reference, rounded to 2 sig. figs.
    return dict(seed=2820,rows=rows,median_ratio=ratio,weight=float(f"{0.5*ratio:.2g}"))


if __name__ == "__main__":
    archive,manifests = Path("data/anime-faces-v1.zip"),Path("data/grouped")
    result = calibrate(archive,manifests,Path("runs/baseline-bn-30/epoch-05.pt"))
    print(result,flush=True)
    trial = Perceptual(result["weight"])
    torch.manual_seed(28)
    state = baseline_state(True)
    torch.randn(16,32,1,1)
    ds = TrainingImages(archive,manifests)
    ids = torch.randperm(len(ds))[:32*25]
    batches = [torch.stack([ds[int(i)] for i in batch]) for batch in ids.split(32)]
    ds.zip.close()
    pilot = []
    for i,batch in enumerate(batches):
        if i==5:
            start=time.perf_counter()
        pilot.append(update(state,batch,**trial.options(1)))
    result.update(seconds_for_20=time.perf_counter()-start, pilot=pilot)
    dest=Path("results/quality-30")
    dest.mkdir(parents=True,exist_ok=True)
    (dest/"calibration.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["seconds_for_20"],pilot[-1])
