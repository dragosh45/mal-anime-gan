"""Audit all matched rounds, sampling grids and loss components for C and P."""
from pathlib import Path
import math
import json
import shutil
import tempfile
import torch

from train_quality import Translations
from train_baseline import baseline_state, snapshot, digest
from perceptual import Perceptual
from diagnose_quality import levels, measure
from verify_baseline import require, MILESTONES


def read_log(folder, name):
    return json.loads((folder/name).read_text())


@torch.inference_mode()
def verify_quality(root=Path('runs'), dest=Path('results/quality-30'), arms=("C","P")):
    torch.set_num_threads(1)
    reference = root/'baseline-bn-30'
    cfg = read_log(reference, 'config.json')
    ref = read_log(reference,'history.json')
    require(cfg['model']=='A-BN' and cfg['seed']==28 and cfg['batch']==32 and
            cfg['train']==13623 and len(ref)==30,'Bad baseline')
    require(len({h['order_sha256'] for h in ref})==30, 'Repeated baseline permutations')
    fresh = torch.randn(16,32,1,1,generator=torch.Generator().manual_seed(29))
    report = {}
    for name in arms:
        folder = root/f'quality-{name}-30'
        out = dest/name
        config = read_log(folder,'config.json')
        trial = Translations() if name=='C' else Perceptual(1.6)
        require(config==dict(cfg,model=trial.name,intervention=trial.config),'Wrong training settings')
        history = read_log(folder,'history.json')
        require(len(history)==30, 'Training incomplete')
        require(digest(folder/'epoch-00.png')==digest(reference/'epoch-00.png'),'Different initialization')
        metrics = {}
        g,d,_,_ = baseline_state(True)
        g.eval()
        for epoch, (row, old) in enumerate(zip(history,ref,strict=True), 1):
            values = read_log(folder, f'losses-{epoch:02}.json')
            require(row['epoch']==epoch and row['updates']==426 and row['examples']==13623
                    and row['order_sha256']==old['order_sha256'], 'Wrong schedule or order')
            require([v[0] for v in values]==[32]*425+[23], 'Wrong batch sizes')
            keys = ['mean_D','mean_G']
            if name=='P':
                keys += ['mean_adversarial','mean_weighted_feature']
                require(all(len(v)==5 and math.isclose(v[2],v[3]+v[4],rel_tol=1e-6)
                            and v[4]>=0 for v in values),'Wrong loss decomposition')
                if epoch==1 and (dest/'calibration.json').exists():
                    pilot = read_log(dest,'calibration.json')
                    require(pilot['weight']==trial.config['weight'] and
                            [v[1:] for v in values[:25]]==pilot['pilot'], 'Pilot replay mismatch')
            for index, key in enumerate(keys,1):
                mean = sum(v[0]*v[index] for v in values)/13623
                require(math.isfinite(mean) and row[key]==mean, 'Weighted mean mismatch')
            if epoch not in MILESTONES:
                continue
            stem = f'epoch-{epoch:02}'
            saved, baseline = (torch.load(src/(stem+'.pt'),weights_only=True)
                               for src in (folder,reference))
            require(saved['history']==history[:epoch] and saved['config']==config,'Wrong checkpoint')
            require(torch.equal(saved['fixed'],baseline['fixed']) and
                    torch.equal(saved['rng'],baseline['rng']),'Mismatched RNG or inputs')
            g.load_state_dict(saved['states'][0])
            d.load_state_dict(saved['states'][1])
            z = saved['fixed']
            with tempfile.TemporaryDirectory() as tmp:
                png = Path(tmp)/'replay.png'
                snapshot(g,z,png)
                require(digest(png)==digest(folder/(stem+'.png')), 'Grid mismatch')
            metrics[epoch] = measure(levels(g(z)))
        out.mkdir(parents=True,exist_ok=True)
        for file in ['config.json','history.json'] + [f'epoch-{ep:02}.png' for ep in MILESTONES]:
            shutil.copyfile(folder/file,out/file)
        snapshot(g,fresh,out/'fresh-29.png')
        report[name] = dict(epochs=len(history), updates=sum(h['updates'] for h in history),
                            training_examples=sum(h['examples'] for h in history),
                            training_seconds=sum(h['seconds'] for h in history),
                            generator_parameters=sum(p.numel() for p in g.parameters()),
                            discriminator_parameters=sum(p.numel() for p in d.parameters()),
                            fixed=metrics, final_checkpoint_sha256=digest(folder/'epoch-30.pt'))
    if set(arms)=={'C','P'}:
        (dest/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


if __name__ == "__main__":
    print(json.dumps(verify_quality(),indent=2))
