"""Audit matched runs and probe the final G layer on a constant spatial input."""
import json
import math
import shutil
import tempfile
from pathlib import Path

import torch
from PIL import Image

from train_baseline import baseline_state, snapshot, digest, RESIZE_HEAD
from train_quality import Translations
from train_resize import SEEDS, ARMS, run_folder
from verify_baseline import require, MILESTONES
from diagnose_quality import levels, measure, LATENT_SEED
from evaluate_quality import column_alternation, evaluate


def read_artifact(path):
    return json.loads(path.read_text())


def expected_settings(ref, arm, seed):
    settings = dict(ref, model=arm, seed=seed)
    if arm in ("R","C-R"):
        settings["output_layer"] = RESIZE_HEAD
    if arm in ("C","C-R"):
        settings["intervention"] = Translations(seed).config
    return settings


def check_epoch(folder, row, order, epoch):
    require(row["epoch"] == epoch and row["order_sha256"] == order and
            row["updates"] == 426 and row["examples"] == 13623, "Epoch or order mismatch")
    values = read_artifact(folder/f"losses-{epoch:02}.json")
    require([v[0] for v in values] == [32]*425+[23], "Incorrect batch sizes")
    require(all(len(v)==3 and all(math.isfinite(x) and x >= 0 for x in v[1:]) for v in values),
            "Invalid batch loss")
    for idx, key in enumerate(("mean_D","mean_G"), 1):
        require(row[key] == sum(v[0]*v[idx] for v in values)/13623, "Incorrect mean loss")


def rgb_save(tensor, path):
    Image.fromarray(tensor.byte().permute(1,2,0).contiguous().numpy()).save(path)


@torch.inference_mode()
def probe_head(g, resize, z, dest):
    """Suppress all spatial variation before the output layer, preserving channel means."""
    cut = -3 if resize else -2
    hidden = g[:cut](z)
    head = g[cut:]
    rgb = head(hidden)
    require(hidden.shape[1:] == (8,32,32) and torch.equal(rgb,g(z)), "Incorrect layer split")
    flat = hidden.mean((2,3),keepdim=True).expand_as(hidden).contiguous()
    uniform = levels(head(flat))
    if resize:
        require(measure(uniform)["parity_range"] == 0, "Resize created alternating interior pixels")
    # The visualization is a mean over all channels with a single display scale per map.
    plane = hidden[0].mean(0)
    gray = ((plane-plane.min())*255/(plane.max()-plane.min()).clamp_min(1e-8)).round()
    Image.fromarray(gray.byte().numpy()).save(dest/"hidden.png")
    rgb_save(levels(rgb)[0],dest/"portrait.png")
    rgb_save(uniform[0],dest/"flat.png")
    return dict(n=len(z), latent_seed=LATENT_SEED, channel_means=flat[0,:,0,0].tolist(),
                patch_rgb=uniform[0,:,30:32,30:32].permute(1,2,0).int().tolist(),
                grid=measure(uniform)["parity_range"],columns=column_alternation(uniform))


@torch.inference_mode()
def audit_resize(root, dest, *, epochs=30, seeds=SEEDS):
    """Replay random draws independently of checkpoints. Short runs are for smoke tests."""
    import hashlib
    torch.set_num_threads(1)
    ref = read_artifact(run_folder(root,"A-BN",28)/"config.json")
    require(ref["seed"]==28 and ref["model"]=="A-BN" and ref["train"]==13623 and
            ref["batch"]==32 and ref["torch"]==str(torch.__version__), "Unexpected reference")
    z = torch.randn(32,32,1,1,generator=torch.Generator().manual_seed(LATENT_SEED))
    report, matched = {}, {}
    for seed in seeds:
        for arm in ARMS:
            key = f"{arm}-{seed}"
            folder, out = run_folder(root,arm,seed), dest/key
            expected = expected_settings(ref,arm,seed)
            require(read_artifact(folder/"config.json")==expected, "Wrong configuration for "+key)
            history = read_artifact(folder/"history.json")
            require(len(history)>=epochs and (epochs<30 or len(history)==30), "Incomplete "+key)
            torch.manual_seed(seed)
            resize = arm in ("R","C-R")
            g,d,_,_ = baseline_state(True,resize)
            g.eval()
            fixed = torch.randn(16,32,1,1)
            out.mkdir(parents=True,exist_ok=True)
            traces = {}
            with tempfile.TemporaryDirectory() as tmp:
                png = Path(tmp)/"replay.png"
                snapshot(g,fixed,png)
                require(digest(png)==digest(folder/"epoch-00.png"),"Wrong initial G")
                for epoch,row in enumerate(history[:epochs],1):
                    order = torch.randperm(13623)
                    check_epoch(folder,row,hashlib.sha256(order.numpy().tobytes()).hexdigest(),epoch)
                    for ids in order.split(32):
                        torch.randn(len(ids),32,1,1)
                    if epoch not in MILESTONES:
                        continue
                    stem = f"epoch-{epoch:02}"
                    saved = torch.load(folder/(stem+".pt"),weights_only=True)
                    require(saved["config"]==expected and saved["history"]==history[:epoch],
                            "Wrong checkpoint metadata")
                    require(torch.equal(fixed,saved["fixed"]) and
                            torch.equal(saved["rng"],torch.get_rng_state()),"Random draws differ")
                    for model,state in zip((g,d), saved["states"][:2],strict=True):
                        model.load_state_dict(state)
                    snapshot(g,fixed,png)
                    require(digest(png)==digest(folder/(stem+".png")), "Checkpoint replay changed")
                    shutil.copyfile(png,out/(stem+".png"))
                    pix = levels(g(fixed))
                    traces[str(epoch)] = dict(**measure(pix),column_alternation=column_alternation(pix))
            if epochs == 30:
                for file in ("history.json","config.json"):
                    shutil.copyfile(folder/file,out/file)
                probe = probe_head(g, resize, z, out)
                matched[key] = (folder,expected)
                report[key] = dict(seed=seed,model=arm,epochs=epochs,
                                   updates=sum(r["updates"] for r in history),
                                   examples=sum(r["examples"] for r in history),
                                   training_seconds=sum(r["seconds"] for r in history),
                                   generator_parameters=sum(p.numel() for p in g.parameters()),
                                   discriminator_parameters=sum(p.numel() for p in d.parameters()),
                                   fixed=traces,probe=probe,
                                   checkpoint_sha256=digest(folder/"epoch-30.pt"))
            print("Verified",key,epochs,flush=True)
    if epochs == 30:
        (dest/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report,matched


def study_resize(archive, manifests, root, dest):
    summary, matched = audit_resize(root,dest)
    val = evaluate(archive,manifests,root,dest/"validation",matched=matched)
    for key, row in val["conditions"].items():
        require(row["checkpoint_sha256"]==summary[key]["checkpoint_sha256"],"Endpoint mismatch")
        with Image.open(dest/"validation"/(key+".png")) as sheet, Image.open(dest/key/"portrait.png") as face:
            require(sheet.crop((0,0,64,64)).tobytes()==face.tobytes(),"Probe input mismatch")
    return summary, val


if __name__ == '__main__':
    study_resize(Path('data/anime-faces-v1.zip'),Path('data/grouped'),Path('runs'),
                 Path('results/resize-30'))
