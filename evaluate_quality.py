"""Exploratory validation for fixed endpoints. No access to test images."""
import hashlib
import tempfile
import json
from pathlib import Path
import math
import torch
from torch.nn import functional as F
import torchvision
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

from anime_data import TrainingImages, fingerprint
from pilot import grid
from train_baseline import baseline_state, digest
from style_gan import style_state
from perceptual import frozen_encoder, Perceptual
from diagnose_quality import COUNT, LATENT_SEED, VALIDATION_SEED, validation_images, measure, levels, translations

EVAL_HASH = "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934"
RUN_DIRS = {"A":"baseline-30", "A-BN":"baseline-bn-30", "B":"style-30",
            "C":"quality-C-30", "P":"quality-P-30"}


def mmd2(real, generated):
    """Unbiased two-sample U statistic. Finite-sample estimates may be negative."""
    def kernel(x,y):
        return (1 + x.double() @ y.double().T).pow(3)
    def within(x):
        if len(x)<2:
            raise ValueError("Need at least two observations per group")
        k = kernel(x,x)
        return (k.sum()-k.diagonal().sum())/(len(x)*(len(x)-1))
    return float(within(real)+within(generated)-2*kernel(real,generated).mean())


def pair_distance(x):
    return float((x[::2]-x[1::2]).norm(dim=1).mean())


def column_alternation(images):
    """Mean absolute even vs odd column difference, per row, on the 56×56 interior."""
    inner = images[:, :, 4:-4, 4:-4]
    delta = inner[:, :, :, ::2].mean(-1) - inner[:, :, :, 1::2].mean(-1)
    return float(delta.abs().mean())


def train_index(archive, manifests):
    """One local index of 16x16 RGB averages. Only numeric distances are exported."""
    ds = TrainingImages(archive,manifests)
    try:
        if len(ds)!=13623:
            raise ValueError("Wrong number of training images")
        bank = torch.empty(len(ds),3*16*16)
        for start in range(0,len(ds),64):
            batch = torch.stack([ds[i] for i in range(start,min(start+64,len(ds)))])
            bank[start:start+len(batch)] = F.avg_pool2d(levels(batch),4).flatten(1)
        return bank, {r["sha256"] for r in ds.rows}
    finally:
        ds.zip.close()


def compare_copies(images, bank, hashes):
    full = images.byte().permute(0,2,3,1).contiguous().numpy()
    matches = sum(fingerprint(x) in hashes for x in full)
    query = F.avg_pool2d(images[:16],4).flatten(1)
    distances = torch.cdist(query,bank)/math.sqrt(bank.shape[1])
    rmse, ids = distances.min(dim=1)
    return dict(exact_training_matches=matches, nearest_16x16_rmse=rmse.tolist()), ids


def validation_encoder(cache=None):
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    model = frozen_encoder(efficientnet_b0,weights,EVAL_HASH)
    model.classifier = torch.nn.Identity()
    preprocess = weights.transforms()
    def features(images):
        key = None
        if cache is not None:
            cache.mkdir(exist_ok=True,parents=True)
            spec = (EVAL_HASH, str(preprocess), str(torch.__version__), str(torchvision.__version__),
                    tuple(images.shape), "pooled-unit-v1")
            h = hashlib.sha256(repr(spec).encode())
            h.update(images.byte().contiguous().numpy().tobytes())
            key = cache/(h.hexdigest()+".pt")
            if key.exists():
                f = torch.load(key,weights_only=True,map_location="cpu")
                if f.shape != (len(images),1280) or not torch.allclose(f.norm(dim=1),torch.ones(len(f)),atol=1e-5):
                    raise ValueError("Invalid cached embeddings")
                return f
        rows = [model(preprocess(x.byte())) for x in images.split(16)]
        f = torch.cat(rows)
        if f.shape != (len(images),1280) or not torch.isfinite(f).all() or (f.norm(dim=1)==0).any():
            raise ValueError("Bad evaluation features")
        f = F.normalize(f,dim=1)
        if key is not None:
            # Concurrent notebook review and CLI verification can request the same key.
            with tempfile.NamedTemporaryFile(dir=cache,delete=False) as stream:
                tmp = Path(stream.name)
                try:
                    torch.save(f,stream)
                except BaseException:
                    tmp.unlink(missing_ok=True)
                    raise
            tmp.replace(key)
        return f
    return features


@torch.inference_mode()
def evaluate(archive, manifests, root, dest, arms=("A","A-BN","B","C","P"), *, matched=None, matched_epochs=None):
    if matched_epochs is not None and (matched is None or matched_epochs.keys() != matched.keys()
                                       or set(matched_epochs.values()) != {30, 60}):
        raise ValueError("Duration checks require aligned 30 and 60 epoch endpoints")
    torch.set_num_threads(1)
    dest.mkdir(parents=True,exist_ok=True)
    ref = json.loads((root/RUN_DIRS['A-BN']/'config.json').read_text())
    real, manifest = validation_images(archive,manifests,ref)
    other,_ = validation_images(archive,manifests,ref,second_group=True)
    encode = validation_encoder(root/"quality-features")
    statistic_probe = Perceptual(1.0)
    def feature_gap(images):
        # Unweighted training objective on new batches, separate from the evaluator.
        losses = [statistic_probe.penalty(a/127.5-1,b/127.5-1)
                  for a,b in zip(real.split(32),images.split(32),strict=True)]
        return float(torch.stack(losses).mean())
    features = encode(real)
    control = encode(other)
    repeated = features[:1].expand_as(features)
    report = dict(count=COUNT,latent_seed=LATENT_SEED,validation_seed=VALIDATION_SEED,
                  validation_sha256=manifest,encoder="EfficientNet_B0_Weights.IMAGENET1K_V1",
                  encoder_sha256=EVAL_HASH,torchvision=str(torchvision.__version__),
                  transform="official uint8 RGB resize 256 bicubic, center crop 224, ImageNet normalization",
                  reference=dict(**measure(real),pair_distance=pair_distance(features)),
                  real_control=dict(mmd2=mmd2(features,control),pair_distance=pair_distance(control),
                                    feature_gap=feature_gap(other)),
                  repeated_control=dict(mmd2=mmd2(features,repeated),pair_distance=pair_distance(repeated)),
                  conditions={})
    if report['repeated_control']['pair_distance'] != 0:
        raise ValueError('Repeated control failed')
    print("Validation controls",report["real_control"],report["repeated_control"],flush=True)
    z = torch.randn(COUNT,32,1,1,generator=torch.Generator().manual_seed(LATENT_SEED))
    bank, hashes = train_index(archive,manifests)
    neighbors = {}
    if matched is not None:
        report["reference"]["column_alternation"] = column_alternation(real)
    for name in (arms if matched is None else matched):
        epoch = 30 if matched_epochs is None else matched_epochs[name]
        if matched is None:
            file = root/RUN_DIRS[name]/'epoch-30.pt'
        else:
            folder, expected = matched[name]
            file = folder/f'epoch-{epoch:02}.pt'
        saved = torch.load(file,weights_only=True)
        cfg = saved['config']
        if len(saved["history"]) != epoch or saved["history"][-1]["epoch"] != epoch:
            raise ValueError("Incomplete run "+name)
        if matched is None:
            if (cfg['model'] != ('pilot-A' if name=='A' else name) or
                    any(cfg[k]!=ref[k] for k in ref if k!='model')):
                raise ValueError("Unmatched run "+name)
            g,d,_,_ = style_state() if name=='B' else baseline_state(name!="A")
        else:
            if cfg != expected or any(cfg[k]!=ref[k] for k in ref if k not in ('seed','model')):
                raise ValueError("Unmatched run "+name)
            g,d,_,_ = baseline_state(True,resize="output_layer" in cfg)
        for model, weights in zip((g,d),saved['states'][:2]):
            model.load_state_dict(weights)
            model.eval()
        center = g.mean_style(10000,2801) if name=='B' else None
        for psi in ((1.0,0.7,0.4) if name=='B' else (1.0,)):
            key = name if psi==1 else f"B-{psi}"
            raw = torch.cat([g(batch) if psi==1 else g(batch,psi,center) for batch in z.split(32)])
            grid(raw,dest/f"{key}.png")
            images = levels(raw)
            f = encode(images)
            copies, ids = compare_copies(images,bank,hashes)
            neighbors[key] = ids.tolist()
            values = dict(**measure(images), **copies, mmd2=mmd2(features,f),
                          pair_distance=pair_distance(f), feature_gap=feature_gap(images),
                          # Descriptive stability check on disjoint, aligned groups of 64.
                          subset_mmd2=[mmd2(x,y) for x,y in
                                       zip(features.split(64),f.split(64),strict=True)],
                          checkpoint_sha256=digest(file),
                          shift_generated=translations(d, images),shift_validation=translations(d,real))
            if matched is not None:
                values.update(column_alternation=column_alternation(images),seed=cfg["seed"],model=cfg["model"])
            report["conditions"][key] = values
            print(key,values["mmd2"],values["pair_distance"],values["exact_training_matches"],flush=True)
    # Private neighbor indices belong beside the local run data.
    index_name = "quality-neighbor-indices.json" if matched is None else "resize-neighbor-indices.json"
    if matched_epochs is not None:
        index_name = "duration-neighbor-indices.json"
    (root/index_name).write_text(json.dumps(neighbors,indent=2)+'\n')
    (dest/'validation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


if __name__ == "__main__":
    evaluate(Path("data/anime-faces-v1.zip"), Path("data/grouped"), Path("runs"),
             Path("results/quality-30/validation"))
