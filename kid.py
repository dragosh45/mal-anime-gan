"""Inception features and a local implementation of polynomial kernel Inception distance."""
from pathlib import Path
import torch
from torch.nn import functional as F
import torchvision
from torchvision.models import inception_v3, Inception_V3_Weights

from train_baseline import digest

INC_HASH = "0cc3c7bd75056d25e46cba549dc184522069b81e9787eff6df84f397bd52a5ef"
INC_WEIGHTS = Inception_V3_Weights.IMAGENET1K_V1
SUBSETS, SIZE = 50, 100


def feature_model(root, device):
    root.mkdir(exist_ok=True, parents=True)
    file = root / INC_WEIGHTS.url.rsplit("/", 1)[1]
    if not file.exists():
        torch.hub.download_url_to_file(INC_WEIGHTS.url, str(file), hash_prefix=INC_HASH)
    if digest(file) != INC_HASH:
        raise ValueError("Inception weight fingerprint changed")
    # Match the torchvision pretrained builder, including its input transformation.
    model = inception_v3(init_weights=False, transform_input=True)
    model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    return model.requires_grad_(False).eval().to(device)


@torch.inference_mode()
def inception_features(model, images):
    if (images.dtype != torch.uint8 or images.shape[1:] != (3, 64, 64)
            or model.training or any(p.requires_grad for p in model.parameters())):
        raise ValueError("Require uint8 RGB 64px and frozen Inception in eval mode")
    transform = INC_WEIGHTS.transforms()
    device = next(model.parameters()).device
    # CPU transform shared by the drawings and all generated groups.
    result = torch.cat([model(transform(x).to(device)).cpu() for x in images.split(16)])
    if (result.shape != (len(images), 2048) or not torch.isfinite(result).all()
            or (result.norm(dim=1) == 0).any()):
        raise ValueError("Invalid features")
    return result


def kid_value(x, y):
    """Unbiased MMD squared, raw units. Remove only within-sample diagonals."""
    if x.ndim != 2 or x.shape != y.shape or len(x) < 2 or not x.size(1):
        raise ValueError("Need equal groups of at least two feature vectors")
    n, d = x.shape
    x, y = x.double(), y.double()

    def gram(a, b):
        return (1 + (a @ b.T) / d).pow(3)

    def off_diag(k):
        return (k.sum() - k.diagonal().sum()) / (n * (n - 1))

    return off_diag(gram(x, x)) + off_diag(gram(y, y)) - 2 * gram(x, y).mean()


def subset_plan(count, seed):
    if count < SIZE:
        raise ValueError("Too few images")
    rng = torch.Generator().manual_seed(seed)
    # Independent reference and candidate indices, reused across conditions.
    return torch.stack([torch.randperm(count, generator=rng)[:SIZE]
                        for _ in range(SUBSETS * 2)]).reshape(SUBSETS, 2, SIZE)


def kid_summary(reference, candidate, plan):
    if (reference.shape != candidate.shape or plan.shape != (SUBSETS, 2, SIZE)
            or plan.min() < 0 or plan.max() >= len(candidate)
            or (plan.sort(dim=-1).values.diff(dim=-1) == 0).any()):
        raise ValueError("Invalid sampling plan")
    values = torch.stack([kid_value(reference[a], candidate[b]) for a, b in plan])
    if not torch.isfinite(values).all():
        raise ValueError("Invalid KID")
    return dict(kid=float(values.mean()), subset_sd=float(values.std(correction=1)),
                subsets=values.tolist(), pair_distance=feature_spread(candidate))


def feature_spread(f):
    if len(f) < 2 or len(f) % 2:
        raise ValueError("Incomplete feature pairs")
    unit = F.normalize(f.double(), dim=1)
    return float((unit[::2] - unit[1::2]).norm(dim=1).mean())
