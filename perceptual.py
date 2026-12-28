"""Frozen, unpaired perceptual statistics for the P training arm."""
from pathlib import Path
import torch
from torch.nn import functional as F
import torchvision
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

from train_baseline import digest


def frozen_encoder(factory, weights, sha256):
    # Do not consume the random stream shared by the compared training runs.
    with torch.random.fork_rng(devices=[]):
        model = factory(weights=None)
        path = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.split("/")[-1]
        if not path.exists():
            weights.get_state_dict(progress=True,check_hash=True)
        if digest(path) != sha256:
            raise ValueError(f"Unexpected pretrained file: {path.name}")
        model.load_state_dict(torch.load(path, weights_only=True,map_location="cpu"))
    return model.eval().requires_grad_(False)


class Perceptual:
    name = "P"
    sha256 = "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"

    def __init__(self, weight):
        if not 0 < weight < float("inf"):
            raise ValueError("Invalid perceptual loss weight")
        self.config = dict(weight=weight, encoder="MobileNet_V3_Small_Weights.IMAGENET1K_V1",
                           torchvision=str(torchvision.__version__),sha256=self.sha256,
                           blocks=[0,1,3], epsilon=1e-6, input_size=64,
                           mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        model = frozen_encoder(mobilenet_v3_small,MobileNet_V3_Small_Weights.IMAGENET1K_V1,
                               self.sha256)
        self.encoder = model.features[:4].eval()
        self.mean = torch.tensor(self.config["mean"]).view(1,3,1,1)
        self.std = torch.tensor(self.config["std"]).view(1,3,1,1)

    def statistics(self, x):
        x = ((x+1)*0.5 - self.mean) / self.std
        stats = []
        for i, block in enumerate(self.encoder):
            x = block(x)
            if i in self.config["blocks"]:
                mu = x.mean((0,2,3))
                variance = (x*x).mean((0,2,3)) - mu.square()
                sigma = (variance.clamp_min(0)+self.config["epsilon"]).sqrt()
                stats.append(torch.cat((mu,sigma)))
        return stats

    def penalty(self, real, fake):
        with torch.no_grad():
            targets = self.statistics(real)
        generated = self.statistics(fake)
        # Match population statistics. There is no paired target for any latent.
        errors = [F.l1_loss(a,b) for a,b in zip(generated,targets,strict=True)]
        return self.config["weight"] * torch.stack(errors).mean()

    def options(self, epoch):
        return dict(penalty=self.penalty)
