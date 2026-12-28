"""Recompute the recorded scores from private features, without opening test pixels."""
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch

from train_baseline import digest
from final_eval import check_lock, tensor_hash, N_FINAL, FINAL_SEEDS, subset_plan


def separate_estimate(x, y, indices):
    """NumPy calculation with triangular within-group sums and a joint Gram matrix."""
    scores = []
    for a,b in indices:
        sample = np.concatenate((x[a],y[b])).astype(np.float64)
        n = len(a)
        k = (sample @ sample.T / 2048 + 1.) ** 3
        within = np.triu(k[:n,:n],1).sum()+np.triu(k[n:,n:],1).sum()
        scores.append(2*within/(n*(n-1))-2*k[:n,n:].sum()/n**2)
    return np.array(scores)


def verify_final_outputs(root, out):
    lock = json.loads((out/"locked.json").read_text())
    report = json.loads((out/"scores.json").read_text())
    lock_id = digest(out/"locked.json")
    if (report["lock_sha256"] != lock_id or digest(out/"pilot.json") != lock["pilot_sha256"]
            or list(lock["conditions"]) != list(report["conditions"])):
        raise ValueError("Lock or group mismatch")
    private = root/"final-private"/lock_id
    plan = subset_plan(N_FINAL, FINAL_SEEDS["subsets"])
    if tensor_hash(plan) != lock["indices_sha256"]:
        raise ValueError("Subset indices changed")

    def get(label, row=None):
        record = torch.load(private/(label+".pt"),map_location="cpu",weights_only=True)
        f = record["features"]
        if (f.shape != (1000,2048) or tensor_hash(f) != record["output"] or
                row and (record["input"] != row["rgb_sha256"] or record["output"] != row["features_sha256"])):
            raise ValueError("Bad features for " + label)
        return f.numpy()

    real, other = get("test"), get("validation")

    def verify_group(row, f):
        values = separate_estimate(real, f, plan.numpy())
        np.testing.assert_allclose(values, row["subsets"], rtol=0, atol=1e-10)
        unit = f.astype(np.float64)
        unit /= np.linalg.norm(unit,axis=1,keepdims=True)
        spread = np.linalg.norm(unit.reshape(-1,2,2048)[:,0]-unit.reshape(-1,2,2048)[:,1],axis=1).mean()
        np.testing.assert_allclose([values.mean(),values.std(ddof=1),spread],
                                   [row["kid"],row["subset_sd"],row["pair_distance"]],rtol=0,atol=1e-10)

    verify_group(report["validation_control"],other)
    verify_group(report["repeat_control"],np.repeat(other[:1],len(real),axis=0))
    for label, row in report["conditions"].items():
        if any(row[k]!=v for k,v in lock["conditions"][label].items()):
            raise ValueError("Settings changed for " + label)
        verify_group(row, get(label,row))
        with Image.open(out/(label+".png")) as img:
            if img.size!=(256,256) or img.mode!="RGB":
                raise ValueError("Invalid generated grid")
    print("Verified 15 conditions, both controls and 850 subset estimates against saved features.")
    return report


def write_summary(out, report):
    keys = ["model","seed","epoch","psi","run","checkpoint_sha256","generator_parameters","updates",
            "training_seconds","kid","subset_sd","pair_distance","column_alternation","pair_centered_8x8_RGB",
            "exact_training_matches"]
    with (out/"summary.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=["condition",*keys,"count","closest_rmse"],lineterminator="\n")
        writer.writeheader()
        for key,row in report["conditions"].items():
            writer.writerow(dict(condition=key,count=N_FINAL,closest_rmse=min(row["nearest_16x16_rmse"]),
                                 **{k: row[k] for k in keys}))


if __name__ == "__main__":
    root, out = Path("runs"), Path("results/final")
    device = json.loads((out/"locked.json").read_text())["feature_device"]
    check_lock(Path("data/anime-faces-v1.zip"),Path("data/grouped"),root,out,device)
    write_summary(out,verify_final_outputs(root,out))
