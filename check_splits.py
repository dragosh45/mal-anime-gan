"""Verify the splits and flag visually similar images for review without exporting pixels."""
from collections import defaultdict
from pathlib import Path
import csv
import json
from zipfile import ZipFile

import numpy as np
from PIL import Image

from anime_data import decode, fingerprint


def check(archive, manifests):
    seen = set()
    signatures = defaultdict(list)
    with ZipFile(archive) as z:
        members = z.infolist()
        for split in ("train", "validation", "test"):
            with (manifests / f"{split}.csv").open() as f:
                for row in csv.DictReader(f):
                    pixels, _ = decode(z.read(members[int(row["index"])]))
                    key = fingerprint(pixels)
                    if key in seen or key != row["sha256"] or row["split"] != split:
                        raise ValueError(f"Overlap or manifest mismatch at {row['name']}")
                    seen.add(key)
                    small = Image.fromarray(pixels).convert("L").resize((9, 8), Image.Resampling.BILINEAR)
                    gray = np.asarray(small)
                    signature = np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes().hex()
                    signatures[signature].append((split, key))
    collisions = {k:v for k,v in signatures.items() if len(v)>1}
    cross = [k for k,v in collisions.items() if len({s for s,_ in v})>1]
    (manifests / "review.json").write_text(json.dumps(collisions, indent=2))
    report = dict(unique=len(seen), exact_overlap=0, dhash_collision_groups=len(collisions),
                  cross_split_candidates=len(cross))
    (manifests / "checks.json").write_text(json.dumps(report, indent=2)+"\n")
    return report


if __name__ == "__main__":
    import sys
    print(check(Path(sys.argv[1]), Path(sys.argv[2])))
