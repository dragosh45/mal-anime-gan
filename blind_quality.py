"""Build a local, model-blind inspection sheet. The reviewer keeps their own notes."""
import argparse
import json
from pathlib import Path
import secrets
import subprocess


def build(resize=False):
    work = Path("runs/blind-resize" if resize else "runs/blind-quality")
    work.mkdir(parents=True, exist_ok=True)
    names = ("A-BN", "C", "P")
    sets = ("fixed", "fresh", "validation")
    if resize:
        names = ("A-BN", "C", "R", "C-R")
        sets = ("validation-28","validation-128","fixed-28","fixed-128")
    key = work / "key.json"
    if not key.exists():
        rng = secrets.SystemRandom()
        mapping = {s: rng.sample(names, len(names)) for s in sets}
        with key.open("x") as stream:
            json.dump(mapping, stream, indent=2)
    order = json.loads(key.read_text())
    pages = []
    for number, group in enumerate(sets, 1):
        if sorted(order[group]) != sorted(names):
            raise ValueError("Invalid review order")
        paths = []
        for model in order[group]:
            folder = "baseline-30" if model == "A-BN" else "quality-30"
            if resize:
                kind, seed = group.split("-")
                path = (f"resize-30/validation/{model}-{seed}.png" if kind=="validation"
                        else f"resize-30/{model}-{seed}/epoch-30.png")
            elif group == "validation":
                path = f"quality-30/validation/{model}.png"
            else:
                file = "epoch-30" if group == "fixed" else "fresh-29"
                path = f"{folder}/{model}/{file}.png"
            paths.append("../../results/" + path)
        paths_str = ", ".join(json.dumps(path) for path in paths)
        pages.append(f'#sheet({number}, ({paths_str}), total:{len(sets)})')
    source = work / "sheet.typ"
    source.write_text('#import "../../docs/deliverables/blind_quality.typ": sheet\n' +
                      '\n#pagebreak()\n'.join(pages) + '\n')
    subprocess.run(["typst", "compile", "--root", ".", str(source),
                    str(work/"compare.pdf")], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resize",action="store_true",help="Compare the four output-layer conditions.")
    build(parser.parse_args().resize)
