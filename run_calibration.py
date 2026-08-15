"""Embed a dataset, pick the threshold at a target FAR, write the ROC.

    python3 run_calibration.py data/portrait
    python3 run_calibration.py data/egocentric --far 0.001

Run it on BOTH conditions and put the two numbers side by side. The drop
from portrait to egocentric is your measurable contribution -- it is the
number nobody else at the event will have, because they will quote a
benchmark figure from a model card.
"""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np

from embedder import Embedder
from calibrate import calibrate, report


def load_dataset(root):
    """root/<person>/*.jpg -> (embeddings, labels, n_missed)"""
    emb = Embedder()
    X, y, missed = [], [], 0
    for person_dir in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        imgs = sorted(person_dir.glob("*.jpg")) + sorted(person_dir.glob("*.png"))
        found = 0
        for img_path in imgs:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            v = emb.embed_one(img)
            if v is None:
                missed += 1
                continue
            X.append(v)
            y.append(person_dir.name)
            found += 1
        print(f"  {person_dir.name:<20} {found}/{len(imgs)} faces found")
    return np.asarray(X), np.asarray(y), missed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--far", type=float, default=0.001)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    print(f"Embedding {args.root} ...")
    X, y, missed = load_dataset(args.root)
    if len(X) == 0:
        raise SystemExit("no faces found -- check your images")

    n_people = len(set(y))
    print(f"\n{len(X)} embeddings, {n_people} people, "
          f"{missed} images with no detectable face "
          f"({missed / (len(X) + missed):.1%} detection miss rate)\n")

    if n_people < 2:
        raise SystemExit("need at least 2 people to form impostor pairs")

    res = calibrate(X, y, target_far=args.far)
    stem = args.out or Path(args.root).name
    report(res, out_png=f"{stem}_roc.png")

    with open(f"{stem}_threshold.json", "w") as f:
        json.dump({k: v for k, v in res.items()
                   if k not in ("genuine", "impostor")}, f, indent=2)
    print(f"  wrote {stem}_threshold.json")
    print(f"\n  -> put {res['threshold']:.4f} into ANNOUNCE_T in gallery.py")


if __name__ == "__main__":
    main()
