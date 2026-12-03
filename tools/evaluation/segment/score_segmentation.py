# Copyright 2026 SenseTime Group Inc. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Score saved segmentation predictions with the protocol of the paper.

The evaluation scripts (inference/benchmark/eval_seg_img2palette.py, both --format palette and --format legend)
write one class-id map per val image to <output_dir>/pred/<key>.png and report mIoU with each dataset's default
protocol. This script rescores those maps with the protocol used in the paper:

  CelebAMask-HQ  ground-truth background pixels are ignored; mIoU over the 18 face classes.
  COCO-Stuff     unlabeled ground-truth pixels are ignored (standard); predicted black (unlabeled) pixels take the
                 class of the nearest labelled predicted pixel (forced choice); mIoU over the 171 classes.

  --thin_radius 1 (default) also removes thin regions and refills them from the nearest kept pixel, with the rule of
  tools/evaluation/segment/rescore_thin_regions.py (class 0 is never removed), at the prediction's own resolution and
  after the forced choice on COCO-Stuff. Use --thin_radius 0 for the scores without thin-region removal. Several
  radii can be given at once.

One confusion matrix is pooled over all images. Predictions at a different size than the ground truth are resized
with nearest neighbour after the clean-up.

    python tools/evaluation/segment/score_segmentation.py --dataset celebamask \\
        --pred results/eval/celeba_legend/img2legend/pred --thin_radius 0 1 --output_json scores.json
"""

import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from inference.benchmark.seg_eval_common import DATASETS, summarize
from tools.evaluation.segment.rescore_thin_regions import remove_thin

_state = {}


def fill_void(pred):
    """Forced choice: every class-0 pixel takes the label of the nearest non-zero pixel."""
    void = pred == 0
    if not void.any() or void.all():
        return pred
    y, x = ndi.distance_transform_edt(void, return_distances=False, return_indices=True)
    return pred[y, x]


def confusion(n, gt, pred):
    gt, pred = gt.astype(np.int64).ravel(), pred.astype(np.int64).ravel()
    keep = gt != 0  # CelebAMask-HQ: background ignored; COCO-Stuff: unlabeled ignored
    return np.bincount(gt[keep] * n + pred[keep], minlength=n * n).reshape(n, n)


def init(name, root, radii):
    ds = DATASETS[name](root or DATASETS[name].default_root)
    ds.keys("val", 1)  # the COCO-Stuff loader takes its split from keys()
    _state.update(ds=ds, name=name, radii=radii)


def score_one(job):
    directory, key = job
    ds, radii = _state["ds"], _state["radii"]
    gt = ds.load(key)[1]
    pred = np.asarray(Image.open(os.path.join(directory, f"{key}.png")))
    if _state["name"] == "cocostuff":
        pred = fill_void(pred)
    maps = [pred if r == 0 else remove_thin(pred, r, (0,))[0] for r in radii]
    if pred.shape != gt.shape:
        maps = [np.asarray(Image.fromarray(m).resize(gt.shape[::-1], Image.NEAREST)) for m in maps]
    return [confusion(ds.num_ids, gt, m) for m in maps]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--pred", required=True, help="Directory of <key>.png class-id maps (the eval's pred/).")
    parser.add_argument("--dataset_root", default=None, help="Defaults to the dataset's container path.")
    parser.add_argument("--thin_radius", type=int, nargs="+", default=[1], help="0 = no thin-region removal.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output_json", default=None)
    args = parser.parse_args()

    init(args.dataset, args.dataset_root, args.thin_radius)
    ds = _state["ds"]
    files = {f[:-4] for f in os.listdir(args.pred) if f.endswith(".png")}
    keys = [k for k in ds.keys("val", None) if k in files]
    if not keys:
        raise SystemExit(f"no val predictions in {args.pred}")
    total = [np.zeros((ds.num_ids, ds.num_ids), np.int64) for _ in args.thin_radius]
    with Pool(args.workers, initializer=init, initargs=(args.dataset, args.dataset_root, args.thin_radius)) as pool:
        for confs in pool.imap_unordered(score_one, [(args.pred, k) for k in keys], chunksize=16):
            for t, c in zip(total, confs):
                t += c
    results = {"dataset": args.dataset, "pred": args.pred, "images": len(keys),
               "scores": {f"thin_r{r}": summarize(ds, t) for r, t in zip(args.thin_radius, total)}}
    for name, s in results["scores"].items():
        print(f"{args.dataset} {name}: mIoU {100 * s['mIoU']:.1f} over {len(keys)} images")
    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
