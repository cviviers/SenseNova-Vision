# Copyright 2026 SenseTime Group Inc. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""FID-50k and KID of generated photos against the TRAINING photos of the dataset.

Semantic image synthesis is scored with 50,000 photos generated from the val label maps
(inference/benchmark/eval_seg_seg2img.py --num_samples 50000, which writes <output_dir>/gen/<key>_s<seed>.png).
eval_seg_seg2img.py compares them with the val photos of the same maps. This script compares them with every training
photo of the dataset instead:

  * CelebAMask-HQ: the 24,183 train-split photos;
  * COCO-Stuff: the 118,287 train2017 photos.

The real photos are loaded as the training and evaluation code sees them: CelebAMask-HQ at 512 x 512, and COCO-Stuff
with the longer side at most 512 and the shorter side at least 256. Every photo, real or generated, is then
center-cropped to a square (side = its shorter side; a no-op for CelebAMask-HQ) and goes through clean-fid (mode
"clean": a PIL bicubic resize to 299 x 299, then Inception-v3 features). --no_center_crop keeps the full photos.
KID is computed from the same features.

The reference features take a while to compute, mostly for COCO-Stuff. They are cached in --cache_dir as
ref-<dataset>-train[-crop].npy and reused, as are the features of each generated set (<dataset>-<name>[-crop].npy).

    python tools/evaluation/synthesis/fid_train_reference.py --dataset celebamask \\
        --gen full-legend=results/eval/celebamask-full-legend-fid50k/seg2img/gen \\
        --gen lora-legend=results/eval/celebamask-lora-legend-fid50k/seg2img/gen \\
        --cache_dir results/fid_cache --device cuda --output_json fid_train.json
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torchvision
from cleanfid import fid
from cleanfid.resize import build_resizer

from inference.benchmark.seg_eval_common import DATASETS


def center_crop(img):
    """Central square of an H x W x C array, with side min(H, W)."""
    h, w = img.shape[:2]
    side = min(h, w)
    top, left = (h - side) // 2, (w - side) // 2
    return img[top:top + side, left:left + side]


class TrainingPhotos(torch.utils.data.Dataset):
    """Photos of a split as the dataset loader returns them, through clean-fid's per-image steps."""

    def __init__(self, name, root, split, keys, crop):
        self.name, self.root, self.split, self.keys, self.crop = name, root, split, keys, crop
        self.fn_resize = build_resizer("clean")
        self.to_tensor = torchvision.transforms.ToTensor()
        self.ds = None

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        if self.ds is None:  # one loader (and zip handle) per worker
            self.ds = DATASETS[self.name](self.root)
            self.ds.keys(self.split, 1)  # the COCO-Stuff loader takes its split from keys()
        img = np.array(self.ds.load(self.keys[i])[0].convert("RGB"))
        img = self.fn_resize(center_crop(img) if self.crop else img)
        return self.to_tensor(img) if img.dtype == np.float32 else self.to_tensor(np.array(img)) * 255


def save(path, feats):
    np.save(path + ".tmp.npy", feats.astype(np.float32))
    os.replace(path + ".tmp.npy", path)


def reference_features(args, model):
    path = os.path.join(args.cache_dir, f"ref-{args.dataset}-train{args.suffix}.npy")
    if os.path.exists(path):
        return np.load(path)
    ds = DATASETS[args.dataset](args.root)
    keys = ds.keys("train", None)
    loader = torch.utils.data.DataLoader(TrainingPhotos(args.dataset, args.root, "train", keys, args.center_crop),
                                         batch_size=args.batch_size, num_workers=args.workers)
    feats, t0 = [], time.time()
    for i, batch in enumerate(loader):
        feats.append(fid.get_batch_features(batch, model, args.device))
        if i % 50 == 0:
            print(f"[fid] {args.dataset} train: {min((i + 1) * args.batch_size, len(keys))}/{len(keys)} "
                  f"{time.time() - t0:.0f}s", flush=True)
    feats = np.concatenate(feats)
    save(path, feats)
    return feats


def generated_features(args, model, name, folder):
    path = os.path.join(args.cache_dir, f"{name}{args.suffix}.npy")
    if os.path.exists(path):
        return np.load(path)
    feats = fid.get_folder_features(folder, model, num_workers=args.workers, batch_size=args.batch_size,
                                    device=args.device, mode="clean", description=name, verbose=False,
                                    custom_image_tranform=center_crop if args.center_crop else None)
    save(path, feats)
    return feats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--dataset_root", default=None, help="Defaults to the dataset's container path.")
    parser.add_argument("--gen", action="append", required=True, metavar="NAME=DIR",
                        help="A folder of generated photos; repeat for several sets. NAME names its cached features.")
    parser.add_argument("--no_center_crop", dest="center_crop", action="store_false",
                        help="Score the full photos instead of their central squares.")
    parser.add_argument("--cache_dir", default="results/fid_cache")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--output_json", default=None)
    args = parser.parse_args()
    args.root = args.dataset_root or DATASETS[args.dataset].default_root
    args.suffix = "-crop" if args.center_crop else ""
    args.device = torch.device(args.device)
    os.makedirs(args.cache_dir, exist_ok=True)

    model = fid.build_feature_extractor("clean", args.device)
    ref = reference_features(args, model).astype(np.float64)
    results = {"dataset": args.dataset, "center_crop": args.center_crop, "reference_images": len(ref), "sets": {}}
    for item in args.gen:
        name, sep, folder = item.partition("=")
        if not sep:
            name, folder = os.path.basename(os.path.normpath(item)), item
        gen = generated_features(args, model, f"{args.dataset}-{name}", folder).astype(np.float64)
        np.random.seed(0)  # KID draws random subsets
        row = {"generated": len(gen), "fid": float(fid.fid_from_feats(gen, ref)),
               "kid": float(fid.kernel_distance(gen, ref))}
        results["sets"][name] = row
        print(f"[fid] {args.dataset} {name}: FID {row['fid']:.2f}, KID {row['kid']:.5f} "
              f"({len(gen)} generated vs {len(ref)} training photos)", flush=True)
    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
