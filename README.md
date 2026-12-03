# SenseNova-Vision for semantic segmentation and semantic image synthesis

This repository is a fork of [SenseNova-Vision](https://github.com/OpenSenseNova/SenseNova-Vision). It holds the code
to fine-tune and evaluate SenseNova-Vision on **CelebAMask-HQ** and **COCO-Stuff** in two directions:

* **segmentation:** photo → segmentation map;
* **semantic image synthesis:** segmentation map → photo.

These are the SenseNova-Vision experiments of *Semantic Segmentation Through Aligned Generation*.

**Project page:** <https://caetas.github.io/2symm2flow.html>

The upstream README, with the base model's other tasks, is in [README_SenseNova-Vision.md](README_SenseNova-Vision.md).

## Overview

One model learns both directions. Every training sample draws one of the two tasks with equal probability. There are
two output formats for segmentation:

| Format | Output | Config |
| --- | --- | --- |
| **palette** | A map in a fixed colour per class, the official palette for CelebAMask-HQ and a generated one for COCO-Stuff | `*_img2palette_seg2img.yaml` |
| **legend** | The base model's own format: a text legend `<p>class<color>(R, G, B)</color></p>` of the classes present, then the map in those colours. Colours follow the legend position, not the class. | `*_legend_seg2img.yaml` |

Synthesis always takes a palette map as input. Each format is trained in two ways:

* **LoRA:** rank 16, on every decoder linear of both experts;
* **full fine-tune:** all weights except the VAE, starting from the released EMA weights.

## Released models

All eight models are on Hugging Face, in [sudochris/sensenova-2symm2flow](https://huggingface.co/sudochris/sensenova-2symm2flow). LoRA folders hold
`adapter_model.safetensors` and `adapter_config.json`. Full fine-tune folders hold the fine-tuned weights
(`ema.safetensors`); the VAE, configs and tokenizer are the base model's (see [Weights](#weights)).

| Dataset | Format | LoRA | Full fine-tune |
| --- | --- | --- | --- |
| CelebAMask-HQ | palette | `lora/celebamask-palette` | `full/celebamask-palette` |
| CelebAMask-HQ | legend | `lora/celebamask-legend` | `full/celebamask-legend` |
| COCO-Stuff | palette | `lora/cocostuff-palette` | `full/cocostuff-palette` |
| COCO-Stuff | legend | `lora/cocostuff-legend` | `full/cocostuff-legend` |

The LoRA adapters apply to the base model
[sensenova/SenseNova-Vision-7B-MoT](https://huggingface.co/sensenova/SenseNova-Vision-7B-MoT).

## Results

These are the paper's results on the val splits. Segmentation is scored in mIoU (%) with the protocol described in
[Segmentation](#segmentation), without and with thin-region removal. Synthesis is scored with FID-50k against the
training photos, as described in [Semantic image synthesis](#semantic-image-synthesis-fid-50k). All models use 50
sampling steps unless stated. The three zero-shot rows differ only in the segmentation format and share one synthesis
run.

| Configuration | CelebA mIoU | CelebA mIoU, thin removed | COCO mIoU | COCO mIoU, thin removed | CelebA FID | COCO FID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero-shot, palette | 30.8 | 32.3 | 3.0 | 3.1 | 71.8 | 79.1 |
| Zero-shot, legend | 14.4 | 14.5 | 35.8 | 36.2 | 71.8 | 79.1 |
| Zero-shot, binary | 49.3 | 49.1 | – | – | 71.8 | 79.1 |
| LoRA, palette | 70.4 | 76.4 | 41.6 | 44.7 | 9.7 | 7.4 |
| LoRA, palette, 1 step | 61.2 | 67.8 | – | – | – | – |
| Full, palette | 71.0 | 77.1 | 38.9 | 42.3 | 7.9 | 4.9 |
| LoRA, legend | 75.0 | 77.6 | 47.5 | 48.0 | 11.7 | 6.9 |
| Full, legend | **75.9** | **78.6** | **48.7** | **49.2** | **6.6** | **5.3** |

## Setup

### Environment

The Docker image holds the full environment: PyTorch 2.8, CUDA 12.8, flash-attn and clean-fid. It was built for
NVIDIA Blackwell GPUs. The repository is bind-mounted into it, so the image contains no code. See
[docs/DOCKER_BLACKWELL.md](docs/DOCKER_BLACKWELL.md) for details, or the Quick Start of
[README_SenseNova-Vision.md](README_SenseNova-Vision.md) for the upstream conda environment.

```bash
docker pull sudochris/sensenova-vision:blackwell-cu128
docker tag sudochris/sensenova-vision:blackwell-cu128 sensenova-vision:blackwell-cu128

cp docker/.env.example docker/.env   # set MODEL_DIR, DATASETS_DIR, HOST_UID/HOST_GID
docker compose -f docker/docker-compose.yml up -d
docker exec -it sensenova-vision bash  # all commands below run in here, from the repository root
```

To build the image yourself, run `docker compose -f docker/docker-compose.yml build`.

### Weights

```bash
# Base model, mounted at /models/SenseNova-Vision-7B-MoT through MODEL_DIR
hf download sensenova/SenseNova-Vision-7B-MoT --local-dir /path/to/SenseNova-Vision-7B-MoT

# Fine-tuned models, into checkpoints/ in the repository
HF_REPO=sudochris/sensenova-2symm2flow
hf download $HF_REPO --local-dir checkpoints                                      # everything (~118 GB)
hf download $HF_REPO --include "lora/*" --local-dir checkpoints                   # LoRA adapters only (~1.3 GB)
hf download $HF_REPO --include "full/celebamask-legend/*" --local-dir checkpoints  # one full fine-tune (~29 GB)

# A full fine-tune folder holds only ema.safetensors. In the container, link the base model's VAE, configs and
# tokenizer next to it to make it a complete model directory.
for d in checkpoints/full/*/; do
  for f in ae.safetensors config.json generation_config.json llm_config.json vit_config.json \
           tokenizer.json tokenizer_config.json merges.txt vocab.json; do
    ln -sf /models/SenseNova-Vision-7B-MoT/$f "$d"
  done
done
```

### Data

Put the datasets under `DATASETS_DIR`, which is mounted read-only at `/datasets`.

| Dataset | Container path | Details |
| --- | --- | --- |
| CelebAMask-HQ | `/datasets/CelebAMask-HQ/CelebAMask-HQ` (the extracted release) | [docs/CELEBAMASK_HQ.md](docs/CELEBAMASK_HQ.md) |
| COCO-Stuff | `/datasets/segmentation/` with `train2017.zip`, `val2017.zip`, `stuffthingmaps_trainval2017.zip` (not extracted) | [docs/COCOSTUFF.md](docs/COCOSTUFF.md) |

The CelebAMask-HQ split follows the dataset's `g_partition.py`: 24,183 train and 2,993 val images. COCO-Stuff
uses train2017 and val2017 (118,287 and 5,000 images). All results are on the val splits.

## Reproducing the results

`scripts/eval_seg_tasks.sh <dataset> <output_dir> [flags]` runs the tasks in `EVAL_TASKS` and shards them over all
visible GPUs. Flags after the output directory go to every task:

* `--adapter DIR` for a LoRA;
* `--model_path DIR` for a full fine-tune;
* neither, for the zero-shot base model.

Every task resumes where it stopped.

The evaluation precision is BF16. The inference settings are the model's defaults: text guidance 4, timestep
shift 4 and 50 timesteps. With `SENSENOVA_MAX_MEM_PER_GPU=30GiB` (the default) a 32 GB GPU holds the whole model.

### Segmentation

```bash
D=celebamask   # or cocostuff
C=checkpoints

# Palette format
EVAL_TASKS=img2palette bash scripts/eval_seg_tasks.sh $D results/eval/$D-lora-palette --adapter $C/lora/$D-palette
EVAL_TASKS=img2palette bash scripts/eval_seg_tasks.sh $D results/eval/$D-full-palette --model_path $C/full/$D-palette

# Legend format
EVAL_TASKS=img2legend bash scripts/eval_seg_tasks.sh $D results/eval/$D-lora-legend --adapter $C/lora/$D-legend
EVAL_TASKS=img2legend bash scripts/eval_seg_tasks.sh $D results/eval/$D-full-legend --model_path $C/full/$D-legend

# Zero-shot base model: palette prompt, its own legend format, and binary masks per class (CelebAMask-HQ only)
EVAL_TASKS=img2palette,img2legend,img2binseg bash scripts/eval_seg_tasks.sh $D results/eval/$D-base

# One-step segmentation (one Euler step, no guidance) with the palette LoRA
EVAL_TASKS=img2palette bash scripts/eval_seg_tasks.sh $D results/eval/$D-lora-palette-1step \
  --adapter $C/lora/$D-palette --num_timesteps 2 --cfg_text_scale 1.0
```

Each task writes its class-id maps to `<output_dir>/<task>/pred/` and a `metrics.json` with the dataset's
default protocol. The paper reports mIoU with this protocol:

* **CelebAMask-HQ:** background ignored, mIoU over the 18 face classes.
* **COCO-Stuff:** unlabeled pixels ignored, with a forced choice: predicted black pixels take the nearest predicted
  class. mIoU over the 171 classes.

Each score is given without and with thin-region removal at radius 1. Score the saved predictions with:

```bash
python tools/evaluation/segment/score_segmentation.py --dataset $D \
  --pred results/eval/$D-full-legend/img2legend/pred --thin_radius 0 1 --output_json scores.json
```

`--thin_radius 0` gives the score without thin-region removal. `--thin_radius 1` removes the thin regions and refills
them from the nearest kept pixel; the rule is in
[tools/evaluation/segment/rescore_thin_regions.py](tools/evaluation/segment/rescore_thin_regions.py).

### Semantic image synthesis (FID-50k)

50,000 photos are generated from the val maps: about 17 seeds per map on CelebAMask-HQ and 10 on COCO-Stuff. The
photo check runs on one seed per map.

```bash
FID="--num_samples 50000 --check_seeds 1 --no_roundtrip"

# Fine-tuned models (LoRA or full): image guidance 1.0
EVAL_TASKS=seg2img SEG2IMG_ARGS="$FID" bash scripts/eval_seg_tasks.sh $D results/eval/$D-full-legend-fid50k \
  --model_path $C/full/$D-legend --cfg_img_scale 1.0
EVAL_TASKS=seg2img SEG2IMG_ARGS="$FID" bash scripts/eval_seg_tasks.sh $D results/eval/$D-lora-legend-fid50k \
  --adapter $C/lora/$D-legend --cfg_img_scale 1.0

# Zero-shot base model: region-name prompt (a colour key makes the base model copy the map), image guidance 1.2
EVAL_TASKS=seg2img SEG2IMG_ARGS="$FID --prompt regions" bash scripts/eval_seg_tasks.sh $D results/eval/$D-base-fid50k \
  --cfg_img_scale 1.2 --num_timesteps 50
```

The generated photos are in `<output_dir>/seg2img/gen/`, and the real val photos, at training size, are in `ref/`.
`metrics.json` reports the share of outputs that the model itself judges to be photos, and FID and KID against the val
photos. `sheet.jpg` shows examples.

The paper reports FID against the **training** photos instead, which is a much larger reference set than val:

| | Generated | Reference |
| --- | --- | --- |
| CelebAMask-HQ | 50,000 photos from the 2,993 val maps | all 24,183 train-split photos, at 512 × 512 |
| COCO-Stuff | 50,000 photos from the 5,000 val maps | all 118,287 train2017 photos, longer side at most 512 and shorter side at least 256 |

Every photo, real or generated, is center-cropped to a square, whose side is the photo's shorter side. CelebAMask-HQ
photos are already square. The crops go through clean-fid (mode `clean`): a PIL bicubic resize to 299 × 299, then
Inception-v3 features. FID and KID are computed from those features. The reference features are computed once per
dataset and cached.

```bash
python tools/evaluation/synthesis/fid_train_reference.py --dataset $D \
  --gen full-legend=results/eval/$D-full-legend-fid50k/seg2img/gen \
  --gen lora-legend=results/eval/$D-lora-legend-fid50k/seg2img/gen \
  --cache_dir results/fid_cache --output_json results/eval/$D-fid50k-train.json
```

## Training

The LoRA and full fine-tunes read the same YAML configs and train the same losses:

* flow-matching MSE on target images;
* cross-entropy on target text (the legend).

The learning rate, schedule and training length are command-line flags. See [docs/FINETUNE.md](docs/FINETUNE.md)
for both trainers, the flags and their memory needs.

| Config | Tasks |
| --- | --- |
| `data/configs/celebamask_hq/celebamask_img2palette_seg2img.yaml` | CelebAMask-HQ: photo → palette map, map → photo |
| `data/configs/celebamask_hq/celebamask_legend_seg2img.yaml` | CelebAMask-HQ: photo → legend + map, map → photo |
| `data/configs/cocostuff/cocostuff_img2palette_seg2img.yaml` | COCO-Stuff: photo → palette map, map → photo |
| `data/configs/cocostuff/cocostuff_legend_seg2img.yaml` | COCO-Stuff: photo → legend + map, map → photo |

```bash
# LoRA: one GPU. Rank 16, alpha 32, both experts by default. BF16 base (--quant bf16): more than 40 GB; NF4: ~15 GB
bash scripts/finetune_lora.sh <config.yaml> --output_dir results/<run> [--quant bf16] [trainer flags]

# Full fine-tune: FSDP over all GPUs of a node (8 x 80 GB or more)
bash scripts/finetune_full.sh <config.yaml> [trainer flags]
python tools/export_full_checkpoint.py --checkpoint results/full_<config>/checkpoint/<step> \
  --output_dir results/full_<config>/export_<step>   # BF16 EMA weights, a complete model directory
```

A LoRA adapter is applied in memory with `--adapter`. To get a regular model directory, run
`tools/merge_lora.py --adapter <dir> --base_model_path /models/SenseNova-Vision-7B-MoT --output_dir <dir>`.

## Repository additions

| Path | Content |
| --- | --- |
| `data/celebamask.py`, `data/cocostuff.py`, `data/seg_multitask.py` | Datasets, palettes, prompts, legend format |
| `data/configs/celebamask_hq/`, `data/configs/cocostuff/` | Training configs |
| `train/finetune_lora.py` | Single-GPU LoRA / QLoRA trainer |
| `scripts/finetune_lora.sh`, `scripts/finetune_full.sh` | Training entry points |
| `inference/benchmark/eval_seg_*.py`, `seg_eval_common.py` | Segmentation and synthesis evaluation |
| `scripts/eval_seg_tasks.sh` | Multi-GPU evaluation wrapper |
| `tools/evaluation/segment/` | Paper protocol (`score_segmentation.py`), thin-region analysis, CelebAMask-HQ report |
| `tools/evaluation/synthesis/fid_train_reference.py` | FID-50k and KID against the training photos |
| `tools/export_full_checkpoint.py`, `tools/merge_lora.py` | Checkpoint export and LoRA merge |
| `docker/` | Blackwell image and compose file |

## License

The code is released under the [Apache 2.0 License](LICENSE), like SenseNova-Vision. The fine-tuned weights are
derived from the SenseNova-Vision weights. Like those, they are released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), for non-commercial use only. CelebAMask-HQ and
COCO-Stuff are subject to their own licenses.

## Citation

```bibtex
@article{caetano2026symm2flow,
  title   = {Semantic Segmentation Through Aligned Generation},
  author  = {Caetano, Francisco and Viviers, Christiaan and van der Sommen, Fons},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}

@misc{sensenova2026sensenovavision,
  title         = {Vision as Unified Multimodal Generation},
  author        = {Xiaoyang Han and Jianhua Li and Kewang Deng and Zukai Chen and Xuanke Shi and Sihan Wang and Boxuan Li and Linyan Wang and Siyi Xie and Xin You and Jinsheng Quan and Zhongang Cai and Haiwen Diao and Ziwei Liu and Lei Yang and Dahua Lin and Quan Wang},
  year          = {2026},
  eprint        = {2607.06560},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2607.06560}
}
```
