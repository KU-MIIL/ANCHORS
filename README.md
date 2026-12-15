# ANCHORS

**Unpaired Image-to-Image Translation via Anchored Feature Alignment and Structural Preservation**<br>
Geonhee Han, Youngseo Kim, Dohyun Kim, Sehwan Park, Seung Wook Kim, Paul Hongsuck Seo<br>
**AAAI 2027** · [Paper](https://arxiv.org/abs/2612.22726) · [Project page](https://ku-miil.github.io/ANCHORS/)

ANCHORS uses features from unpaired target images as anchors to guide translation.
It preserves the structure of the source image by matching relationships between image patches.

This repository provides the official **SD-Turbo implementation for Horse ↔ Zebra**.
A single LoRA adapter learns both directions jointly. The release includes training
and inference code. Datasets and trained adapters are not included.

## Setup

We tested the code with Python 3.12, PyTorch 2.9.1 and CUDA 12.8 on NVIDIA GPUs
with BF16 support. Run the commands below from the repository root.

```bash
python3.12 -m venv ../.venv-anchors
source ../.venv-anchors/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Download [Horse2Zebra](https://efrosgans.eecs.berkeley.edu/cyclegan/datasets/horse2zebra.zip)
from the [CycleGAN dataset collection](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/datasets/download_cyclegan_dataset.sh).
Extract the archive into `../data/` and keep the original splits.

| Domain | Training | Inference |
| --- | --- | --- |
| Horse | `trainA/` | `testA/` |
| Zebra | `trainB/` | `testB/` |

The first run downloads [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo).
Training also loads [DINOv2 ViT-B/14](https://github.com/facebookresearch/dinov2) through Torch Hub
and [CLIP ViT-B/32](https://github.com/openai/CLIP) via [Vision-aided GAN](https://github.com/nupurkmr9/vision-aided-gan).

## Training

For a short test run on four GPUs, train for 500 optimizer updates.
Each GPU processes two horses and two zebras per update by default.

```bash
torchrun --standalone --nproc_per_node=4 train.py \
  --data ../data/horse2zebra --output ../outputs/train \
  --steps 500 --batch-size 2
```

For one GPU, replace `torchrun --standalone --nproc_per_node=4` with `python`.
Set `--steps` to the desired total number of updates. Training saves a checkpoint
every 500 updates (`--save-every`) and at the final step. To resume, pass
`--resume <checkpoint_path>` and increase `--steps`. Keep the same dataset,
GPU count, batch size and seed.

## Inference

Use a checkpoint from your own training run. The script uses the exponential
moving average (EMA) of the adapter weights.

```bash
python inference.py --data ../data/horse2zebra --output ../outputs/images \
  --checkpoint "<checkpoint_path>" --direction both
```

Choose `h2z` (horse → zebra), `z2h` (zebra → horse) or `both`.
The script writes 256 × 256 PNGs to `h2z/` and `z2h/` under the output directory.
Use a fresh output directory for each run.

## Citation

```bibtex
@article{han2027anchors,
  title   = {Unpaired Image-to-Image Translation via Anchored Feature Alignment and Structural Preservation},
  author  = {Han, Geonhee and Kim, Youngseo and Kim, Dohyun and Park, Sehwan and Kim, Seung Wook and Seo, Paul Hongsuck},
  journal = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year    = {2027}
}
```
