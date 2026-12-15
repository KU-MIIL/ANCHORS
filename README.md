<h1 align="center">ANCHORS</h1>

<p align="center">
  <strong>Unpaired Image-to-Image Translation via Anchored Feature Alignment and Structural Preservation</strong><br>
  <a href="https://chaksseu.github.io/">Geonhee Han</a>,
  <a href="https://youngseo-kim.com/">Youngseo Kim</a>,
  <a href="https://dohyun-as.github.io/">Dohyun Kim</a>,
  <a href="https://shp216.github.io/">Sehwan Park</a>,
  <a href="https://seung-kim.github.io/seungkim/">Seung Wook Kim</a>,
  <a href="https://phseo.github.io/">Paul Hongsuck Seo</a>
</p>

<p align="center">
  <strong>AAAI 2027</strong> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2612.22726">Paper</a> &nbsp;·&nbsp;
  <a href="https://ku-miil.github.io/ANCHORS/">Project Page</a> &nbsp;·&nbsp;
  <a href="https://ku-miil.github.io/ANCHORS/#interactive-comparisons">Interactive Results</a>
</p>

| Horse | → Zebra | Zebra | → Horse |
| :---: | :---: | :---: | :---: |
| ![Horse running in a field](https://ku-miil.github.io/ANCHORS/assets/comparisons/h2z-01-source.jpg) | ![Translated zebra in the same pose](https://ku-miil.github.io/ANCHORS/assets/comparisons/h2z-01-anchors.png) | ![Zebra standing among trees](https://ku-miil.github.io/ANCHORS/assets/comparisons/z2h-06-source.jpg) | ![Translated horse among the same trees](https://ku-miil.github.io/ANCHORS/assets/comparisons/z2h-06-anchors.png) |

**ANCHORS** learns to translate images without paired examples. In the first pair,
the horse gains stripes while its pose and the fence behind it stay in place.
Target features guide the change in appearance, while relationships between
source patches help preserve the scene.

This official release covers **Horse ↔ Zebra with SD-Turbo**. One LoRA adapter learns
both directions together. The steps below train the adapter from scratch.

## Quick start

### 1. Set up the environment

We tested with Python 3.12, PyTorch 2.9.1 and CUDA 12.8 on BF16-capable NVIDIA GPUs.

```bash
git clone https://github.com/KU-MIIL/ANCHORS.git
cd ANCHORS
python3.12 -m venv ../.venv-anchors
source ../.venv-anchors/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

### 2. Get Horse2Zebra

Download the original [CycleGAN dataset](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/datasets/download_cyclegan_dataset.sh).
The archive uses `trainA` and `testA` for horses, and `trainB` and `testB` for zebras.

```bash
mkdir -p ../data
curl -fL https://efrosgans.eecs.berkeley.edu/cyclegan/datasets/horse2zebra.zip -o ../data/horse2zebra.zip
unzip -nq ../data/horse2zebra.zip -d ../data
```

### 3. Train both directions

Try a short **500-step run** on four GPUs. Each GPU sees two horses and two zebras
per update. For a single GPU, replace `torchrun --standalone --nproc_per_node=4` with `python`.

```bash
torchrun --standalone --nproc_per_node=4 train.py \
  --data ../data/horse2zebra --output ../outputs/train \
  --steps 500 --batch-size 2
```

<details>
<summary>Pretrained models, checkpoints and resuming training</summary>

The first run downloads [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo).
Training also loads [DINOv2 ViT-B/14](https://github.com/facebookresearch/dinov2) through Torch Hub
and [CLIP ViT-B/32](https://github.com/openai/CLIP) through [Vision-aided GAN](https://github.com/nupurkmr9/vision-aided-gan).

Checkpoints are saved in `../outputs/train/` every 500 updates (`--save-every`) and
at the final step. To continue, pass `--resume <checkpoint_path>` and set `--steps`
to the new total. Keep the dataset, GPU count, batch size and seed unchanged.

</details>

### 4. Translate images

Replace `<checkpoint_path>` with the checkpoint you just trained. The script uses the
exponential moving average (EMA) of the adapter weights.

```bash
python inference.py --data ../data/horse2zebra --output ../outputs/images \
  --checkpoint "<checkpoint_path>" --direction both
```

| Direction | Input | Output |
| --- | --- | --- |
| `h2z` · Horse → Zebra | `testA/` | `../outputs/images/h2z/` |
| `z2h` · Zebra → Horse | `testB/` | `../outputs/images/z2h/` |

Use `both` to run both directions. Outputs are 256 × 256 PNGs. Choose a fresh
output directory for each run.

## Citation

```bibtex
@article{han2027anchors,
  title   = {Unpaired Image-to-Image Translation via Anchored Feature Alignment and Structural Preservation},
  author  = {Han, Geonhee and Kim, Youngseo and Kim, Dohyun and Park, Sehwan and Kim, Seung Wook and Seo, Paul Hongsuck},
  journal = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year    = {2027}
}
```
