<h1 align="center">⚓ ANCHORS</h1>

<h3 align="center">
  Unpaired Image-to-Image Translation via<br>
  Anchored Feature Alignment and Structural Preservation
</h3>

<p align="center">
  <a href="https://chaksseu.github.io/">Geonhee Han</a><sup>1</sup>,
  <a href="https://youngseo-kim.com/">Youngseo Kim</a><sup>1</sup>,
  <a href="https://dohyun-as.github.io/">Dohyun Kim</a><sup>1</sup>,
  <a href="https://shp216.github.io/">Sehwan Park</a><sup>1</sup>,
  <a href="https://seung-kim.github.io/seungkim/">Seung Wook Kim</a><sup>2</sup>,
  <a href="https://phseo.github.io/">Paul Hongsuck Seo</a><sup>1</sup>
  <br>
  <sup>1</sup>Korea University &nbsp;·&nbsp; <sup>2</sup>KAIST AI
</p>

<p align="center">
  <img src="https://img.shields.io/badge/AAAI_2027-334155?style=for-the-badge" alt="AAAI 2027">
  <a href="https://arxiv.org/abs/2612.22726"><img src="https://img.shields.io/badge/Paper-B31B1B?style=for-the-badge&amp;logo=arxiv&amp;logoColor=white" alt="Paper"></a>
  <a href="https://ku-miil.github.io/ANCHORS/"><img src="https://img.shields.io/badge/Project_Page-196A77?style=for-the-badge&amp;logo=githubpages&amp;logoColor=white" alt="Project Page"></a>
</p>

<p align="center">
  <img src="https://ku-miil.github.io/ANCHORS/assets/comparisons/h2z-01-source.jpg" width="23%" alt="Horse running in a field">
  <img src="https://ku-miil.github.io/ANCHORS/assets/comparisons/h2z-01-anchors.png" width="23%" alt="Translated zebra in the same pose">
  &nbsp;
  <img src="https://ku-miil.github.io/ANCHORS/assets/comparisons/z2h-06-source.jpg" width="23%" alt="Zebra standing among trees">
  <img src="https://ku-miil.github.io/ANCHORS/assets/comparisons/z2h-06-anchors.png" width="23%" alt="Translated horse among the same trees">
  <br>
  <em>Horse → Zebra (left) &nbsp; · &nbsp; Zebra → Horse (right)</em>
</p>

**ANCHORS** learns image-to-image translation from unpaired examples. The running
horse and the zebra among the trees come from different scenes. The model learns
to change the animal’s appearance while preserving its pose and surroundings.

This repository contains the official **SD-Turbo** implementation for **Horse ↔ Zebra**.
Both directions share a single LoRA adapter. The guide below walks you through
training your own adapter and using it to translate the test images.

## 🧭 How ANCHORS works

[![ANCHORS aligns translated features with target anchors and preserves relationships between source patches](https://ku-miil.github.io/ANCHORS/assets/pipeline.webp)](https://ku-miil.github.io/ANCHORS/#method)

- **Anchored Feature Alignment** uses patches from real target images as reference points. For horse-to-zebra translation, zebra features guide which parts of the translated image should change.
- **Structural Preservation** compares how patches relate to one another before and after translation. This helps keep the animal’s outline and the layout of the scene intact.

See [`losses.py`](losses.py) for both objectives and [`model.py`](model.py) for the shared SD-Turbo translator.

## 🚀 Getting started

### Installation

We tested the code with Python 3.12, PyTorch 2.9.1 and CUDA 12.8 on NVIDIA GPUs
with BF16 support. Run the following commands from the same shell.

```bash
git clone https://github.com/KU-MIIL/ANCHORS.git
cd ANCHORS
python3.12 -m venv ../.venv-anchors
source ../.venv-anchors/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

### Horse2Zebra

Download Horse2Zebra from the original [CycleGAN dataset](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/datasets/download_cyclegan_dataset.sh).

```bash
mkdir -p ../data
curl -fL https://efrosgans.eecs.berkeley.edu/cyclegan/datasets/horse2zebra.zip -o ../data/horse2zebra.zip
unzip -nq ../data/horse2zebra.zip -d ../data
```

The commands keep the dataset and training outputs alongside the repository.

```text
../
├── ANCHORS/
├── data/horse2zebra/
│   ├── trainA/    # horses
│   ├── trainB/    # zebras
│   ├── testA/     # horses
│   └── testB/     # zebras
└── outputs/       # created during training and inference
```

<details>
<summary>Which pretrained models are downloaded?</summary>

| Model | Role |
| --- | --- |
| [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo) | Backbone for training and inference |
| [DINOv2 ViT-B/14](https://github.com/facebookresearch/dinov2) | Patch features for alignment and structural preservation |
| [CLIP ViT-B/32](https://github.com/openai/CLIP) | Visual features for the [vision-aided discriminators](https://github.com/nupurkmr9/vision-aided-gan) |

The models download automatically on first use. The repository includes no datasets or trained adapters.

</details>

## ⚡ Training

Start with a **500-step test run** to check the full workflow. This short run
is meant to verify training and inference. Allow more updates for a converged model.

```bash
torchrun --standalone --nproc_per_node=4 train.py \
  --data ../data/horse2zebra \
  --output ../outputs/train \
  --steps 500 --batch-size 2
```

**Batch size is per domain, per GPU.** With the command above, each GPU processes
two horses and two zebras together. Across four GPUs, each update uses eight
horses and eight zebras in a single backward pass.

<details>
<summary>Train on one GPU</summary>

```bash
python train.py \
  --data ../data/horse2zebra \
  --output ../outputs/train \
  --steps 500 --batch-size 2
```

This uses two horses and two zebras per update. If you run both examples, choose
a separate output directory for each run.

</details>

<details>
<summary>Save checkpoints and resume training</summary>

By default, [`train.py`](train.py) saves a checkpoint every 500 updates and at
the final step. Change the interval with `--save-every`.

To continue the four-GPU example for another 500 updates, set `--steps` to
**1,000 total updates** and pass the checkpoint saved by the first run.

```bash
torchrun --standalone --nproc_per_node=4 train.py \
  --data ../data/horse2zebra \
  --output ../outputs/train \
  --resume ../outputs/train/ckpt_step00000500.pth \
  --steps 1000 --batch-size 2
```

Keep the dataset, GPU count, batch size and seed unchanged when resuming.

</details>

## 🖼️ Inference

The command below uses the checkpoint produced by the 500-step example.
For a longer run, point `--checkpoint` to the file you want to evaluate.
[`inference.py`](inference.py) loads the exponential moving average (EMA) of the adapter weights.

```bash
python inference.py \
  --data ../data/horse2zebra \
  --checkpoint ../outputs/train/ckpt_step00000500.pth \
  --output ../outputs/images \
  --direction both
```

| Direction | Input | Output |
| --- | --- | --- |
| `h2z` · Horse → Zebra | `testA/` | `../outputs/images/h2z/` |
| `z2h` · Zebra → Horse | `testB/` | `../outputs/images/z2h/` |

Use `both` to translate both test sets in one run. The script writes **256 × 256 PNGs**.
Choose a fresh output directory for each run to avoid filename collisions.

## 📖 Citation

```bibtex
@article{han2027anchors,
  title   = {Unpaired Image-to-Image Translation via Anchored Feature Alignment and Structural Preservation},
  author  = {Han, Geonhee and Kim, Youngseo and Kim, Dohyun and Park, Sehwan and Kim, Seung Wook and Seo, Paul Hongsuck},
  journal = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year    = {2027}
}
```
