<h1 align="center">Unpaired Image-to-Image Translation via Anchored Feature Alignment and Structural Preservation</h1>

<p align="center"><strong>AAAI 2027</strong></p>

<p align="center">
  <a href="https://chaksseu.github.io/">Geonhee&nbsp;Han</a><sup>1</sup>,
  <a href="https://youngseo-kim.com/">Youngseo&nbsp;Kim</a><sup>1</sup>,
  <a href="https://dohyun-as.github.io/">Dohyun&nbsp;Kim</a><sup>1</sup>,
  <a href="https://shp216.github.io/">Sehwan&nbsp;Park</a><sup>1</sup>,
  <a href="https://seung-kim.github.io/seungkim/">Seung&nbsp;Wook&nbsp;Kim</a><sup>2</sup>,
  <a href="https://phseo.github.io/">Paul&nbsp;Hongsuck&nbsp;Seo</a><sup>1</sup>
  <br>
  <sup>1</sup>Korea&nbsp;University &nbsp;·&nbsp; <sup>2</sup>KAIST&nbsp;AI
</p>

<p align="center">
  <strong><a href="https://ku-miil.github.io/ANCHORS/">Project&nbsp;Page</a></strong>
  ·
  <strong><a href="https://arxiv.org/abs/2612.22726">Paper</a></strong>
</p>

<table align="center">
  <tr>
    <td align="center" width="25%">Input</td>
    <td align="center" width="25%">Ours</td>
    <td align="center" width="25%">Input</td>
    <td align="center" width="25%">Ours</td>
  </tr>
  <tr>
    <td align="center"><img src="https://ku-miil.github.io/ANCHORS/assets/comparisons/h2z-01-source.jpg" width="100%" alt="Horse running in a field"></td>
    <td align="center"><img src="https://ku-miil.github.io/ANCHORS/assets/comparisons/h2z-01-anchors.png" width="100%" alt="Translated zebra in the same pose"></td>
    <td align="center"><img src="https://ku-miil.github.io/ANCHORS/assets/comparisons/z2h-06-source.jpg" width="100%" alt="Zebra standing among trees"></td>
    <td align="center"><img src="https://ku-miil.github.io/ANCHORS/assets/comparisons/z2h-06-anchors.png" width="100%" alt="Translated horse among the same trees"></td>
  </tr>
  <tr>
    <td align="center" colspan="2"><em>Horse → Zebra</em></td>
    <td align="center" colspan="2"><em>Zebra → Horse</em></td>
  </tr>
</table>

Official implementation of **ANCHORS** for unpaired **Horse ↔ Zebra**
translation with [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo).
A single LoRA adapter learns both directions. This release includes training and
inference code only.

<details>
<summary>Method overview</summary>

[![ANCHORS aligns translated features with target anchors and preserves relationships between source patches](https://ku-miil.github.io/ANCHORS/assets/pipeline.webp)](https://ku-miil.github.io/ANCHORS/#method)

**Anchored Feature Alignment** uses target image patches as references for appearance.
**Structural Preservation** matches relationships between patches in the source and
translated images. Both objectives are implemented in [`losses.py`](losses.py).

</details>

## Installation

Tested with Python 3.12, PyTorch 2.9.1 and CUDA 12.8 on NVIDIA GPUs with BF16 support.

```bash
git clone https://github.com/KU-MIIL/ANCHORS.git
cd ANCHORS
python3.12 -m venv ../.venv-anchors
source ../.venv-anchors/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

The pretrained models download automatically on first use. Training uses
[DINOv2 ViT-B/14](https://github.com/facebookresearch/dinov2) for patch features
and [CLIP ViT-B/32](https://github.com/openai/CLIP) for the
[vision-aided discriminators](https://github.com/nupurkmr9/vision-aided-gan).

## Dataset

Download Horse2Zebra from the [CycleGAN dataset collection](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/datasets/download_cyclegan_dataset.sh).

```bash
mkdir -p ../data
curl -fL https://efrosgans.eecs.berkeley.edu/cyclegan/datasets/horse2zebra.zip -o ../data/horse2zebra.zip
unzip -nq ../data/horse2zebra.zip -d ../data
```

| Domain | Training | Inference |
| --- | --- | --- |
| Horse | `trainA/` | `testA/` |
| Zebra | `trainB/` | `testB/` |

## Training

The example below runs 500 steps on four GPUs to verify the setup.
With `--batch-size 2`, each GPU processes two horses and two zebras per update.

```bash
torchrun --standalone --nproc_per_node=4 train.py \
  --data ../data/horse2zebra \
  --output ../outputs/train \
  --steps 500 --batch-size 2
```

For one GPU, replace `torchrun --standalone --nproc_per_node=4` with `python`.

Checkpoints are saved every 500 steps (`--save-every`) and at the final step.
To resume, add `--resume <checkpoint_path>` and increase `--steps` to the new total.
Keep the dataset, GPU count, batch size and seed unchanged.

## Inference

Use the checkpoint from the example above or set `--checkpoint` to your own.
The script loads the exponential moving average (EMA) of the adapter weights.

```bash
python inference.py \
  --data ../data/horse2zebra \
  --checkpoint ../outputs/train/ckpt_step00000500.pth \
  --output ../outputs/images \
  --direction both
```

Set `--direction` to `h2z`, `z2h` or `both`. The script saves 256 × 256 PNGs in
the corresponding `h2z/` and `z2h/` subdirectories. Use a fresh output directory for each run.

## 📖 Citation

```bibtex
@misc{han2026unpairedimagetoimagetranslationanchored,
      title={Unpaired Image-to-Image Translation via Anchored Feature Alignment and Structural Preservation}, 
      author={Geonhee Han and Youngseo Kim and Dohyun Kim and Sehwan Park and Seung Wook Kim and Paul Hongsuck Seo},
      year={2026},
      eprint={2612.22726},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.22726}, 
}
```
