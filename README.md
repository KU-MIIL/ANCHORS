# ANCHORS · Horse ↔ Zebra

Train one SD-Turbo LoRA adapter for unpaired horse-to-zebra (H2Z) and
zebra-to-horse (Z2H) translation. No datasets or checkpoints are included.
Train the adapter locally before running inference.

## Setup

Use Python 3.12 and a BF16-capable NVIDIA GPU. Run these commands from the
repository root. The example uses CUDA 12.8 and keeps the environment,
dataset and outputs outside the repository.

```bash
python3.12 -m venv ../.venv-anchors
source ../.venv-anchors/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Original sources

| Resource | How to obtain it |
|---|---|
| [Horse2Zebra](https://efrosgans.eecs.berkeley.edu/cyclegan/datasets/horse2zebra.zip) | Download the [CycleGAN dataset](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/datasets/download_cyclegan_dataset.sh) and extract the ZIP into `../data/`. |
| [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo) | Loaded automatically from Hugging Face for training and inference. |
| [DINOv2 ViT-B/14](https://github.com/facebookresearch/dinov2) | Loaded automatically through Torch Hub during training. |
| [OpenAI CLIP ViT-B/32](https://github.com/openai/CLIP) | Loaded automatically by [Vision-aided GAN](https://github.com/nupurkmr9/vision-aided-gan) during training. |

Keep the original split names under `../data/horse2zebra/`.

| Domain | Training | Inference |
|---|---|---|
| Horse | `trainA/` | `testA/` |
| Zebra | `trainB/` | `testB/` |

## Training

Replace `<steps>` with the desired number of optimizer updates. Each update
uses one combined batch of horses and zebras for both directions and one
backward pass. The default batch size is two images per domain per GPU.

```bash
python train.py --data ../data/horse2zebra --output ../outputs/train --steps "<steps>"
```

For multiple GPUs, replace `python train.py` with
`torchrun --standalone --nproc_per_node="<gpu_count>" train.py`.

Training saves checkpoints in `../outputs/train/` every 500 updates and at the
final step. Set `--save-every` to change the interval. To continue training,
add `--resume "<checkpoint_path>"` and increase `--steps` to the new total.
Keep the same dataset, GPU count, batch size and seed.

## Inference

Replace `<checkpoint_path>` with a file saved by your training run.

```bash
python inference.py --data ../data/horse2zebra --output ../outputs/images \
  --checkpoint "<checkpoint_path>" --direction both
```

Use `--direction h2z`, `z2h` or `both`. The script uses the EMA adapter and
writes 256 × 256 PNGs to the corresponding direction folders. Choose a fresh
output directory for each run.
