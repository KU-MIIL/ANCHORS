"""Translate testA and/or testB with one EMA adapter."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from model import Translator, image_paths


def read_image(path):
    with Image.open(path) as image:
        image = image.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255).permute(2, 0, 1)


def save_image(tensor, path):
    pixels = ((tensor.float().clamp(-1, 1) + 1) * 0.5 * 255).round().byte()
    image = Image.fromarray(pixels.permute(1, 2, 0).numpy())
    image = image.resize((256, 256), Image.Resampling.LANCZOS)
    x = torch.from_numpy(np.array(image)).float() / 255
    x = (x * 2 - 1).to(tensor.dtype)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(((x + 1) * 0.5 * 255).byte().numpy()).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--direction", choices=["h2z", "z2h", "both"], default="both")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.output.resolve().is_relative_to(args.data.resolve()):
        parser.error("Choose an output directory outside the dataset")

    jobs = []
    for source, direction in enumerate(("h2z", "z2h")):
        if args.direction not in (direction, "both"):
            continue
        folder = args.data / ("testA", "testB")[source]
        paths = image_paths(folder)
        outputs = {p: args.output / direction / p.relative_to(folder).with_suffix(".png") for p in paths}
        if len(set(outputs.values())) != len(paths):
            raise ValueError("Duplicate filename stems in the same input folder")
        if any(p.exists() for p in outputs.values()):
            raise FileExistsError(f"Use a fresh output directory for {direction}")
        jobs.append((source, direction, paths, outputs))

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint.get("mode") != "joint" or "ema" not in checkpoint:
        parser.error("Use a checkpoint saved by train.py")

    device = torch.device("cuda")
    model = Translator(device).eval()
    model.load_adapters(checkpoint["ema"])
    del checkpoint

    for source, direction, paths, outputs in jobs:
        size = args.batch_size
        for start in range(0, len(paths), size):
            batch = paths[start:start + size]
            x = torch.stack([read_image(p) for p in batch]).to(device) * 2 - 1
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(x, source)
            for path, image in zip(batch, result.cpu()):
                save_image(image, outputs[path])
        print(f"{direction}: {len(paths)} images in {args.output / direction}", flush=True)


if __name__ == "__main__":
    main()
