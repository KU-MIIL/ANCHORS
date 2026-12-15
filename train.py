"""Train a single bidirectional Horse ↔ Zebra SD-Turbo adapter."""

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torchvision import transforms as T

from losses import FeatureLoss, adversarial, discriminator
from model import Translator, image_paths

EMA = 0.999


class Images(Dataset):
    def __init__(self, folder):
        self.paths = image_paths(folder)
        self.transform = T.Compose([
            T.Resize((286, 286), interpolation=T.InterpolationMode.LANCZOS),
            T.RandomCrop(256),
            T.RandomHorizontalFlip(),
            T.Resize((512, 512), interpolation=T.InterpolationMode.LANCZOS),
            T.ToTensor(),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB")) * 2 - 1


def batches(folder, batch_size, rank, world, start):
    dataset = Images(folder)
    sampler = DistributedSampler(dataset, world, rank, shuffle=True, drop_last=True)
    loader = DataLoader(dataset, batch_size, sampler=sampler, drop_last=True, pin_memory=True)
    if not len(loader):
        raise ValueError(f"Need at least {batch_size * world} images in {folder}")
    epoch, skip = divmod(start, len(loader))

    def iterate(current):
        while True:
            sampler.set_epoch(current)
            yield from loader
            current += 1

    stream = iterate(epoch)
    for _ in range(skip):
        next(stream)
    return stream


def train(args, device, rank, world):
    start = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True, mmap=True)
        if state.get("mode") != "joint":
            raise ValueError("Resume requires a joint training checkpoint")
        if state["setup"] != (world, args.batch_size, args.seed):
            raise ValueError("Resume with the same GPU count, batch size and seed")
        start = state["step"]
    if args.steps <= start:
        raise ValueError("--steps must exceed the current checkpoint step")

    def checkpoint_path(step):
        path = args.output / f"ckpt_step{step:08d}.pth"
        if path.exists():
            raise FileExistsError(path)
        return path

    args.output.mkdir(parents=True, exist_ok=True)
    first_save = (start // args.save_every + 1) * args.save_every
    for step in range(first_save, args.steps, args.save_every):
        checkpoint_path(step)
    checkpoint_path(args.steps)

    torch.manual_seed(args.seed + rank)
    torch.backends.cudnn.benchmark = True

    if rank:
        dist.barrier()
    model = Translator(device)
    model.net.train()
    features = FeatureLoss(device)
    discs = [discriminator(device) for _ in range(2)]
    if world > 1 and rank == 0:
        dist.barrier()

    def wrap(module):
        if world == 1:
            return module
        return DDP(module, device_ids=[device.index], broadcast_buffers=False)

    translate = wrap(model)
    judges = [wrap(d) for d in discs]
    adapters = model.adapters()
    params = list(adapters.values())
    disc_params = [p for d in discs for p in d.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-5, weight_decay=0)
    optimizer_disc = torch.optim.AdamW(disc_params, lr=1e-5, weight_decay=0)

    if args.resume:
        model.load_adapters(state["model"])
        for disc, saved in zip(discs, state["discriminators"], strict=True):
            disc.load_state_dict(saved)
        optimizer.load_state_dict(state["optimizer"])
        optimizer_disc.load_state_dict(state["optimizer_disc"])
        if rank == 0:
            ema = {k: v.to(device) for k, v in state["ema"].items()}
        cpu_rng, gpu_rng = state["rng"][rank]
        del state
    elif rank == 0:
        ema = {k: p.detach().clone() for k, p in adapters.items()}

    streams = [batches(args.data / split, args.batch_size, rank, world, start)
               for split in ("trainA", "trainB")]
    if args.resume:
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(gpu_rng)

    source = torch.arange(2, device=device).repeat_interleave(args.batch_size)
    for step in range(start + 1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        optimizer_disc.zero_grad(set_to_none=True)
        horse, zebra = (next(s).to(device, non_blocking=True) for s in streams)
        real = torch.cat((horse, zebra))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fake = translate(real, source)
        h2z, z2h = fake.chunk(2)
        afa, sp = features(real, fake)
        gen_z, disc_z = adversarial(judges[1], zebra, h2z)
        gen_h, disc_h = adversarial(judges[0], horse, z2h)
        gen = (gen_z + gen_h) / 2
        disc = (disc_z + disc_h) / 2
        # Compensate for DDP averaging only on globally gathered losses.
        loss = (5 * afa + 1.0 * sp) * world + 0.1 * (gen + disc)
        loss.backward()

        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_(disc_params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer_disc.step()
        if rank == 0:
            for key, p in adapters.items():
                ema[key].mul_(EMA).add_(p.detach(), alpha=1 - EMA)

        if step == start + 1 or step % 20 == 0:
            stats = torch.stack([afa, sp, gen, disc]).detach()
            if world > 1:
                dist.all_reduce(stats)
            if rank == 0:
                a, s, g, d = (stats / world).tolist()
                print(f"Step {step}/{args.steps}  AFA {a:.4f}  SP {s:.4f}  "
                      f"G {g:.4f}  D {d:.4f}  grad {norm.item():.4f}", flush=True)

        if step % args.save_every == 0 or step == args.steps:
            local_rng = (torch.get_rng_state(), torch.cuda.get_rng_state())
            rng = [local_rng] * world
            if world > 1:
                dist.all_gather_object(rng, local_rng)
            if rank == 0:
                path = checkpoint_path(step)
                temp = path.with_suffix(".tmp")
                torch.save({
                    "mode": "joint", "step": step, "rng": rng,
                    "setup": (world, args.batch_size, args.seed),
                    "model": {k: p.detach() for k, p in adapters.items()},
                    "ema": ema, "optimizer": optimizer.state_dict(),
                    "discriminators": [d.state_dict() for d in discs],
                    "optimizer_disc": optimizer_disc.state_dict(),
                }, temp)
                temp.replace(path)
                print(f"Saved {path}", flush=True)
            if world > 1:
                dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, required=True, help="Total optimizer updates")
    parser.add_argument("--batch-size", type=int, default=2, help="Images per GPU per domain")
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.save_every) < 1:
        parser.error("Steps, batch size and save interval must be positive")
    if args.output.resolve().is_relative_to(args.data.resolve()):
        parser.error("Choose an output directory outside the dataset")
    rank = int(os.getenv("RANK", 0))
    world = int(os.getenv("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    try:
        train(args, device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
