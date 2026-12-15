import math

import torch
from diffusers import AutoencoderKL, DDIMInverseScheduler, DDIMScheduler, UNet2DConditionModel
from torch import nn
from transformers import CLIPTextModel, CLIPTokenizer

BASE = "stabilityai/sd-turbo"
PROMPTS = ("picture of a horse", "picture of a zebra")
RANK = 512
TIMESTEP = 999


def image_paths(folder):
    extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    paths = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in extensions)
    if not paths:
        raise ValueError(f"No images found in {folder}")
    return paths


class LoRALinear(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.lora_down = nn.Linear(base.in_features, RANK, bias=False, device=base.weight.device)
        self.lora_up = nn.Linear(RANK, base.out_features, bias=False, device=base.weight.device)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, x):
        y = self.base(x)
        return y + self.lora_up(self.lora_down(x.float())).to(y.dtype)


class Translator(nn.Module):
    def __init__(self, device):
        super().__init__()
        tokenizer = CLIPTokenizer.from_pretrained(BASE, subfolder="tokenizer", use_fast=False)
        encoder = CLIPTextModel.from_pretrained(BASE, subfolder="text_encoder").to(device).eval()
        self.vae = AutoencoderKL.from_pretrained(BASE, subfolder="vae").to(device).eval()
        self.net = UNet2DConditionModel.from_pretrained(BASE, subfolder="unet").to(device)
        self.requires_grad_(False)

        with torch.no_grad():
            conditions = []
            for prompt in PROMPTS:
                ids = tokenizer([prompt], padding="max_length", max_length=tokenizer.model_max_length,
                                truncation=True, return_tensors="pt").input_ids
                conditions.append(encoder(ids.to(device))[0].contiguous())
        self.conditions = torch.cat(conditions)
        del encoder

        self.sample = DDIMScheduler.from_pretrained(BASE, subfolder="scheduler")
        self.invert = DDIMInverseScheduler.from_pretrained(BASE, subfolder="scheduler")
        for scheduler in (self.invert, self.sample):
            scheduler.set_timesteps(1, device=device)
            for name in ("alphas_cumprod", "final_alpha_cumprod", "initial_alpha_cumprod"):
                value = getattr(scheduler, name, None)
                if torch.is_tensor(value):
                    setattr(scheduler, name, value.to(device))

        for name, layer in list(self.net.named_modules()):
            if isinstance(layer, nn.Linear) and name.endswith((".to_q", ".to_k", ".to_v", ".to_out.0")):
                self.net.set_submodule(name, LoRALinear(layer))
        if len(self.adapters()) != 256:
            raise RuntimeError("Expected 128 SD-Turbo attention projections")

    def adapters(self):
        return {name: p for name, p in self.named_parameters() if ".lora_" in name}

    @torch.no_grad()
    def load_adapters(self, state):
        params = self.adapters()
        if params.keys() != state.keys():
            raise ValueError("Checkpoint does not match the SD-Turbo LoRA layers")
        for name, param in params.items():
            if state[name].shape != param.shape:
                raise ValueError(f"Incorrect shape for {name}")
            param.copy_(state[name])

    def forward(self, images, source):
        """Source is a domain index or one index per image (horse=0, zebra=1)."""
        if isinstance(source, int):
            source = torch.full((len(images),), source, device=images.device)
        scale = self.vae.config.scaling_factor
        with torch.no_grad():
            z = self.vae.encode(images.clamp(-1, 1)).latent_dist.mode() * scale

        times = torch.full((len(images),), TIMESTEP, device=z.device, dtype=torch.long)
        for scheduler, domain in ((self.invert, source), (self.sample, 1 - source)):
            context = self.conditions.index_select(0, domain).to(z.dtype)
            x = scheduler.scale_model_input(z, TIMESTEP)
            pred = self.net(x, times, encoder_hidden_states=context).sample
            z = scheduler.step(pred, TIMESTEP, z).prev_sample

        decoded = self.vae.decode(z / scale).sample
        # Straight-through clamp preserves gradients through the frozen decoder.
        return decoded + (decoded.clamp(-1, 1) - decoded).detach()
