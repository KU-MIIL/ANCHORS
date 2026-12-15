import torch
import torch.distributed as dist
import torch.nn.functional as F
from vision_aided_loss import Discriminator


def gather(x):
    """Gather a global bank while retaining the graph for the local shard."""
    if not dist.is_initialized():
        return x
    x = x.contiguous()
    parts = [torch.empty_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, x)
    parts[dist.get_rank()] = x
    return torch.cat(parts)


def readout(anchors, bank):
    q = F.normalize(anchors, dim=-1, eps=1e-6)
    k = F.normalize(bank, dim=-1, eps=1e-6)
    logits = (q @ k.T.contiguous()) * (1 / 0.3)
    weights = logits.softmax(dim=0)
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
    return weights @ bank


def alignment(target, fake):
    anchors = target.flatten(0, 1)
    return F.mse_loss(readout(anchors, fake.flatten(0, 1)), readout(anchors, anchors))


def relations(tokens):
    # Second-order similarity compares the rows of the patch affinity matrix.
    for _ in range(2):
        x = F.normalize(tokens, dim=-1, eps=1e-6)
        tokens = torch.bmm(x, x.transpose(1, 2))
    return F.log_softmax(tokens / 0.1, dim=-1)


def preservation(source, fake):
    ref, pred = relations(source), relations(fake)
    return (ref.exp() * (ref - pred)).sum(dim=-1).mean()


class FeatureLoss:
    def __init__(self, device):
        self.encoder = torch.hub.load("facebookresearch/dinov2:main", "dinov2_vitb14",
                                      trust_repo=True).to(device).eval().requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def tokens(self, images, size):
        x = (images.clamp(-1, 1) + 1) * 0.5
        for width in (size, size * 14 // 16):
            if x.shape[-1] != width:
                x = F.interpolate(x, (width, width), mode="bicubic", align_corners=False,
                                  antialias=True)
        features = self.encoder.forward_features((x - self.mean) / self.std)
        return features["x_norm_patchtokens"].float()

    def __call__(self, real, fake):
        afa, sp = 0, 0
        for size in (512, 256, 128):
            with torch.no_grad():
                horse, zebra = map(gather, self.tokens(real, size).chunk(2))
            h2z, z2h = map(gather, self.tokens(fake, size).chunk(2))
            afa = afa + alignment(zebra, h2z) + alignment(horse, z2h)
            sp = sp + preservation(horse, h2z) + preservation(zebra, z2h)
        return afa / 6, sp / 6


def discriminator(device):
    disc = Discriminator(cv_type="clip", loss_type="multilevel_sigmoid", device="cuda")
    disc.cv_ensemble.requires_grad_(False)
    for name, module in disc.named_modules():
        if "attn" in name and hasattr(module, "fused_attn"):
            module.fused_attn = False
    return disc.to(device).train()


def noisy(images):
    x = images.float()
    t = torch.empty(len(x), 1, 1, 1, device=x.device).uniform_(0.9, 1)
    return t * x + (1 - t) * torch.randn_like(x)


def adversarial(disc, target, fake):
    trainable = [p for p in disc.parameters() if p.requires_grad]
    for p in trainable:
        p.requires_grad_(False)
    generator_loss = disc(noisy(fake), for_G=True).mean()
    for p in trainable:
        p.requires_grad_(True)
    negative = disc(noisy(fake.detach()), for_real=False).mean()
    positive = disc(noisy(target), for_real=True).mean()
    return generator_loss, (negative + positive) * 0.5
