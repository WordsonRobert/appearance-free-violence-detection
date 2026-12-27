"""Pixel baselines (reference models). Input x [B, T, 3, S, S] (normalised with the model's mean/std).

- mnv2_bilstm : torchvision MobileNetV2 (ImageNet-1k V2 weights) per frame -> 1280-d -> BiLSTM(256) -> mean -> 2.
- x3d_s       : PyTorchVideo X3D-S (Kinetics-400, torch.hub), T=13, S=160; head projection replaced by 2 classes.
- videomae_b  : HF MCG-NJU/videomae-base-finetuned-kinetics, T=16, S=224; classifier replaced by 2 classes.
DG parity (SAP §3): MixStyle (p 0.5, Beta(0.1,0.1)) on the per-clip statistics of the penultimate per-frame/token
features during training (the geometric models apply it to node embeddings); strong augmentation in data.py;
group-DRO in LODO runs (train loop).
"""

from __future__ import annotations

import os
import torch
import torch.nn as nn

SPECS = {
    "mnv2_bilstm": {"t": 16, "size": 224, "mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)},
    "x3d_s": {"t": 13, "size": 160, "mean": (0.45, 0.45, 0.45), "std": (0.225, 0.225, 0.225)},
    "videomae_b": {"t": 16, "size": 224, "mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)},
}
X3D_HUB = "facebookresearch/pytorchvideo:2ac6ed361309cb25144636ad82dd8bd6a4970e0c"
VIDEOMAE = "MCG-NJU/videomae-base-finetuned-kinetics"
VIDEOMAE_REV = "488eb9a0565f257b32866000305c8178965eb9f6"


def mixstyle(h: torch.Tensor, p: float = 0.5, alpha: float = 0.1) -> torch.Tensor:
    """h [B, N, D]: mix per-sample feature mean/std over N with a shuffled sample (Zhou et al. 2021)."""
    B = h.shape[0]
    if B < 2 or torch.rand(()) > p:
        return h
    mu = h.mean(1, keepdim=True)
    sd = (h.var(1, keepdim=True, unbiased=False) + 1e-6).sqrt()
    lam = torch.distributions.Beta(alpha, alpha).sample((B, 1, 1)).to(h.device, h.dtype)
    perm = torch.randperm(B, device=h.device)
    return (h - mu) / sd * (lam * sd + (1 - lam) * sd[perm]) + (lam * mu + (1 - lam) * mu[perm])


class MNv2BiLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        import torchvision

        m = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V2)
        self.features = m.features
        self.lstm = nn.LSTM(1280, 256, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(512, 2)

    def forward(self, x):
        B, T = x.shape[:2]
        f = self.features(x.flatten(0, 1)).mean((2, 3)).view(B, T, -1)
        if self.training:
            f = mixstyle(f)
        o, _ = self.lstm(f)
        return self.fc(self.drop(o.mean(1)))


class X3DS(nn.Module):
    def __init__(self):
        super().__init__()
        m = torch.hub.load(X3D_HUB, "x3d_s", pretrained=True, trust_repo=True)
        self.blocks = m.blocks
        head = self.blocks[-1]
        head.proj = nn.Linear(head.proj.in_features, 2)
        head.activation = None

    def forward(self, x):
        x = x.transpose(1, 2)  # [B, 3, T, S, S]
        for b in self.blocks[:-1]:
            x = b(x)
        if self.training:
            B, C = x.shape[:2]
            x = mixstyle(x.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(x.shape)
        out = self.blocks[-1](x)
        return out.view(out.shape[0], -1)


class VideoMAEB(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import VideoMAEForVideoClassification

        self.m = VideoMAEForVideoClassification.from_pretrained(VIDEOMAE, revision=VIDEOMAE_REV, num_labels=2,
                                                                ignore_mismatched_sizes=True)
        if os.environ.get("GATV_GRAD_CKPT") == "1":  # memory only: LayerNorm model, RNG preserved -> same math
            self.m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def forward(self, x):
        out = self.m.videomae(pixel_values=x)
        h = out.last_hidden_state  # [B, N, 768]
        if self.training:
            h = mixstyle(h)
        if self.m.fc_norm is not None:
            h = self.m.fc_norm(h.mean(1))
        else:
            h = h[:, 0]
        return self.m.classifier(h)


def build(name: str) -> nn.Module:
    return {"mnv2_bilstm": MNv2BiLSTM, "x3d_s": X3DS, "videomae_b": VideoMAEB}[name]()
