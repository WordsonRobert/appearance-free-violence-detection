"""Minimal stand-ins for the three mmcv helpers the vendored pyskl GCN code uses (BN/ReLU-family only)."""
import torch.nn as nn
from torch.nn.modules.batchnorm import _BatchNorm  # noqa: F401

_ACT = {"ReLU": nn.ReLU, "GELU": nn.GELU, "Sigmoid": nn.Sigmoid, "Tanh": nn.Tanh, "LeakyReLU": nn.LeakyReLU}


def build_norm_layer(cfg: dict, ch: int):
    t = cfg["type"]
    if t not in ("BN", "BN2d"):
        raise NotImplementedError(f"norm {t}")
    return "bn", nn.BatchNorm2d(ch, **{k: v for k, v in cfg.items() if k not in ("type", "requires_grad")})


def build_activation_layer(cfg: dict):
    kw = {k: v for k, v in cfg.items() if k != "type"}
    if cfg["type"] == "ReLU":
        kw.setdefault("inplace", True)
    return _ACT[cfg["type"]](**kw)
