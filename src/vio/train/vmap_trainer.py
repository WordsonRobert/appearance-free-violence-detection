"""Train M independent models of one architecture at once with torch.func.vmap (v2 §A3).

Per model k (seed s_k): own initialisation (torch.manual_seed(s_k) before construction), own data
order (np.random.default_rng(s_k) permutation each epoch), own optimiser state. Dropout draws come
from one generator seeded by the pack seed (vmap randomness="different"), so the reproducible unit
is the pack: (config_hash, seed block). All data are dense tensors already on the device.

Optimiser: Adam (PyTorch semantics, L2 weight decay added to the gradient like torch.optim.Adam),
linear warm-up from lr_start to lr over `warmup` epochs (per-epoch, as in the original code),
per-model global grad-norm clipping. Checkpoint selection: best validation AUROC per model (ties:
earlier epoch). Validation only — this module never sees test or OOD-target data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
from torch.func import functional_call, grad, stack_module_state, vmap

from ..eval.metrics import auroc


@dataclass
class TrainCfg:
    epochs: int = 30
    batch: int = 32
    lr: float = 1e-3
    lr_start: float | None = None
    warmup: int = 0
    weight_decay: float = 0.0
    clip: float | None = 1.0
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8
    eval_every: int = 1
    pack_seed: int = 0
    extra: dict = field(default_factory=dict)


def _ce(logits, y):
    return torch.nn.functional.cross_entropy(logits, y)


def train_pack(make_model: Callable[[], torch.nn.Module], seeds: list[int], inputs: tuple, y: torch.Tensor,
               train_idx: np.ndarray, val_idx: np.ndarray, cfg: TrainCfg, device="cuda", log=print,
               groups: torch.Tensor | None = None) -> dict:
    """inputs: tuple of tensors indexed on dim 0 by clip (e.g. (x, adj, mask)); y: long labels [N].
    groups: optional long [N] source-domain ids; with cfg.extra["group_dro_eta"] > 0 the loss is online group-DRO
    (Sagawa et al. 2020): per-model group weights q, q_g <- q_g * exp(eta * L_g) after every step, loss = sum q_g L_g
    (L_g = mean CE of group g in the batch, 0 if absent). Otherwise ERM.
    Returns per-model best val probabilities, best epochs, val AUROC curves, and final params."""
    models = []
    init_seeds = cfg.extra.get("init_seeds") or seeds  # variance decomposition (A-004 Q9): init seed per model
    for s in init_seeds:
        torch.manual_seed(s)
        models.append(make_model().to(device))
    params, bufs = stack_module_state(models)
    base = make_model().to("meta")
    M = len(seeds)

    eta = float(cfg.extra.get("group_dro_eta", 0.0))
    dro = eta > 0 and groups is not None
    n_groups = int(groups.max().item()) + 1 if dro else 1
    q = torch.full((M, n_groups), 1.0 / n_groups, device=device)
    # optional per-model multipliers (tuning packs: several configurations x seeds in one vmap pack)
    lrm = torch.as_tensor(cfg.extra.get("lr_mult", [1.0] * M), dtype=torch.float32, device=device)
    wdm = torch.as_tensor(cfg.extra.get("wd_mult", [1.0] * M), dtype=torch.float32, device=device)
    assert lrm.shape == (M,) and wdm.shape == (M,)

    def per_model(v, like):
        return v.view(-1, *([1] * (like.dim() - 1)))

    def loss_fn(p, b, *batch):
        *xs, yy = batch
        return _ce(functional_call(base, (p, b), tuple(xs)), yy)

    def dro_loss_fn(p, b, qq, gg, *batch):
        *xs, yy = batch
        ce = torch.nn.functional.cross_entropy(functional_call(base, (p, b), tuple(xs)), yy, reduction="none")
        oh = (gg.unsqueeze(-1) == torch.arange(n_groups, device=gg.device)).to(ce.dtype)  # [B, G]
        gl = (oh * ce.unsqueeze(-1)).sum(0) / oh.sum(0).clamp_min(1.0)
        return (qq * gl).sum(), gl.detach()

    if dro:
        g_fn = vmap(grad(dro_loss_fn, has_aux=True), in_dims=(0, 0, 0, 0) + (0,) * (len(inputs) + 1),
                    randomness="different")
    else:
        g_fn = vmap(grad(loss_fn), in_dims=(0, 0) + (0,) * (len(inputs) + 1), randomness="different")

    def predict(p, b, *xs):
        return torch.softmax(functional_call(base, (p, b), tuple(xs)), dim=-1)[..., 1]

    pred_fn = vmap(predict, in_dims=(0, 0) + (None,) * len(inputs))

    m1 = {k: torch.zeros_like(v) for k, v in params.items()}
    m2 = {k: torch.zeros_like(v) for k, v in params.items()}
    step = 0
    rngs = [np.random.default_rng(s) for s in (cfg.extra.get("order_seeds") or seeds)]  # data order per model
    yv = y[val_idx].cpu().numpy()
    best = {"auc": np.full(M, -np.inf), "epoch": np.zeros(M, int), "prob": np.zeros((M, len(val_idx)))}
    best_params = {k: v.detach().clone() for k, v in params.items()}
    curves = []
    torch.manual_seed(cfg.pack_seed)
    n_tr = len(train_idx)
    steps_per_epoch = int(np.ceil(n_tr / cfg.batch))
    for ep in range(cfg.epochs):
        if cfg.warmup and ep < cfg.warmup and cfg.lr_start is not None:
            lr = cfg.lr_start + (cfg.lr - cfg.lr_start) * ep / cfg.warmup
        else:
            lr = cfg.lr
        perms = np.stack([r.permutation(train_idx) for r in rngs])  # [M, n_tr]
        for module in models:
            module.train()
        base.train()
        for s in range(steps_per_epoch):
            idx = torch.as_tensor(perms[:, s * cfg.batch : (s + 1) * cfg.batch], device=device)  # [M, B]
            batch = tuple(t[idx] for t in inputs) + (y[idx],)
            if dro:
                g, gl = g_fn(params, bufs, q, groups[idx], *batch)
                with torch.no_grad():
                    q = q * torch.exp(eta * gl)
                    q = q / q.sum(1, keepdim=True)
            else:
                g = g_fn(params, bufs, *batch)
            if cfg.weight_decay:
                g = {k: g[k] + cfg.weight_decay * per_model(wdm, params[k]) * params[k] for k in g}
            if cfg.clip:
                norm = torch.sqrt(sum((g[k].reshape(M, -1) ** 2).sum(1) for k in g))
                scale = torch.clamp(cfg.clip / (norm + 1e-6), max=1.0)
                g = {k: v * scale.view(-1, *([1] * (v.dim() - 1))) for k, v in g.items()}
            step += 1
            b1, b2 = cfg.betas
            with torch.no_grad():
                for k in params:
                    m1[k].mul_(b1).add_(g[k], alpha=1 - b1)
                    m2[k].mul_(b2).addcmul_(g[k], g[k], value=1 - b2)
                    mh = m1[k] / (1 - b1**step)
                    vh = m2[k] / (1 - b2**step)
                    params[k] = params[k] - lr * per_model(lrm, mh) * mh / (vh.sqrt() + cfg.eps)
        if (ep + 1) % cfg.eval_every == 0 or ep == cfg.epochs - 1:
            base.eval()
            with torch.no_grad():
                ch = int(cfg.extra.get("eval_chunk", 64))
                parts = []
                for c0 in range(0, len(val_idx), ch):
                    vi = torch.as_tensor(val_idx[c0 : c0 + ch], device=device)
                    parts.append(pred_fn(params, bufs, *tuple(t[vi] for t in inputs)))
                prob = torch.cat(parts, 1).cpu().numpy()  # [M, n_val]
            aucs = np.array([auroc(yv, prob[k]) for k in range(M)])
            curves.append(aucs)
            improved = aucs > best["auc"]
            best["auc"][improved] = aucs[improved]
            best["epoch"][improved] = ep
            best["prob"][improved] = prob[improved]
            imp = torch.as_tensor(improved, device=device)
            for k in params:
                sel = imp.view(-1, *([1] * (params[k].dim() - 1)))
                best_params[k] = torch.where(sel, params[k].detach(), best_params[k])
            log(f"[vmap] epoch {ep + 1}/{cfg.epochs} lr={lr:.2e} val AUROC mean={aucs.mean():.4f} "
                f"min={aucs.min():.4f} max={aucs.max():.4f}")
    return {"seeds": list(seeds), "best_val_auc": best["auc"], "best_epoch": best["epoch"],
            "val_prob": best["prob"], "val_idx": np.asarray(val_idx), "curves": np.array(curves),
            "best_params": {k: v.cpu() for k, v in best_params.items()}, "buffers": {k: v.cpu() for k, v in bufs.items()}}


def predict_pack(make_model, best_params: dict, buffers: dict, inputs: tuple, device="cuda", chunk: int = 512):
    """Scores for any clips (used for OOD/sealed-test inference by the caller)."""
    base = make_model().to("meta")
    base.eval()
    p = {k: v.to(device) for k, v in best_params.items()}
    b = {k: v.to(device) for k, v in buffers.items()}

    def predict(pp, bb, *xs):
        return torch.softmax(functional_call(base, (pp, bb), tuple(xs)), dim=-1)[..., 1]

    f = vmap(predict, in_dims=(0, 0) + (None,) * len(inputs))
    out = []
    with torch.no_grad():
        n = inputs[0].shape[0]
        for s in range(0, n, chunk):
            out.append(f(p, b, *(t[s : s + chunk].to(device) for t in inputs)).cpu())
    return torch.cat(out, dim=1).numpy()
