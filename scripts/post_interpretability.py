"""POST HOC / EXPLORATORY (after unblinding, Family 4): interpretability suite (paper T8, F9).

python scripts/post_interpretability.py [--families cign3d pg-L4] [--max-clips N] [--adebayo-clips 60]

Models: the selected RWF configuration of each family (vio.eval.assemble.cells; tuning pack members of the selected
tcfg, seeds 0-2), loaded from the saved params.pt (no retraining). Before use, every member's validation scores are
re-computed and compared with the run's val_preds.parquet (max |diff| <= 1e-3, else the member is refused).

Attribution unit = present person-frame node (t, k) of a clip (nmask & tmask). Methods:
  attn_pool  readout attention-pooling weight of the node (the model's own node attention)
  attn_gat   attention the node receives from other persons in the EdgeGATv2 layers (mean over layers, heads)
  saliency   sum_f |d(logit_pred - logit_other)/d x_tkf|
  ig         integrated gradients (32 midpoint steps) towards the predicted class, baseline = node features at the
             training mean (the model's standardisation buffer node_mu), summed over features
  gnnexp     GNNExplainer-style soft node mask (sigmoid, 150 Adam steps per clip; node raw features and their edges
             interpolated towards the training means; loss = -log p_pred + 0.005 mean(mask) + 0.1 mask entropy)
  pgexp      PGExplainer-style parametric explainer: MLP on the frozen final node embedding -> node mask, trained on
             the validation clips with the same loss, applied to validation and test clips
  random     uniform random ranking (3 draws), the reference
Faithfulness (hard removal = node removed from nmask, as the model treats absent persons): deletion curve (remove
the top f of present nodes), insertion curve (keep only the top f), f = 0, 0.1, ..., 1; AUC by the trapezoid rule of
the predicted-class probability; fidelity+ = p(full) - p(top 20% removed), fidelity- = p(full) - p(only top 20%
kept). Adebayo cascading model randomization (member seed 0): layers re-initialised from the output inwards,
Spearman rank correlation of each method's attribution magnitude with the original. Planted-signal check: a PersonGraphNet
trained on synthetic graphs whose positive label is caused by a known set of (t, k) nodes; recovery AUROC and
precision@|planted| per method.

Outputs results/post/interpretability/{summary.json, faithfulness_per_clip.parquet, curves.json, adebayo.json,
planted.json, examples.json}; one ledger entry (kind post_interpretability).
"""
import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vio.data.protocols import labels_for, load_graphs, load_lift, load_obj, protocol_split, protocol_test  # noqa: E402
from vio.eval.metrics import auroc  # noqa: E402
from vio.integrity import ledger  # noqa: E402
from vio.integrity.hashing import sha256_file  # noqa: E402

OUT = ROOT / "results/post/interpretability"
FRACS = np.round(np.linspace(0, 1, 11), 2)
SEED = 20261213
METHODS = ["attn_pool", "attn_gat", "saliency", "ig", "gnnexp", "pgexp"]
# mask regularisation of the GNNExplainer / PGExplainer objectives; chosen on the synthetic planted-signal task only
# (scripts/post_interpretability.py --tune-masks), never on the real-data faithfulness numbers
# planted-signal recovery AUROC (gnnexp/pgexp): size 0.005 -> 0.51/0.004, 0.05 -> 0.53/0.004, 0.2 -> 0.97/0.999,
# 0.5 -> 0.99/0.999, 1.0 -> 0.99/0.999 (entropy 0.1); 0.5 = middle of the plateau
SIZE_COEF, ENT_COEF = 0.5, 0.1


# ---------------------------------------------------------------- core metrics (unit-tested) -------------------
def trapz_auc(fracs, vals) -> float:
    fracs, vals = np.asarray(fracs, float), np.asarray(vals, float)
    return float(np.sum((vals[1:] + vals[:-1]) * np.diff(fracs)) / 2.0)


def removal_masks(score: np.ndarray, present: np.ndarray, fracs=FRACS):
    """score, present [T,K]. Returns (deletion, insertion) bool arrays [len(fracs),T,K] of nodes KEPT.
    Order: present nodes by descending score (ties by flat index); n_f = ceil(f * n_present)."""
    flat = np.flatnonzero(present.ravel())
    order = flat[np.argsort(-score.ravel()[flat], kind="stable")]
    n = len(order)
    dele, ins = [], []
    for f in fracs:
        k = int(np.ceil(f * n - 1e-9))
        d = present.ravel().copy()
        d[order[:k]] = False
        i = np.zeros_like(d)
        i[order[:k]] = True
        dele.append(d.reshape(present.shape))
        ins.append(i.reshape(present.shape))
    return np.stack(dele), np.stack(ins)


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def recovery(score, present, truth):
    """AUROC of the attribution for the planted nodes among present nodes, and precision@|truth|."""
    s, t = score[present], truth[present].astype(int)
    if t.sum() == 0 or t.sum() == len(t):
        return float("nan"), float("nan")
    k = int(t.sum())
    top = np.argsort(-s, kind="stable")[:k]
    return auroc(t, s), float(t[top].mean())


def boot_ci(x, n=2000, seed=SEED):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


# ---------------------------------------------------------------- model / data -----------------------------------
def wait_for_ram(min_gb=4.0, poll=30):
    """Shared laptop (14 GB): wait until MemAvailable >= min_gb before a heavy step (coordinator rule)."""
    while True:
        kb = int([x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable")][0].split()[1])
        if kb / 2**20 >= min_gb:
            return
        print(json.dumps({"waiting_for_ram_gb": round(kb / 2**20, 2)}), flush=True)
        time.sleep(poll)


def build_inputs(rung, ids):
    from vio.graphs.lift_blocks import RUNG3D, build_3d_inputs
    from vio.graphs.person_graph import rung_columns

    G, _ = load_graphs(ids)
    if rung in RUNG3D:
        blocks3d, with_contact = RUNG3D[rung]
        ncol, ecol = rung_columns("L4")
        Z, _ = load_lift(ids)
        if "obj" in blocks3d:
            Z["obj"], _ = load_obj(ids)
        node, edge = build_3d_inputs(G, Z, ncol, ecol, blocks3d, with_contact)
    else:
        ncol, ecol = rung_columns(rung)
        node = np.ascontiguousarray(G["node"][..., ncol])
        edge = np.ascontiguousarray(G["edge"][..., ecol])
    return node, edge, G["nmask"], G["tmask"]


def patch_gat_capture():
    """Runtime copy of EdgeGATv2.forward (identical math) that also stores the attention tensor."""
    import torch
    import torch.nn.functional as F

    from vio.models import person_graph_net as P

    def forward(self, h, e, nm, m, adj=None):
        B, T, K, d = h.shape
        q = self.wq(h).view(B, T, K, 1, self.h, self.c)
        k = self.wk(h).view(B, T, 1, K, self.h, self.c)
        ee = self.we(e).view(B, T, K, K, self.h, self.c)
        s = (F.leaky_relu(q + k + ee, 0.2) * self.att).sum(-1)
        eye = torch.eye(K, dtype=torch.bool, device=h.device)
        valid = nm.unsqueeze(-1) & nm.unsqueeze(-2) | (eye & nm.unsqueeze(-1))
        if adj is not None:
            valid = valid & (adj | eye)
        s = s.masked_fill(~valid.unsqueeze(-1), float("-inf"))
        a = torch.nan_to_num(torch.softmax(s, dim=-2), nan=0.0)
        self._last_att = a
        a = F.dropout(a, self.p, self.training)
        v = self.wv(h).view(B, T, 1, K, self.h, self.c) + ee
        msg = (a.unsqueeze(-1) * v).sum(-3).reshape(B, T, K, d)
        return self.ln(h + F.dropout(self.out(F.gelu(msg)), self.p, self.training)) * m

    P.EdgeGATv2.forward = forward


class Member:
    """One trained model (a member of a tuning pack) with hooks for attention / embeddings."""

    def __init__(self, family, run_dir, k, dev):
        import torch

        from vio.models.cign3d import CIGN3D
        from vio.models.person_graph_net import PersonGraphNet

        cfg = json.loads((run_dir / "config.json").read_text())
        ck = torch.load(run_dir / "params.pt", map_location="cpu", weights_only=True)
        ps = ck["pack_size"]
        pk = ck["packs"][k // ps]
        j = k % ps
        params = {n: v[j] for n, v in pk["best_params"].items()}
        bufs = {n: v[j] for n, v in pk["buffers"].items()}
        cls = CIGN3D if family == "cign3d" else PersonGraphNet
        nf, ne = cfg["n_node_feat"], cfg["n_edge_feat"]
        net = cls(nf, ne, np.zeros(nf), np.ones(nf), np.zeros(ne), np.ones(ne), d=cfg["d"], de=cfg["de"],
                  layers=cfg["layers"], heads=cfg["heads"], p=cfg["dropout"])
        net.load_state_dict({**params, **bufs})
        self.net = net.to(dev).eval()
        for prm in self.net.parameters():
            prm.requires_grad_(False)  # attributions differentiate w.r.t. inputs / masks only
        self.dev = dev
        self.seed = ck["seeds"][k]
        self.tcfg = ck["member_cfg"][k]
        self._pool = None
        self._emb = None
        self.net.pool.register_forward_hook(lambda m, i, o: setattr(self, "_pool", o))
        self.net.tb[-1].register_forward_hook(lambda m, i, o: setattr(self, "_emb", o))

    def logits(self, node, edge, nmask, tmask):
        return self.net(node, edge, nmask, tmask)

    def prob(self, node, edge, nmask, tmask):
        import torch

        with torch.no_grad():
            return torch.softmax(self.logits(node, edge, nmask, tmask), -1)[:, 1]


def to_t(x, dev, dtype=None):
    import torch

    t = torch.from_numpy(np.ascontiguousarray(x)).to(dev)
    return t.float() if dtype == "f" else t


def dev_batch(X, ix, dev):
    """Host fp16 node/edge -> device float32; masks as bool."""
    return [X[0][ix].to(dev).float(), X[1][ix].to(dev).float(), X[2][ix].to(dev), X[3][ix].to(dev)]


def interp(net, node, edge, mask, nm):
    """node/edge towards training means: node' = mu + mask*(node-mu); edge' = emu + mask_i*mask_j*(edge-emu)."""
    mu = net.node_mu
    emu = net.edge_mu
    mk = (mask * nm.float()).unsqueeze(-1)
    node2 = mu + mk * (node - mu)
    mm = (mask.unsqueeze(-1) * mask.unsqueeze(-2)).unsqueeze(-1)
    edge2 = emu + mm * (edge - emu)
    return node2, edge2


def attributions(M, node, edge, nmask, tmask, pred, which=METHODS, pg=None, steps_gnn=150):
    """All attributions [B,T,K] (numpy) for a batch of clips; pred [B] predicted class (0/1)."""
    import torch

    net = M.net
    nm = (nmask & tmask.unsqueeze(-1))
    sign = (pred.float() * 2 - 1).view(-1, 1)  # +1: violent predicted
    out = {}
    with torch.no_grad():
        M.logits(node, edge, nmask, tmask)
        if "attn_pool" in which:
            s = M._pool.squeeze(-1).masked_fill(~nm, float("-inf"))
            B = s.shape[0]
            out["attn_pool"] = torch.nan_to_num(torch.softmax(s.reshape(B, -1), -1), nan=0.0).view_as(s)
        if "attn_gat" in which:
            acc = 0
            for g in net.gat:
                a = g._last_att.mean(-1)  # [B,T,K(i),K(j)]
                K = a.shape[-1]
                a = a * (~torch.eye(K, dtype=torch.bool, device=a.device)).float()
                acc = acc + a.sum(-2)  # received by j
            out["attn_gat"] = acc / len(net.gat)
    if "saliency" in which:
        x = node.clone().requires_grad_(True)
        lg = M.logits(x, edge, nmask, tmask)
        tgt = ((lg[:, 1] - lg[:, 0]) * sign.squeeze(-1)).sum()
        (g,) = torch.autograd.grad(tgt, x)
        out["saliency"] = g.abs().sum(-1).detach()
    if "ig" in which:
        mu = net.node_mu.expand_as(node)
        tot = torch.zeros_like(node)
        nstep = 32
        for i in range(nstep):
            al = (i + 0.5) / nstep
            x = (mu + al * (node - mu)).detach().requires_grad_(True)
            lg = M.logits(x, edge, nmask, tmask)
            tgt = ((lg[:, 1] - lg[:, 0]) * sign.squeeze(-1)).sum()
            (g,) = torch.autograd.grad(tgt, x)
            tot = tot + g / nstep
        out["ig"] = ((node - mu) * tot).sum(-1).detach()
    if "gnnexp" in which:
        th = torch.ones(nm.shape, device=node.device, requires_grad=True)
        opt = torch.optim.Adam([th], lr=0.05)
        for _ in range(steps_gnn):
            mk = torch.sigmoid(th)
            n2, e2 = interp(net, node, edge, mk, nm)
            lp = torch.log_softmax(M.logits(n2, e2, nmask, tmask), -1)
            lpp = lp.gather(1, pred.view(-1, 1)).squeeze(1)
            nmf = nm.float()
            ent = -(mk * torch.log(mk + 1e-8) + (1 - mk) * torch.log(1 - mk + 1e-8))
            reg = ((mk * nmf).sum((1, 2)) / nmf.sum((1, 2)).clamp_min(1)) * SIZE_COEF + \
                  ((ent * nmf).sum((1, 2)) / nmf.sum((1, 2)).clamp_min(1)) * ENT_COEF
            loss = (-lpp + reg).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        out["gnnexp"] = torch.sigmoid(th).detach()
    if "pgexp" in which and pg is not None:
        with torch.no_grad():
            M.logits(node, edge, nmask, tmask)
            out["pgexp"] = torch.sigmoid(pg(M._emb).squeeze(-1))
    res = {}
    for k, v in out.items():
        v = v.float().masked_fill(~nm, 0.0) if v.dtype != torch.bool else v
        res[k] = v.cpu().numpy()
    return res


def train_pgexplainer(M, batches, epochs=30, seed=SEED):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    d = M.net.pool.in_features
    pg = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 1)).to(M.dev)
    opt = torch.optim.Adam(pg.parameters(), lr=3e-3)
    for _ in range(epochs):
        for node, edge, nmask, tmask, pred in batches:
            nm = nmask & tmask.unsqueeze(-1)
            with torch.no_grad():
                M.logits(node, edge, nmask, tmask)
                emb = M._emb.detach()
            mk = torch.sigmoid(pg(emb).squeeze(-1))
            n2, e2 = interp(M.net, node, edge, mk, nm)
            lp = torch.log_softmax(M.logits(n2, e2, nmask, tmask), -1).gather(1, pred.view(-1, 1)).squeeze(1)
            nmf = nm.float()
            ent = -(mk * torch.log(mk + 1e-8) + (1 - mk) * torch.log(1 - mk + 1e-8))
            reg = ((mk * nmf).sum((1, 2)) / nmf.sum((1, 2)).clamp_min(1)) * SIZE_COEF + \
                  ((ent * nmf).sum((1, 2)) / nmf.sum((1, 2)).clamp_min(1)) * ENT_COEF
            loss = (-lp + reg).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    for p in pg.parameters():
        p.requires_grad_(False)
    return pg


def faithfulness(M, node1, edge1, nmask1, tmask1, pred, scores, chunk=64):
    """One clip. scores: method -> [T,K]. Returns per method dict with curves, AUCs, fidelity."""
    import torch

    present = (nmask1 & tmask1[:, None])
    p_full = None
    res = {}
    for meth, sc in scores.items():
        d, i = removal_masks(sc, present)
        masks = np.concatenate([d, i])  # [22,T,K]
        nm = torch.from_numpy(masks).to(M.dev)
        n = len(masks)
        probs = []
        for s0 in range(0, n, chunk):
            sl = slice(s0, s0 + chunk)
            b = nm[sl].shape[0]
            pr = M.prob(node1.expand(b, -1, -1, -1), edge1.expand(b, -1, -1, -1, -1), nm[sl],
                        torch.from_numpy(tmask1).to(M.dev).expand(b, -1))
            probs.append(pr.cpu().numpy())
        pv = np.concatenate(probs)
        pv = pv if pred == 1 else 1 - pv
        dc, ic = pv[:len(FRACS)], pv[len(FRACS):]
        p_full = dc[0]
        k20 = list(FRACS).index(0.2)
        res[meth] = {"del_curve": dc.tolist(), "ins_curve": ic.tolist(), "del_auc": trapz_auc(FRACS, dc),
                     "ins_auc": trapz_auc(FRACS, ic), "fid_plus": float(p_full - dc[k20]),
                     "fid_minus": float(p_full - ic[k20]), "n_present": int(present.sum())}
    return res


def cascade_groups(net, family):
    if family == "cign3d":
        names = ["head", "ppool", "ptx", "pair", "pool", "tb.2", "gat.2", "tb.1", "gat.1", "tb.0", "gat.0", "t0",
                 "eenc", "encoders"]
    else:
        names = ["head", "pool", "tb.1", "gat.1", "tb.0", "gat.0", "t0", "eenc", "enc"]
    mods = []
    for n in names:
        if n == "encoders":
            mods.append((n, [net.enc2, net.enc3, net.encr, net.ln]))
        elif "." in n:
            a, b = n.split(".")
            mods.append((n, [getattr(net, a)[int(b)]]))
        else:
            mods.append((n, [getattr(net, n)]))
    return mods


def reinit(mods, seed):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    with torch.no_grad():
        for m in mods:
            for sub in m.modules():
                if hasattr(sub, "reset_parameters"):
                    sub.reset_parameters()
                if isinstance(getattr(sub, "att", None), nn.Parameter):
                    nn.init.xavier_uniform_(sub.att)


# ---------------------------------------------------------------- planted-signal synthetic check -----------------
def planted_data(n, rng, T=16, K=4, F=8, E=2):
    node = rng.normal(size=(n, T, K, F)).astype(np.float32)
    edge = rng.normal(size=(n, T, K, K, E)).astype(np.float32)
    nmask = rng.random((n, T, K)) < 0.85
    tmask = np.ones((n, T), bool)
    y = (rng.random(n) < 0.5).astype(int)
    truth = np.zeros((n, T, K), bool)
    for c in np.flatnonzero(y):
        k = rng.integers(K)
        t0 = rng.integers(0, T - 4)
        truth[c, t0:t0 + 4, k] = True
        nmask[c, t0:t0 + 4, k] = True
        node[c, t0:t0 + 4, k, :2] += 3.0
    return node, edge, nmask, tmask, y, truth


def planted_check(dev, seed=SEED):
    import torch

    from vio.models.person_graph_net import PersonGraphNet

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    tr = planted_data(3000, rng)
    te = planted_data(400, rng)
    F, E = tr[0].shape[-1], tr[1].shape[-1]
    net = PersonGraphNet(F, E, np.zeros(F), np.ones(F), np.zeros(E), np.ones(E), d=32, de=8, layers=2, heads=4,
                         p=0.1).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    X = [to_t(a, dev) for a in tr[:4]]
    yt = torch.from_numpy(tr[4]).long().to(dev)
    for _ in range(12):
        net.train()
        perm = torch.randperm(len(yt), device=dev)
        for s in range(0, len(yt), 64):
            ix = perm[s:s + 64]
            loss = torch.nn.functional.cross_entropy(net(X[0][ix], X[1][ix], X[2][ix], X[3][ix]), yt[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()

    class _M(Member):
        def __init__(self, net):
            self.net, self.dev, self._pool, self._emb = net, dev, None, None
            net.pool.register_forward_hook(lambda m, i, o: setattr(self, "_pool", o))
            net.tb[-1].register_forward_hook(lambda m, i, o: setattr(self, "_emb", o))

    M = _M(net)
    Xe = [to_t(a, dev) for a in te[:4]]
    pe = M.prob(*Xe).cpu().numpy()
    test_auc = auroc(te[4], pe)
    pos = np.flatnonzero((te[4] == 1) & (pe >= 0.5))
    Xtr = [to_t(a, dev) for a in tr[:4]]
    ptr = M.prob(*Xtr).cpu().numpy()
    trpos = np.flatnonzero((tr[4] == 1) & (ptr >= 0.5))[:400]
    bt = [(Xtr[0][trpos[s:s + 64]], Xtr[1][trpos[s:s + 64]], Xtr[2][trpos[s:s + 64]], Xtr[3][trpos[s:s + 64]],
           torch.ones(len(trpos[s:s + 64]), dtype=torch.long, device=dev)) for s in range(0, len(trpos), 64)]
    pg = train_pgexplainer(M, bt, epochs=15)
    res = {m: {"auroc": [], "prec": []} for m in METHODS + ["random"]}
    rng2 = np.random.default_rng(seed + 1)
    for s in range(0, len(pos), 64):
        ix = pos[s:s + 64]
        b = [x[ix] for x in Xe]
        A = attributions(M, *b, torch.ones(len(ix), dtype=torch.long, device=dev), pg=pg, steps_gnn=100)
        A["random"] = rng2.random(A["saliency"].shape)
        pres = (te[2][ix] & te[3][ix][:, :, None])
        for m, v in A.items():
            for c in range(len(ix)):
                a_, p_ = recovery(v[c], pres[c], te[5][ix[c]])
                res[m]["auroc"].append(a_)
                res[m]["prec"].append(p_)
    return {"synthetic_test_auroc": test_auc, "n_explained": int(len(pos)),
            "methods": {m: {"recovery_auroc_mean": float(np.nanmean(v["auroc"])),
                            "recovery_auroc_ci": boot_ci(v["auroc"]),
                            "precision_at_k_mean": float(np.nanmean(v["prec"])),
                            "precision_at_k_ci": boot_ci(v["prec"])} for m, v in res.items()}}


# ---------------------------------------------------------------- main --------------------------------------------
def rwf_test_labels(ids):
    spec = importlib.util.spec_from_file_location("unblind", ROOT / "scripts/unblind.py")
    u = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(u)
    lab = u.sealed_rwf_labels()  # requires UNBLINDED.lock to exist (checked by the caller)
    return np.array([int(lab.loc[c]) for c in ids])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=["cign3d", "pg-L4"])
    ap.add_argument("--max-clips", type=int, help="pilot: first N val and N test clips")
    ap.add_argument("--adebayo-clips", type=int, default=60)
    ap.add_argument("--members", type=int, default=3, help="selected-config members (seeds) to use")
    ap.add_argument("--no-ledger", action="store_true", help="development run: no ledger entry")
    a = ap.parse_args()
    import torch

    from vio.eval.assemble import cells
    from vio.integrity.rundirs import find_run_dir

    if not (ROOT / "UNBLINDED.lock").exists():
        raise SystemExit("post hoc script: requires UNBLINDED.lock (test labels are read)")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    patch_gat_capture()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
    st = time.time()
    rng = np.random.default_rng(SEED)
    _, _, va = protocol_split("rwf")
    te = protocol_test("rwf")
    if a.max_clips:
        va, te = va[:a.max_clips], te[:a.max_clips]
    yva = labels_for(va)
    yte = rwf_test_labels(te)
    C = {c.family: c for c in cells(families=a.families) if c.protocol == "rwf"}
    rows, summary, curves, adebayo, examples = [], {}, {}, {}, {}
    try:
        for fam in a.families:
            c = C[fam]
            m0 = c.members[0]
            run = find_run_dir(ROOT, m0.run_id)
            cfg = json.loads((run / "config.json").read_text())
            ck = torch.load(run / "params.pt", map_location="cpu", weights_only=True)
            ks = [k for k, (s, t) in enumerate(zip(ck["seeds"], ck["member_cfg"])) if t == c.selected][:a.members]
            wait_for_ram()
            node, edge, nmask, tmask = build_inputs(cfg["rung"], va + te)
            vp = pd.read_parquet(run / "val_preds.parquet")
            for k in ks:
                M = Member(fam, run, k, dev)
                X = [to_t(node, "cpu"), to_t(edge, "cpu"), to_t(nmask, "cpu"), to_t(tmask, "cpu")]  # fp16 on host
                prob = np.concatenate([M.prob(*dev_batch(X, slice(s, s + 32), dev)).cpu().numpy()
                                       for s in range(0, len(X[0]), 32)])
                ref = vp[(vp.seed == M.seed) & (vp.tcfg == M.tcfg)].set_index("clip_id").loc[va, "prob"].to_numpy()
                vdiff = float(np.max(np.abs(prob[:len(va)] - ref)))
                if vdiff > 1e-3:
                    raise SystemExit(f"{fam} member {k}: checkpoint does not reproduce val preds ({vdiff})")
                pred = (prob >= 0.5).astype(int)
                # PGExplainer trained on validation clips
                bt = []
                for s in range(0, len(va), 32):
                    sl = slice(s, s + 32)
                    bt.append((*dev_batch(X, sl, dev), torch.from_numpy(pred[sl]).to(dev)))
                pg = train_pgexplainer(M, bt, epochs=30, seed=SEED + k)
                ids = va + te
                for s in range(0, len(ids), 16):
                    sl = slice(s, s + 16)
                    b = dev_batch(X, sl, dev)
                    A = attributions(M, *b, torch.from_numpy(pred[sl]).to(dev), pg=pg)
                    for r in range(3):
                        A[f"random{r}"] = rng.random(A["saliency"].shape)
                    for j in range(b[0].shape[0]):
                        ci = s + j
                        sc = {m: v[j] for m, v in A.items()}
                        f = faithfulness(M, b[0][j:j + 1], b[1][j:j + 1], nmask[ci], tmask[ci], int(pred[ci]), sc)
                        part = "val" if ci < len(va) else "test"
                        lab = int(yva[ci] if ci < len(va) else yte[ci - len(va)])
                        for meth, v in f.items():
                            rows.append({"family": fam, "member_seed": M.seed, "part": part, "clip_id": ids[ci],
                                         "label": lab, "pred": int(pred[ci]), "method": meth,
                                         **{kk: v[kk] for kk in ("del_auc", "ins_auc", "fid_plus", "fid_minus",
                                                                 "n_present")}})
                            curves.setdefault(f"{fam}|{part}|{meth}", []).append([v["del_curve"], v["ins_curve"]])
                        if M.seed == ck["seeds"][ks[0]] and len(examples.get(fam, [])) < 6 and part == "test":
                            examples.setdefault(fam, []).append(
                                {"clip_id": ids[ci], "label": lab, "pred": int(pred[ci]), "prob": float(prob[ci]),
                                 "present": (nmask[ci] & tmask[ci][:, None]).astype(int).tolist(),
                                 **{m: np.round(sc[m], 5).tolist() for m in METHODS}})
                print(json.dumps({"family": fam, "member": k, "seed": M.seed, "val_repro_max_abs_diff": vdiff,
                                  "clips": len(ids), "elapsed_s": round(time.time() - st)}), flush=True)
                # Adebayo cascading randomization on the first member only
                if k == ks[0]:
                    sub = list(range(min(a.adebayo_clips, len(va))))
                    b = dev_batch(X, sub, dev)
                    pr = torch.from_numpy(pred[sub]).to(dev)
                    which = ["attn_pool", "attn_gat", "saliency", "ig", "gnnexp"]
                    base = attributions(M, *b, pr, which=which, steps_gnn=100)
                    pres = (nmask[sub] & tmask[sub][:, :, None])
                    stages = []
                    for gi, (name, mods) in enumerate(cascade_groups(M.net, fam)):
                        reinit(mods, SEED + gi)
                        Ar = attributions(M, *b, pr, which=which, steps_gnn=100)
                        stages.append({"randomized_through": name, **{
                            m: float(np.nanmean([spearman(np.abs(base[m][c][pres[c]]), np.abs(Ar[m][c][pres[c]]))
                                                 for c in range(len(sub))])) for m in which}})
                    adebayo[fam] = {"member_seed": M.seed, "n_clips": len(sub), "cascade": stages}
                del M
                torch.cuda.empty_cache()
        df = pd.DataFrame(rows)
        df["method"] = df["method"].str.replace(r"random\d", "random", regex=True)
        for (fam, part, meth), g in df.groupby(["family", "part", "method"]):
            gg = g.groupby(["clip_id", "member_seed"])[["del_auc", "ins_auc", "fid_plus", "fid_minus"]].mean()
            summary.setdefault(fam, {}).setdefault(part, {})[meth] = {
                k: {"mean": float(gg[k].mean()), "ci95": boot_ci(gg[k].to_numpy())} for k in gg.columns}
            summary[fam][part][meth]["n_clip_member"] = int(len(gg))
        # paired differences vs random (per clip x member)
        for fam in summary:
            for part in summary[fam]:
                g = df[(df.family == fam) & (df.part == part)]
                rnd = g[g.method == "random"].groupby(["clip_id", "member_seed"])[["del_auc", "ins_auc"]].mean()
                for meth in METHODS:
                    mm = g[g.method == meth].groupby(["clip_id", "member_seed"])[["del_auc", "ins_auc"]].mean()
                    j = mm.join(rnd, rsuffix="_r").dropna()
                    summary[fam][part][meth]["del_auc_minus_random"] = {
                        "mean": float((j.del_auc - j.del_auc_r).mean()), "ci95": boot_ci(j.del_auc - j.del_auc_r)}
                    summary[fam][part][meth]["ins_auc_minus_random"] = {
                        "mean": float((j.ins_auc - j.ins_auc_r).mean()), "ci95": boot_ci(j.ins_auc - j.ins_auc_r)}
        # test-set breakdown by confusion cell (deletion AUC, mean over members)
        conf = {}
        tdf = df[df.part == "test"].copy()
        tdf["cell"] = np.where(tdf.label == 1, np.where(tdf.pred == 1, "TP", "FN"), np.where(tdf.pred == 1, "FP", "TN"))
        for (fam, cell, meth), g in tdf.groupby(["family", "cell", "method"]):
            conf.setdefault(fam, {}).setdefault(cell, {})[meth] = {
                "del_auc": float(g.del_auc.mean()), "ins_auc": float(g.ins_auc.mean()), "n": int(g.clip_id.nunique())}
        planted = planted_check(dev)
        curves_mean = {k: {"fracs": FRACS.tolist(), "deletion": np.mean([c[0] for c in v], 0).tolist(),
                           "insertion": np.mean([c[1] for c in v], 0).tolist(), "n": len(v)} for k, v in curves.items()}
        df.to_parquet(OUT / "faithfulness_per_clip.parquet", index=False)
        out = {"label": "POST HOC / EXPLORATORY (after unblinding; Family 4)", "protocol": "rwf",
               "families": {f: {"run_id": C[f].members[0].run_id, "selected": C[f].selected} for f in a.families},
               "faithfulness": summary, "test_by_confusion_cell": conf, "seconds": round(time.time() - st, 1)}
        (OUT / "summary.json").write_text(json.dumps(out, indent=1))
        (OUT / "curves.json").write_text(json.dumps(curves_mean))
        (OUT / "adebayo.json").write_text(json.dumps(adebayo, indent=1))
        (OUT / "planted.json").write_text(json.dumps(planted, indent=1))
        (OUT / "examples.json").write_text(json.dumps(examples))
    except BaseException as e:
        if not a.no_ledger:
            ledger.append(ROOT / "ledger/ledger.jsonl", {
                "job_id": f"post-interpretability-{t0}", "kind": "post_interpretability",
                "status": "killed" if isinstance(e, KeyboardInterrupt) else "failed", "start": t0,
                "end": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "config": vars(a), "error": f"{type(e).__name__}: {str(e)[:500]}"})
        raise
    if not a.no_ledger:
        ledger.append(ROOT / "ledger/ledger.jsonl", {
            "job_id": f"post-interpretability-{t0}", "kind": "post_interpretability", "status": "ok", "start": t0,
            "end": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": vars(a),
            "outputs": {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(OUT.iterdir())},
            "result": {"seconds": round(time.time() - st, 1), "label": "post hoc / exploratory"}})
    print(json.dumps({"done": str(OUT.relative_to(ROOT)), "seconds": round(time.time() - st, 1)}))


if __name__ == "__main__":
    main()
