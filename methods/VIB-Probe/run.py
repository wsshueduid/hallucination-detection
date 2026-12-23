"""VIB-Probe training and posterior-mean inference with one row per first mention."""

import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .._probes import configuration, digest, load_head, save_head, split_indices
from .model import DIM, VIBProbe

CFG = configuration(__file__)
BATCH = CFG["batch_size"]
EPOCHS = CFG["epochs"]
BETA_MAX = CFG["beta_max"]


def chunks(matrix, ids, device):
    """Keep test features on disk or CPU between calls to the trained probe."""
    for start in range(0, len(ids), BATCH):
        rows = ids[start : start + BATCH]
        block = np.ascontiguousarray(matrix[rows]).reshape(len(rows), DIM)
        if not np.isfinite(block).all():
            raise ValueError(f"Non-finite attention head input at batch offset {start}")
        yield start, torch.from_numpy(block).to(device)


def beta_for_step(step, steps):
    return BETA_MAX * step / (steps - 1)


def fit_one(x, labels, seed):
    torch.manual_seed(seed)
    net = VIBProbe().to(x.device)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=CFG["lr"],
        weight_decay=CFG["weight_decay"],
        fused=(x.device.type == "cuda"),
    )
    steps = EPOCHS * math.ceil(len(labels) / BATCH)
    net.train()
    step, history = 0, []
    for _ in range(EPOCHS):
        draw = rng.permutation(len(labels))
        order = torch.from_numpy(draw).to(x.device)
        sums = torch.zeros(3, device=x.device, dtype=torch.float64)
        start_beta = beta_for_step(step, steps)
        for ix in order.split(BATCH):
            beta = beta_for_step(step, steps)
            opt.zero_grad(set_to_none=True)
            risk, mu, logvar = net(x.index_select(0, ix))
            bce = F.binary_cross_entropy_with_logits(risk, labels[ix])
            kl = 0.5 * (mu.square() + logvar.expm1() - logvar).sum(dim=1).mean()
            loss = bce + beta * kl
            loss.backward()
            opt.step()
            sums += torch.stack((bce, kl, loss)).detach().double() * len(ix)
            step += 1
        bce, kl, loss = (sums / len(labels)).tolist()
        if not all(math.isfinite(x) for x in (bce, kl, loss)):
            raise FloatingPointError("Non-finite VIB-Probe training loss")
        history.append(
            dict(
                order=digest(draw),
                beta_start=start_beta,
                beta_end=beta,
                steps=step,
                bce=bce,
                kl=kl,
                loss=loss,
            )
        )
    opt.zero_grad(set_to_none=True)
    return net, dict(steps=steps, train=len(labels), history=history)


@torch.inference_mode()
def predict(frame, features, out, device, seeds):
    matrix, _, te = split_indices(frame, features, "vib", (32, 4096), np.float16, fitting=False)
    scores = np.empty((len(te), len(seeds)), np.float32)
    for j, seed in enumerate(seeds):
        net = load_head(out, seed, VIBProbe(), device)
        for start, block in chunks(matrix, te, device):
            risk, _, _ = net(block)
            scores[start : start + len(block), j] = risk.cpu().numpy()
        del net
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite VIB-Probe predictions")
    return scores


def run(frame, features, out, device, seeds):
    matrix, tr, _ = split_indices(frame, features, "vib", (32, 4096), np.float16, fitting=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    labels = torch.as_tensor(frame.hallucinated.iloc[tr].to_numpy(np.float32), device=device)
    x = torch.empty((len(tr), DIM), dtype=torch.float16, device=device)
    for start, block in chunks(matrix, tr, device):
        x[start : start + len(block)].copy_(block)
    for seed in seeds:
        net, log = fit_one(x, labels, seed)
        save_head(out, seed, net, log)
        del net
    del x
    return predict(frame, features, out, device, seeds)
