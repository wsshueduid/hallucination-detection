"""Train a balanced detector and a natural-frequency prior. Score first mentions."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .._probes import digest, load_head, save_head, split_indices, standardize_stats, training_cells
from .model import CFG, HaloProbe, inputs
from .sampler import balanced_draw


def update(pred, target, optimizer):
    optimizer.zero_grad()
    loss = F.binary_cross_entropy_with_logits(pred, target)
    loss.backward()
    optimizer.step()


def fit_one(train, x, seed):
    correct = 1 - train.hallucinated.to_numpy(np.int64)
    cells = training_cells(train.position.to_numpy(), correct, CFG["bin_width"])
    if not cells:
        raise ValueError("No training bin has both true and hallucinated names")
    support = np.concatenate([part for cell in cells for part in cell])
    labels = torch.as_tensor(correct, dtype=torch.float32, device=x.device)
    torch.manual_seed(seed)
    net = HaloProbe().to(x.device)
    net.mean, net.scale = standardize_stats(x[support])
    net.mean[-3:] = 0
    net.scale[-3:] = 1
    p = float(correct.mean())
    torch.nn.init.constant_(net.prior.bias, float(np.log(p / (1 - p))))
    options = dict(lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    opt = torch.optim.Adam(net.balanced.parameters(), **options)
    prior_opt = torch.optim.Adam(net.prior.parameters(), **options)
    rng = np.random.default_rng(seed)
    net.train()
    orders = []
    for _ in range(CFG["epochs"]):
        balanced = balanced_draw(cells, rng)
        natural = rng.permutation(np.arange(len(train)))
        orders.append(dict(balanced=digest(balanced), natural=digest(natural)))
        for ix in torch.as_tensor(balanced, device=x.device).split(CFG["batch_size"]):
            update(net.balanced_logits(x[ix]), labels[ix], opt)
        for ix in torch.as_tensor(natural, device=x.device).split(CFG["batch_size"]):
            update(net.prior_logits(x[ix]), labels[ix], prior_opt)
    return net, dict(
        cells=len(cells),
        support=len(support),
        balanced_per_epoch=len(balanced),
        natural_per_epoch=len(natural),
        orders=orders,
    )


@torch.inference_mode()
def predict(frame, features, out, device, seeds):
    matrix, _, te = split_indices(frame, features, "halo", (4099,), np.float32, fitting=False)
    x = inputs(frame, matrix, te)
    scores = []
    for seed in seeds:
        net = load_head(out, seed, HaloProbe(), device)
        risk = torch.cat([-net(chunk.to(device)).cpu() for chunk in x.split(1024)])
        scores.append(risk.numpy())
    result = np.column_stack(scores)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite HaloProbe predictions")
    return result


def run(frame, features, out, device, seeds):
    matrix, tr, _ = split_indices(frame, features, "halo", (4099,), np.float32, fitting=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    x = inputs(frame, matrix, tr).to(device)
    for seed in seeds:
        net, log = fit_one(frame.iloc[tr], x, seed)
        save_head(out, seed, net, log)
    return predict(frame, features, out, device, seeds)
