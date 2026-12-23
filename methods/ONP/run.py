"""ONP training and evaluation. Positive risk means more likely hallucinated."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .._probes import digest, load_head, save_head, split_indices, training_cells
from .model import CFG, ONP, inputs
from .pca import fit_projection, project


def fit_one(x, d, correct, support, seed):
    torch.manual_seed(seed)
    net = ONP().to(x.device)
    net.calibrate(x, d, support)
    y = torch.as_tensor(correct, device=x.device, dtype=torch.float32)
    opt = torch.optim.Adam(
        [*net.balanced.parameters(), net.add], lr=CFG["lr"], weight_decay=CFG["weight_decay"]
    )
    rng = np.random.default_rng(seed)
    steps, orders = 0, []
    net.train()
    for _ in range(CFG["epochs"]):
        draw = rng.permutation(np.arange(len(y)))
        orders.append(digest(draw))
        for ix in torch.as_tensor(draw, device=x.device).split(CFG["batch_size"]):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(net(x[ix], d[ix]), y[ix])
            loss.backward()
            opt.step()
            steps += 1
    return net, dict(
        steps=steps,
        orders=orders,
        final_batch_loss=loss.item(),
        effective_parameters=130 * CFG["hidden_dim"] + 1,
        train=len(y),
    )


@torch.inference_mode()
def _scores(z, out, device, seeds):
    x, d = inputs(z, device)
    scores = []
    for seed in seeds:
        model = load_head(out, seed, ONP(), device)
        scores.append(-model(x, d).double().cpu().numpy())
    result = np.column_stack(scores)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite ONP predictions")
    return result


def predict(frame, features, out, device, seeds):
    """Apply trained PCA and probes. Does not require any labels or training examples."""
    raw, _, test = split_indices(frame, features, "onp", (4096,), np.float32, fitting=False)
    return _scores(project(raw[test], Path(out) / "pca.npz"), out, device, seeds)


def run(frame, features, out, device, seeds):
    raw, train, test = split_indices(frame, features, "onp", (4096,), np.float32, fitting=True)
    out = Path(out)
    if out.resolve() == Path(__file__).resolve().with_name("reference"):
        raise ValueError("Keep original reference checkpoints separate from training outputs")
    out.mkdir(parents=True, exist_ok=True)
    fit_projection(raw[train], out / "pca.npz")
    z = project(raw, out / "pca.npz")
    x, d = inputs(z[train], device)
    tr = frame.iloc[train]
    correct = 1 - tr.hallucinated.to_numpy(dtype=np.int64)
    # Retain the original reduction order for standardization. Every training
    # sample participates exactly once, even in a single-class bin on new data.
    cells = training_cells(tr.position.to_numpy(), correct)
    ordered = [group for cell in cells for group in cell]
    support = np.concatenate(ordered) if ordered else np.array([], dtype=np.int64)
    if len(support) != len(train):
        support = np.append(support, np.setdiff1d(np.arange(len(train)), support))
    for seed in seeds:
        model, log = fit_one(x, d, correct, support, seed)
        save_head(out, seed, model, log)
    return _scores(z[test], out, device, seeds)
