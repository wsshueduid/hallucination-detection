import random
import numpy as np
from scipy.special import expit
from common.protocol import splits, write_json


def extract(context, previous, patches, prob, lm, tokens, lengths):
    import torch
    from torch.nn.functional import normalize

    ctx = (context[None] * previous).sum(-1)
    sim = (previous.float() @ patches.float().T + 1) / 2
    mass = prob.sum(1)
    weights = torch.where(mass[:, None] > 1e-8, prob / (mass[:, None] + 1e-8), 1 / 576)
    img = (sim * weights).sum(1)
    emb = normalize(lm.embed_tokens(tokens).float(), dim=-1)
    sims = (emb[lengths] @ emb.T + 1) / 2
    prefix = sims.masked_fill(
        torch.arange(len(emb), device=emb.device)[None] >= lengths[:, None], -torch.inf
    )
    high = prefix.topk(min(10, len(emb)), -1).values
    txt = high.masked_fill(~torch.isfinite(high), 0).sum(-1) / lengths.clip(1, 10)
    return torch.stack((ctx.float(), mass, img, txt), 1).cpu().numpy()


def run(frame, features, out, device, seeds):
    ids = random.Random(0).sample(splits()[0], 100)
    cal = frame.image_id.isin(ids).to_numpy()
    if not cal.any() or not frame.split[cal].eq("train").all():
        raise ValueError("Invalid calibration images")
    ctx, mass, image, prefix = features["viser"].T
    raw = float(mass.astype(np.float32)[cal].mean() + 1e-8)
    tau = round(raw, 1)
    if tau <= 0:
        tau = 1.0
    write_json(out / "calibration.json", dict(ids=ids, mentions=int(cal.sum()), mean=raw, tau=tau))
    score = 0.4 * ctx * expit(mass / (tau + 1e-10)) + 0.6 * image / (image + prefix + 1e-8)
    return -score[frame.split.eq("test").to_numpy(), None].astype(np.float32)
