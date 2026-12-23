"""All returned LLaVA states, including embedding and normalized final state."""

import numpy as np


def extract(net, tokenizer, hs, left, words):
    import torch

    # Reproduce the LLaVA table exactly, including retokenization of lexical forms.
    ids = [tokenizer.encode(w)[1:] for w in words]
    if not all(ids):
        raise ValueError("Unexpected empty IC candidate after removing the BOS")
    wanted, inv = np.unique(np.concatenate(ids), return_inverse=True)
    if len(hs) != 33:
        raise ValueError("Expected 33 LLaVA hidden states")
    tok = torch.as_tensor(wanted, device=hs[0].device)
    maxima = []
    for i in range(0, len(hs), 4):
        hidden = torch.cat([x[0, left : left + 576] for x in hs[i : i + 4]])
        lp = net.lm_head(hidden).float().log_softmax(-1)
        cutoff = lp.topk(50, dim=-1).values[:, -1:]
        top = lp.masked_fill(lp < cutoff, -torch.inf).softmax(-1)
        maxima.append(top.index_select(1, tok).amax(0))
        del top, lp, hidden
    vals = torch.stack(maxima).amax(0).cpu().numpy()[inv]
    return np.maximum.reduceat(vals, np.cumsum([0] + [len(x) for x in ids[:-1]]))


def run(frame, features, out, device, seeds):
    return -features["ic"][frame.split.eq("test").to_numpy(), None]
