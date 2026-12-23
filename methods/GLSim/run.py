import numpy as np


def extract(context, previous, final, patches, prob):
    import torch

    global_score = (context[None] * final).sum(-1)
    ix = np.argsort(prob.cpu().numpy(), axis=1)[:, -32:].copy()
    top = patches[torch.as_tensor(ix, device=previous.device)]
    local = torch.einsum("nd,nkd->nk", previous, top).mean(-1)
    return torch.stack([global_score, local], 1).float().cpu().numpy()


def run(frame, features, out, device, seeds):
    g, l = features["glsim"][frame.split.eq("test").to_numpy()].T
    return -(0.6 * g + 0.4 * l)[:, None]
