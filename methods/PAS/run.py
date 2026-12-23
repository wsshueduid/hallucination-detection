def extract(attentions, q, start):
    import torch

    prefix = attentions[0][0].index_select(1, q)[:, :, start:]
    return prefix.sum(-1, dtype=torch.float32).mean(0).cpu().numpy().astype(float)


def run(frame, features, out, device, seeds):
    return features["pas"][frame.split.eq("test").to_numpy(), None]
