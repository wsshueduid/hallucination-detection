def extract(attentions, q, left):
    import torch

    masses = []
    for a in attentions[5:19]:
        patches = a[0].index_select(1, q)[:, :, left : left + 576]
        masses.append(patches.sum(-1, dtype=torch.float32).mean(0).cpu())
    # Retain the FP32 layer mean used by the source table, then restore its sum.
    return 14 * torch.stack(masses).mean(0).numpy().astype(float)


def run(frame, features, out, device, seeds):
    return -features["svar"][frame.split.eq("test").to_numpy(), None]
