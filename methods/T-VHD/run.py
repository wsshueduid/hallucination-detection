def extract(visual, text):
    diff = (visual.float() - text.float()).reshape(len(visual), 32, 32, 128)
    return diff.norm(dim=-1).topk(4, dim=-1).values.sum((1, 2)).cpu().numpy()


def run(frame, features, out, device, seeds):
    return -features["tvhd"][frame.split.eq("test").to_numpy(), None]
