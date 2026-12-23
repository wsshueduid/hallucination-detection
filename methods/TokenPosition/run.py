def run(frame, features, out, device, seeds):
    """An object later in the caption receives a higher risk."""
    return frame.loc[frame.split.eq("test"), "position"].to_numpy(float)[:, None]
