"""Within each 20-token bin, match smaller-class counts by sampling with replacement."""


def balanced_draw(cells, rng):
    rows = []
    for groups in cells:
        target = max(map(len, groups))
        for group in groups:
            rows.extend(group)
            rows.extend(rng.choice(group, size=target - len(group), replace=True))
    return rng.permutation(rows)
