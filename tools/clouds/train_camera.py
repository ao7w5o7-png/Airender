"""Fit the segment model on paired camera rays from capture_light.py --camera."""
from train_segment import CONFIGS, CUMULUS, TRAINING_DIR, emit, features
import numpy as np

OUT = TRAINING_DIR / "rays"
HELD = (len(CUMULUS) - 1, len(CONFIGS) - 1)


def load(index):
    with np.load(OUT / f"camera-{index}.npz") as f:
        pairs = f["rays"].astype("f")
    # Classify silhouettes on the projected grid, including clear neighbours.
    # Column 11 stores opacity, to retain small contributions through FP16.
    opacity = 1 - (1 - pairs[..., 11]).prod(-1).mean(-1)
    border = np.pad(opacity, 1, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(border, (3, 3))
    edge = np.ptp(windows, axis=(-2, -1)) > 0.35
    thin = (opacity > 0.005) & (opacity < 0.48)
    keep = pairs[..., 0, 17].max(-1) > 0.99
    return pairs[keep], edge[keep], thin[keep]


def composite(tr, emission):
    after = tr.cumprod(-1)
    before = np.ones_like(after)
    before[..., 1:] = after[..., :-1]
    value = before * emission
    return after[..., -1], value.sum(-1), before, value


def transport(d, z):
    length = d[..., 4]
    u = np.clip((length - 2.2) / 0.5, 0, 1)
    trust = np.minimum(length, 1) * (1 - u * u * (3 - 2 * u))
    tau = d[..., 9]
    tr = np.exp(-tau * (1 + trust * z[..., 0].clip(-0.65, 0.80)))
    source = d[..., 10] * (1 + trust * z[..., 1].clip(-0.28, 0.28))
    return tr, source, trust


def inputs(data):
    x = features(data.reshape(-1, 18))
    x[:, 3] = np.minimum(x[:, 3], 2.7)
    x[:, 6] = np.minimum(x[:, 6], 1.75)
    return x


def gradient(d, z):
    tr, source, trust = transport(d, z)
    alpha = 1 - tr
    t, light, before, contribution = composite(tr, alpha * source)
    ref_t, ref_light, _, _ = composite(1 - d[..., 11], d[..., 12])
    # Both phases should converge to one result. A truncated prefix cannot
    # supervise the other phase, which may have ended at another distance.
    complete = (d[..., -1, 17].max(-1, keepdims=True) < 0.5)
    dt = t - ref_t + complete * (0.55 * (t - t[:, ::-1]) + 0.5 * (ref_t - ref_t[:, ::-1]))
    dl = light - ref_light + complete * (0.55 * (light - light[:, ::-1]) +
                                          0.5 * (ref_light - ref_light[:, ::-1]))
    dl /= (0.15 + np.maximum(ref_light, light))**2
    # Changing each optical depth attenuates the entire suffix, including
    # bright clouds seen through a thin foreground.
    behind = light[..., None] - contribution.cumsum(-1)
    gt = dl[..., None] * (before * tr * source - behind) - (dt * t)[..., None]
    gs = dl[..., None] * before * alpha * d[..., 10]
    # Retain local supervision behind the first visible layer. Increase the
    # weight of small opacity errors in thin, directly visible intervals.
    w = 0.16 * (0.1 + d[..., 13]) / (0.08 + d[..., 9])
    error = (alpha * source - d[..., 12]) / (0.14 + d[..., 10])**2
    gt += w * tr * (alpha - d[..., 11] + error * source)
    gs += w * error * alpha * d[..., 10]
    dz = np.stack((gt * d[..., 9], gs), axis=-1) * trust[..., None]
    dz[..., 0] *= (z[..., 0] > -0.65) & (z[..., 0] < 0.80)
    dz[..., 1] *= np.abs(z[..., 1]) < 0.28
    return (dz + 0.0006 * z * d[..., 17:18]).reshape(-1, 2)


def fit(data, edge, thin, steps=4200):
    rng = np.random.default_rng(751)
    weights = 1 + 2 * edge + 5 * thin
    batches = rng.choice(len(data), (steps, 48), p=weights / weights.sum())
    sample = inputs(data[::7])
    sample = sample[sample[:, 0] > 0]
    mean, scale = sample.mean(0), np.maximum(sample.std(0), 0.08)
    params = [rng.normal(0, 0.075, (8, 4)).astype("f"), np.full(4, 0.4, "f"),
              rng.normal(0, 0.035, (4, 2)).astype("f"), np.zeros(2, "f")]
    w, b, u, c = params
    mom = [np.zeros_like(p) for p in params]
    var = [np.zeros_like(p) for p in params]
    for i, idx in enumerate(batches, 1):
        d = data[idx]
        x = (inputs(d) - mean) / scale
        h = np.maximum(0, x @ w + b)
        z = (h * h) @ u + c
        dz = gradient(d, z.reshape(*d.shape[:-1], 2))
        dh = (dz @ u.T) * (2 * h)
        grads = [x.T @ dh, dh.sum(0), (h * h).T @ dz, dz.sum(0)]
        rate = (0.00006 + 0.002 * (1 - i / steps)) * np.sqrt(1 - 0.999**i) / (1 - 0.9**i)
        for p, m, v, g in zip(params, mom, var, grads):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            p -= rate * m / (np.sqrt(v) + 1e-7)
    w /= scale[:, None]
    b -= mean @ w
    return params


def validate(d, edge, thin, params):
    w, b, u, c = params
    z = (np.maximum(0, inputs(d) @ w + b)**2 @ u + c).reshape(*d.shape[:-1], 2)
    rt, rl, _, _ = composite(1 - d[..., 11], d[..., 12])

    def errors(y):
        tr, source, _ = transport(d, y)
        t, light, _, _ = composite(tr, (1 - tr) * source)
        return np.column_stack((abs(t - rt).mean(-1), abs(light - rl).mean(-1),
                                abs(t[:, 0] - t[:, 1]), abs(light[:, 0] - light[:, 1])))

    base, fit = errors(0 * z), errors(z)
    for label, mask in (("all", np.ones(len(d), bool)), ("edge", edge), ("thin", thin)):
        if mask.any():
            print(label, mask.sum(), base[mask].mean(0), "->", fit[mask].mean(0))
    return base.sum(0), fit.sum(0)


if __name__ == "__main__":
    training = [load(i) for i in range(len(CONFIGS)) if i not in HELD]
    data, edge, thin = map(np.concatenate, zip(*training))
    print("Training pairs, edge, thin", len(data), edge.sum(), thin.sum(), flush=True)
    params = fit(data, edge, thin)
    print("Ray MAE and phase differences (transmission, radiance)")
    # Shrink corrections for unseen lighting. The single source sample is
    # correlated with its own transmission error, especially at bright rims.
    # Fold both factors into the output layer so inference costs no extra MACs.
    for p in params[-2:]:
        p *= np.array([0.50, 0.20], dtype="f")
    for i in HELD:
        baseline, learned = validate(*load(i), params)
        if not np.all(learned < baseline):
            raise RuntimeError(f"Held-out camera error did not improve for profile {i}")
    (OUT / "CloudSegmentWeights.hlsli").write_text(emit(params, camera=True), encoding="utf-8")
