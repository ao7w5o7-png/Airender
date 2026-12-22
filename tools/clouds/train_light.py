"""Fit the camera march's sun, upper sky and lower sky response with NumPy."""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

from capture_light import CONFIGS, CUMULUS, OUT, sample_path


# Local and endpoint beam / reflection pairs, coarse RGB, filtered probe,
# base density, sun height, eroded density and scaled optical thickness.
def features(data):
    x = np.ascontiguousarray(data[:, [0, 2, 6, 8, 10, 11, 12, 7, 5, 14, 4, 17]])
    x[:, 11] *= 0.16
    return x


def targets(data):
    # Predict the residual over half the diffuse return in the coarse cache.
    return np.column_stack((np.sqrt(data[:, 15] + 0.01), 4.0 * (data[:, 16] - 0.5 * data[:, 12])))


def forward(x, params):
    w, b, v, c, u, d = params
    a = np.maximum(x @ w + b, 0)
    h = np.maximum(a * a @ v + c, 0)
    return a, h, h * h @ u + d


def update_trunk(params, momentum, energy, mask, batch, a, h, err, step, rate):
    """Backpropagate either loss through the same pruned squared-ReLU layers."""
    dh = (err @ params[4].T) * (2 * h)
    da = (dh @ params[2].T) * (2 * a)
    gradients = (batch.T @ da, da.sum(0), (a * a).T @ dh, dh.sum(0), (h * h).T @ err, err.sum(0))
    rate = rate * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
    for p, m, v, g in zip(params, momentum, energy, gradients):
        m *= 0.9
        m += 0.1 * g
        v *= 0.999
        v += 0.001 * g * g
        p -= rate * m / (np.sqrt(v) + 1e-7)
    for weights, keep in zip(params[::2], mask):
        weights *= keep


def train(data, maritime_start, iterations=12000):
    rng = np.random.default_rng(585)
    x, y = features(data), targets(data)
    mean, scale = x.mean(0), np.maximum(x.std(0), 0.1)
    x = (x - mean) / scale
    params = []
    for n, m in [(x.shape[1], 4), (4, 3), (3, 2)]:
        params.extend([rng.normal(0, 0.30 / np.sqrt(n), (n, m)).astype("f"),
                       np.full(m, 0.45, "f")])
    momentum = [np.zeros_like(p) for p in params]
    energy = [np.zeros_like(p) for p in params]
    weight = (0.5 + data[:, 6]) * (1 + 0.45 * (1 - data[:, 4]))
    mask = [np.ones_like(w, dtype=bool) for w in params[::2]]
    for i in range(1, iterations + 1):
        # Rank normalized inputs before folding their scale into the weights.
        # Keep the largest 22 of 48 connections for the second half of training.
        if i == iterations // 2 + 1:
            strongest = np.argsort(-np.abs(params[0]).ravel(), kind="stable")[:22]
            mask[0].fill(False)
            mask[0].flat[strongest] = True
        # Let the first layer settle before pruning the second. Keep both
        # output channels fully connected for the radiance fit.
        if i == iterations * 3 // 4 + 1:
            strongest = np.argsort(-np.abs(params[2]).ravel(), kind="stable")[:7]
            mask[1].fill(False)
            mask[1].flat[strongest] = True
        # Reserve part of each batch for the less frequent maritime profile.
        ids = np.concatenate((rng.integers(len(x), size=512),
                              rng.integers(maritime_start, len(x), size=128)))
        batch = x[ids]
        a, h, out = forward(batch, params)
        err = out - y[ids]
        # Prioritize the visible fringe and bound the influence of outliers.
        err[:, 0] *= weight[ids]
        err /= np.sqrt(0.056**2 + err * err)
        rate = 0.0002 + 0.004 * (1 - i / iterations)
        update_trunk(params, momentum, energy, mask, batch, a, h, err, i, rate)
    # Fold the input normalization into the first affine layer.
    params[0] /= scale[:, None]
    params[1] -= mean @ params[0]
    return params


def check(data, params):
    result = forward(features(data), params)[-1]
    mass = np.clip(np.maximum(result[:, 0], 0)**2 - 0.01, 0, 1)
    wide = np.clip(result[:, 1] * 0.25 + 0.5 * data[:, 12], 0, 1)
    end = depth(data[:, 6])
    ref = end + data[:, 15] * data[:, 17]
    pred = end + mass * data[:, 17]
    def score(tau, bounce):
        return np.array([np.abs(np.exp(-k * tau) - np.exp(-k * ref)).mean()
                         for k in (1, 0.32, 0.094)] + [np.abs(bounce - data[:, 16]).mean()])
    cached, learned = score(depth(data[:, 0]), data[:, 12]), score(pred, wide)
    print("Held out MAE for beam, first and second scatter, diffuse return")
    print("cache", cached, "network", learned)
    if not np.all(learned < cached):
        raise RuntimeError("No improvement over the cache on held-out samples")


# Fit four transmission terms from two exponentials. The shader squares
# the first decay once and the second twice. Keep the eight-step targets
# and the original rim attenuation in samples() independent of this basis.
RATES = np.array([1, 0.5, 0.18, 0.045], dtype="f")


def depth(beam):
    return (1 / np.maximum(beam, 0.04) - 1) / 0.24


def samples(data, rng, angle=None, fade=None):
    # Stratify the sun cone separately. The renderer supplies both actual
    # phase functions, including the exact diffraction peak when requested.
    count = len(data)
    mu = rng.uniform(-1, 1, count).astype("f")
    mu[::3] = 1 - 0.08 * mu[::3] ** 2
    if angle is not None:
        mu.fill(angle)
    far = np.clip(rng.uniform(-2, 1.25, count), 0, 1).astype("f")
    if fade is not None:
        far.fill(fade)

    def hg(g):
        return (1 - g*g) / (4 * np.pi * (1 + g*g - 2*g*mu)**1.5)

    # Delta-M phase for the scene's 20 micrometre droplets.
    g = np.exp(-2.20679 / 23.91029 - 0.428934)
    alpha = np.exp(3.62489 - 8.29288 / 25.52825)
    phase = hg(g) * (1 + alpha * mu**2) / (1 + alpha * (1 + 2*g*g) / 3)
    root = np.sqrt(data[:, 4])
    f = np.clip((0.2 - mu) / 1.05, 0, 1)
    frontal = f*f*(3 - 2*f)
    sky = data[:, 1]
    relief = (0.89 + 0.14*sky) * (1-frontal) + (0.40 + 0.53*sky) * frontal
    end = depth(data[:, 6]) * (1-far) + depth(data[:, 0]) * far
    scale = data[:, 17] * (1-far)
    # Keep the teacher independent of the learned projection.
    t = end + scale * data[:, 15]
    wide = data[:, 16] * (1-far) + data[:, 12] * far
    rim = hg(0.48) * root
    body = 0.17 + 0.44*root
    multi = ((0.41 + 0.10*mu)*np.exp(-0.32*t) +
             (0.22 + 0.02*mu)*np.exp(-0.094*t) + 0.068*np.exp(-0.034*t)) * body
    indirect = 0.04*data[:, 2] + 0.15*data[:, 12] + 0.168*wide
    sun = phase*np.exp(-t) + 0.62*rim*np.exp(-0.55*t) + relief*(multi + indirect)
    return np.column_stack((end, scale, far, mu, phase, rim, body, relief, sun)).astype("f")


def ambient_inputs(data):
    z, sky = data[:, 9], data[:, 1]
    below = 0.75*data[:, 3] + 0.25*data[:, 13]
    common = (np.ones_like(z), z)
    return (np.column_stack((*common, sky, z*sky)), np.column_stack((*common, below, z*below)),
            0.115 + 0.11*z + (0.22 + 0.25*z)*sky, (0.15 + 0.15*below)*(1 - 0.56*z))


def fit_heads(data, s):
    # Fit three sparse readouts. No sun leaks into the two ambient terms.
    top, bottom, up, down = ambient_inputs(data)
    end, scale, far, mu, phase, rim, body, relief, sun = s.T
    t = end + scale * data[:, 15]
    wide = data[:, 16] * (1-far) + data[:, 12] * far
    activation = np.exp(-t[:, None] * RATES)
    diffuse = activation * (relief * body)[:, None]
    direct = np.column_stack((phase * activation[:, 0], rim * activation[:, 1],
                              diffuse, diffuse * mu[:, None], relief * data[:, 2],
                              relief * data[:, 12], relief * wide))

    def fit(x, y):
        return np.linalg.lstsq(x.astype("d"), y, rcond=None)[0].astype("f")

    return fit(direct, sun), fit(top, up), fit(bottom, down)


def predict(data, s, raw, head):
    end, scale, far, mu, phase, rim, body, relief, _ = s.T
    mass = np.clip(np.maximum(raw[:, 0], 0)**2 - 0.01, 0, 1)
    diffuse = np.clip(raw[:, 1]*0.25 + data[:, 12]*0.5, 0, 1)
    wide = diffuse*(1-far) + data[:, 12]*far
    trans = np.exp(-(end + scale*mass)[:, None]*RATES)
    weights = (body*relief)[:, None] * (head[2:6] + head[6:10]*mu[:, None])
    weights[:, 0] += head[0]*phase
    weights[:, 1] += head[1]*rim
    terms = trans * weights
    direct = terms.sum(1) + relief * (head[10]*data[:, 2] + head[11]*data[:, 12] + head[12]*wide)
    # Differentiate the complete sun response with respect to the two latent values.
    dm = -2*raw[:, 0]*scale*(terms @ RATES) * ((mass > 0) & (mass < 1))
    dw = 0.25*relief*head[12]*(1-far) * ((diffuse > 0) & (diffuse < 1))
    return np.maximum(direct, 0), np.column_stack((dm, dw))


def tune(data, params, head, maritime_start, iterations=6400):
    # Continue from the sparse local fit with a robust relative radiance loss.
    # A small auxiliary loss keeps the latent path physical even in deep shadow.
    rng = np.random.default_rng(765)
    x, y = features(data), targets(data)
    mask = [w != 0 for w in params[::2]]
    momentum = [np.zeros_like(p) for p in params]
    energy = [np.zeros_like(p) for p in params]
    for i in range(1, iterations + 1):
        if i % 250 == 1:
            obs = samples(data, rng)
        ids = np.concatenate((rng.integers(len(data), size=512),
                              rng.integers(maritime_start, len(data), size=128)))
        batch, s = x[ids], obs[ids]
        a, h, out = forward(batch, params)
        sun, grad = predict(data[ids], s, out, head)
        delta = sun - s[:, -1]
        # Give the bright silver lining enough weight alongside the darker body.
        scale = 0.2 + 0.12 * s[:, -1]
        err = grad * (delta / (scale * np.hypot(delta, 0.04*scale)))[:, None]
        err += 0.08 * np.tanh((out - y[ids]) * 20)
        rate = 0.00002 + 0.00055 * (1 - i / iterations)
        update_trunk(params, momentum, energy, mask, batch, a, h, err, i, rate)


def validate(data, params, heads):
    rng = np.random.default_rng(372)
    raw = forward(features(data), params)[-1]
    top, bottom, up, down = ambient_inputs(data)
    ambient_error = max(abs(top @ heads[1] - up).max(), abs(bottom @ heads[2] - down).max())
    print("Ambient max error", ambient_error)
    if not ambient_error < 1e-5:
        raise RuntimeError("Ambient fit failed")
    for label, angle, fade in [("local", None, 0), ("rim", 0.9998, 0), ("front", -0.95, 0),
                               ("transition", None, 0.5), ("far", None, 1)]:
        s = samples(data, rng, angle, fade)
        out = predict(data, s, raw, heads[0])[0]
        error = abs(out - s[:, -1])
        ratio = error.mean() / s[:, -1].mean()
        print(label, "sun MAE %.6f relative %.3f%% p99 %.5f" % (error.mean(), 100*ratio, np.quantile(error, .99)))
        # At the distant endpoint only the fitted readout differs. Elsewhere
        # require a reduction in MAE over the same readout using just the cache.
        cached = s.copy()
        cached[:, 0] = depth(data[:, 0])
        cached[:, 1:3] = (0, 1)
        baseline = abs(predict(data, cached, raw, heads[0])[0] - s[:, -1]).mean()
        if not (ratio < 0.012 if fade == 1 else error.mean() < 0.7 * baseline):
            raise RuntimeError("Held-out sun fit failed")


def emit(params):
    lines = [
        "// Generated by tools/clouds/train_light.py. Do not edit the weights by hand.",
        "// Predict mean local density and diffuse return per tap, both in [0, 1].",
        "float2 PredictCloudLight(float4 beam, float4 coarse, float4 context)",
        "{",
    ]
    inputs = ["beam", "coarse", "context"]
    for i, name in enumerate(["a", "b", "prediction"]):
        w, bias = params[i * 2:i * 2 + 2]
        count = len(bias)
        lines.append(f"    float{count} {name} = float{count}(")
        for j, offset in enumerate(bias):
            # Omit the pruned weights from the shader itself.
            for k, inp in enumerate(inputs):
                row = w[4*k:4*k+4, j]
                live = np.flatnonzero(row)
                if not live.size:
                    continue
                channels = "".join("xyzw"[n] for n in live)
                values = ", ".join(f"{row[n]:.8e}f" for n in live)
                if live.size == 1:
                    lines.append(f"        {inp}.{channels} * {values} +")
                else:
                    lines.append(f"        dot({inp}.{channels}, float{live.size}({values})) +")
            lines.append(f"        {offset:.8e}f" + ("," if j + 1 < count else ");"))
        if i != 2:
            lines.append(f"    {name} = max({name}, 0.0f);")
            lines.append(f"    {name} *= {name};")
        inputs = [name]
    lines += ["    float root = max(prediction.x, 0.0f);",
              "    return saturate(float2(root * root - 0.01f, prediction.y * 0.25f + coarse.b * 0.5f));",
              "}", ""]
    return "\n".join(lines)


def emit_heads(heads):
    sun, sky, ground = heads
    if RATES[0] != 2 * RATES[1] or RATES[2] != 4 * RATES[3]:
        raise ValueError("The shader reconstructs rates 0 and 2 by squaring")

    def scalar(x):
        return f"{x:.8e}f"

    def vector(x):
        return "float4(" + ", ".join(map(scalar, x)) + ")"

    return f"""
// Evaluate the view-dependent part of the fitted readout once per ray.
struct CloudScatterBasis
{{
    float4 angular;
    float2 relief;
    float2 peaks;
}};

CloudScatterBasis CloudInscatterBasis(float mu, float phase, float rimPhase)
{{
    CloudScatterBasis basis;
    basis.angular = {vector(sun[2:6])}
                  + {vector(sun[6:10])} * mu;
    basis.relief = lerp(float2(0.89f, 0.14f), float2(0.40f, 0.53f), smoothstep(-0.2f, 0.85f, -mu));
    basis.peaks = float2({scalar(sun[0])} * phase, {scalar(sun[1])} * rimPhase);
    return basis;
}}

// Fit incident radiance per unit of sun, upper sky and lower sky.
float3 PredictCloudInscatter(float4 a, float4 n, float3 path, float4 context, float altitude,
                             CloudScatterBasis basis, float farLight, bool hasSun)
{{
    float below = lerp(a.a, n.a, 0.25f);
    float upper = dot(float4(1.0f, altitude, a.g, a.g * altitude), {vector(sky)});
    float lower = dot(float4(1.0f, altitude, below, below * altitude), {vector(ground)});
    float direct = 0.0f;
    if (hasSun)
    {{
        float tau = (rcp(max(a.r, 0.04f)) - 1.0f) / 0.24f;
        float wide = n.b;
        if (farLight < 1.0f)
        {{
            float2 latent = PredictCloudLight(float4(a.rb, path.rb), float4(n.rgb, path.g),
                                              float4(context.xyz, context.w * 0.16f));
            float farDepth = (rcp(max(path.r, 0.04f)) - 1.0f) / 0.24f;
            tau = lerp(farDepth + latent.x * context.w, tau, farLight);
            wide = lerp(latent.y, wide, farLight);
        }}
        float root = sqrt(context.z);
        float relief = basis.relief.x + basis.relief.y * a.g;
        float2 decay = exp2(tau * float2({scalar(-RATES[1] / np.log(2))}, {scalar(-RATES[3] / np.log(2))}));
        float twice = decay.y * decay.y;
        float4 transport = float4(decay.x * decay.x, decay.x, twice * twice, decay.y);
        float diffuse = dot(transport, basis.angular) * (0.17f + 0.44f * root);
        diffuse += dot(float3(a.b, n.b, wide), float3({", ".join(map(scalar, sun[10:]))}));
        direct = basis.peaks.x * transport.x + basis.peaks.y * root * transport.y + relief * diffuse;
    }}
    return max(float3(direct, upper, lower), 0.0f);
}}
"""


if __name__ == "__main__":
    sets = [np.load(sample_path(i)) for i in range(len(CONFIGS))]
    split = len(CUMULUS)
    training = np.concatenate(sets[:split - 1] + sets[split:-1])
    maritime_start = sum(map(len, sets[:split - 1]))
    print("Training", len(training), "held out", len(sets[split - 1]), len(sets[-1]))
    model = train(training, maritime_start)
    heads = fit_heads(training, samples(training, np.random.default_rng(779)))
    print("Sun coefficients", heads[0])
    tune(training, model, heads[0], maritime_start)
    counts = [np.count_nonzero(weights) for weights in model[::2]]
    print("Local network MACs", counts, "total", sum(counts))
    if sum(counts) > 35:
        raise RuntimeError("Local network exceeded its MAC budget")
    for held_out in (sets[split - 1], sets[-1]):
        check(held_out, model)
        validate(held_out, model, heads)
    (OUT / "CloudLocalLight.hlsli").write_text(emit(model) + emit_heads(heads), encoding="utf-8")
