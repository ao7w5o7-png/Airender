"""The species build_trees.py grows (docs/architecture.md §8.31): an English oak (Quercus robur) in three forms and a
hazel (Corylus avellana) shrub in two, from a seed each. numpy only (treegrow.py); build_trees.py makes them meshes.

grow(kind, form, seed, templates) returns a Plant: its tubes (treegrow.Tubes), its leaf cards (positions n x 6 x 3,
atlas coordinates, normals) and a summary.
"""

import math

import numpy as np

import treegrow as tg

UP = np.array([0.0, 0.0, 1.0])

# Oaks: a park oak grown in the open (broad crown on a short trunk), one grown among others (tall, narrow, its crown
# high) and a young one. Metres: height of the crown's foot, its half-width, its half-height; trunk radius at the foot.
OAKS = {
    "A": dict(crown_foot=3.2, crown_radius=6.2, crown_half_height=4.6, points=6500, trunk=0.36, lean=0.04,
              tropism=0.03, leaves=1.0),
    "B": dict(crown_foot=6.0, crown_radius=4.4, crown_half_height=4.8, points=5200, trunk=0.30, lean=0.03,
              tropism=0.07, leaves=1.0),
    "C": dict(crown_foot=1.8, crown_radius=3.4, crown_half_height=3.0, points=3200, trunk=0.15, lean=0.06,
              tropism=0.05, leaves=1.1),
}

# Hazels: a shrub's stems from one stool, arching out. Metres: height, half-width; stems.
HAZELS = {
    "A": dict(height=4.2, radius=2.3, stems=16, points=3400),
    "B": dict(height=3.1, radius=1.8, stems=11, points=2300),
}


class Plant:
    def __init__(self, tubes, cards, summary):
        self.tubes, self.cards, self.summary = tubes, cards, summary


def leaves_towards(rng, anchors, twig, outward, spread, up_bias):
    """Leaf directions round a twig: along it, out from the crown and to the sides, and their upper sides' targets
    (up, tilted at random)."""
    side = tg.random_perpendicular(rng, twig)
    d = tg.normalize(0.45 * twig + spread * side + 0.35 * outward + 0.12 * UP[None, :])
    tilt = rng.normal(0.0, 0.45, (len(anchors), 3))
    up = tg.normalize(up_bias * UP[None, :] + 0.35 * outward + tilt)
    return d, up


def grow_oak(form, seed, templates):
    p = OAKS[form]
    rng = np.random.default_rng(seed)
    centre = np.array([rng.normal(0.0, 0.3), rng.normal(0.0, 0.3), p["crown_foot"] + p["crown_half_height"]])
    radii = np.array([p["crown_radius"] * rng.uniform(0.9, 1.1), p["crown_radius"] * rng.uniform(0.9, 1.1),
                      p["crown_half_height"]])
    # The crown: a main ellipsoid and a few lobes round it (no oak's crown is a ball).
    lobes = rng.integers(3, 6)
    share = 0.45
    points = [tg.ellipsoid_points(rng, int(share * p["points"]), centre, radii, shell=0.3,
                                  flat_bottom=p["crown_foot"])]
    for k in range(lobes):
        a = 2.0 * math.pi * (k + rng.uniform(-0.3, 0.3)) / lobes
        offset = np.array([math.cos(a) * 0.7 * radii[0], math.sin(a) * 0.7 * radii[1],
                           rng.uniform(-0.3, 0.35) * radii[2]])
        lobe = radii * rng.uniform(0.45, 0.7)
        points.append(tg.ellipsoid_points(rng, int((1.0 - share) * p["points"] / lobes), centre + offset, lobe,
                                          shell=0.3, flat_bottom=p["crown_foot"]))
    points = np.concatenate(points)
    lean = np.array([rng.normal(0.0, p["lean"]), rng.normal(0.0, p["lean"]), 1.0])
    skeleton = tg.colonize(rng, points, [np.zeros(3)], [lean], step=0.25, influence=2.0, kill=0.4,
                           tropism=np.array([0.0, 0.0, p["tropism"]]), jitter=0.22,
                           leader=(p["crown_foot"] + 0.3 * p["crown_half_height"], 1.5))
    tg.smooth(skeleton, rounds=2, keep=2)
    exponent = tg.pipe_radii(skeleton, tip=0.004, base=p["trunk"])
    tubes = tg.branch_tubes(skeleton, extent_old=0.30, extent_young=0.20, young_below=0.07, min_radius=0.003,
                            rng=rng, flare=(0.7, 0.55, 5))  # buttresses: 0.7 m up, 55% wider, five lobes

    # Leaves: a cluster at every shoot's tip, and short spurs along the thin branches with a cluster each.
    children = skeleton.children()
    tips = np.array([i for i in range(len(skeleton.positions)) if not children[i]])
    tip_dirs = tg.normalize(skeleton.positions[tips] - skeleton.positions[skeleton.parents[tips]])
    spurs, spur_dirs, _ = tg.twig_points(skeleton, 0.02, rng, 0.07 / p["leaves"])
    side = tg.random_perpendicular(rng, spur_dirs)
    spur_len = rng.uniform(0.04, 0.12, len(spurs))
    spur_d = tg.normalize(0.5 * spur_dirs + side + 0.4 * UP[None, :])
    spur_ends = spurs + spur_len[:, None] * spur_d
    for start, end in zip(spurs, spur_ends):
        tg.tube(tubes, np.stack([start, end]), np.array([0.0025, 0.0015]), 3, 0.2, 1)
    clusters = np.concatenate([skeleton.positions[tips], spur_ends])
    cluster_dirs = np.concatenate([tip_dirs, spur_d])
    counts = np.concatenate([rng.integers(8, 15, len(tips)), rng.integers(6, 13, len(spurs))])
    anchors = np.repeat(clusters, counts, axis=0) + rng.normal(0.0, 0.01, (counts.sum(), 3))
    twig = np.repeat(cluster_dirs, counts, axis=0)
    outward = tg.normalize(anchors - centre[None, :])
    d, up = leaves_towards(rng, anchors, twig, outward, 1.0, 0.9)
    lengths = rng.uniform(1.0, 1.35, len(anchors))
    folds = np.radians(rng.uniform(8.0, 28.0, len(anchors)))
    cards = tg.leaf_cards(templates, anchors, d, up, lengths, folds, rng)
    summary = dict(nodes=len(skeleton.positions), tips=len(tips), leaves=int(counts.sum()), exponent=exponent,
                   height=float(np.max(skeleton.positions[:, 2])))
    return Plant(tubes, cards, summary)


def grow_hazel(form, seed, templates):
    p = HAZELS[form]
    rng = np.random.default_rng(seed)
    h, w = p["height"], p["radius"]
    # A dome over bare stems: no leaves in the lowest fifth (the shade under a shrub's own crown).
    centre = np.array([0.0, 0.0, 0.58 * h])
    points = tg.ellipsoid_points(rng, p["points"], centre, np.array([w, w * rng.uniform(0.85, 1.0), 0.44 * h]),
                                 shell=0.25, flat_bottom=0.22 * h)
    angles = rng.uniform(0.0, 2.0 * math.pi, p["stems"])
    feet = 0.18 * np.sqrt(rng.random(p["stems"]))[:, None] * np.stack([np.cos(angles), np.sin(angles),
                                                                        np.zeros_like(angles)], axis=1)
    tilt = rng.uniform(0.15, 0.45, p["stems"])
    heads = np.stack([tilt * np.cos(angles), tilt * np.sin(angles), np.ones_like(angles)], axis=1)
    skeleton = tg.colonize(rng, points, list(feet), list(heads), step=0.14, influence=1.0, kill=0.22,
                           tropism=np.array([0.0, 0.0, 0.10]), jitter=0.12)
    tg.smooth(skeleton, rounds=2, keep=1)
    exponent = tg.pipe_radii(skeleton, tip=0.0028, base=0.028)
    # HazelBark's extent (photos.json): its texture spans 0.12 m.
    tubes = tg.branch_tubes(skeleton, extent_old=0.12, extent_young=0.12, young_below=0.5, min_radius=0.0025,
                            rng=rng)
    # Leaves alternate along the young shoots, in two rows spread flat, and two or three at each tip.
    anchors, twig, _ = tg.twig_points(skeleton, 0.01, rng, 0.014)
    children = skeleton.children()
    tips = np.array([i for i in range(len(skeleton.positions)) if not children[i]])
    tip_dirs = tg.normalize(skeleton.positions[tips] - skeleton.positions[skeleton.parents[tips]])
    extra = rng.integers(2, 4, len(tips))
    anchors = np.concatenate([anchors, np.repeat(skeleton.positions[tips], extra, axis=0)])
    twig = np.concatenate([twig, np.repeat(tip_dirs, extra, axis=0)])
    flat = tg.normalize(np.cross(twig, UP[None, :]) + 1e-6)
    sign = np.where(rng.random(len(anchors)) < 0.5, -1.0, 1.0)[:, None]
    outward = tg.normalize(anchors - centre[None, :] * np.array([1.0, 1.0, 0.0]))
    d = tg.normalize(0.55 * twig + sign * flat + 0.2 * outward + rng.normal(0.0, 0.15, (len(anchors), 3)))
    up = tg.normalize(UP[None, :] + rng.normal(0.0, 0.3, (len(anchors), 3)))
    lengths = rng.uniform(0.9, 1.3, len(anchors))
    folds = np.radians(rng.uniform(4.0, 16.0, len(anchors)))
    cards = tg.leaf_cards(templates, anchors, d, up, lengths, folds, rng)
    summary = dict(nodes=len(skeleton.positions), tips=len(tips), leaves=len(anchors), exponent=exponent,
                   height=float(np.max(skeleton.positions[:, 2])))
    return Plant(tubes, cards, summary)


def grow(kind, form, seed, templates):
    return (grow_oak if kind == "oak" else grow_hazel)(form, seed, templates)
