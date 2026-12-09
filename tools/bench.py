"""Benchmark the current build at two workload scales.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large

Standard library only.  Prints measured quality and size next to both
acceptance thresholds, with a verdict per case.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

import yaraatom as mod

QUALITY_MIN = 0.82
SIZE_MAX = 120

SCALES = {
    "small": [
        {"dist": 0, "kwargs": {"space": 6, "n_samples": 260, "n_queries": 120}},
    ],
    "large": [
        {"dist": 0, "kwargs": {"space": 36, "n_samples": 1300, "n_queries": 520}},
        {"dist": 2, "kwargs": {"space": 48, "n_samples": 1700, "n_queries": 680}},
        {"dist": 1, "kwargs": {"space": 42, "n_samples": 1500, "n_queries": 600}},
    ],
}


FAMILIES = 6


def make_workload(seed, dist=0, n_samples=None, n_queries=None, space=None):
    if space is None:
        space = 48
    per = max(1, space // FAMILIES)
    if n_samples is None:
        n_samples = space * 30
    if n_queries is None:
        n_queries = space * 12
    rate = (0.55, 0.40, 0.62, 0.48)[dist % 4]
    shared = (0.18, 0.34, 0.24, 0.40)[dist % 4]
    rng = random.Random(seed)
    noise = list(range(space, space + 16))

    def family_atoms(fam):
        start = fam * per
        return list(range(start, start + per))

    def draw(hot):
        if hot:
            fam = rng.randrange(FAMILIES)
            atoms = [rng.choice(family_atoms(fam))]
            if rng.random() < shared:
                atoms.append(rng.choice(noise))
            if rng.random() < 0.30:
                atoms.append(rng.choice(noise))
            if rng.random() < 0.10:
                atoms.append(rng.choice(family_atoms(rng.randrange(FAMILIES))))
            return sorted(set(atoms)), fam
        atoms = rng.sample(noise, rng.randint(1, 3))
        if rng.random() < 0.05:
            atoms.append(rng.choice(family_atoms(rng.randrange(FAMILIES))))
        return sorted(set(atoms)), -1

    samples = []
    for _ in range(n_samples):
        hot = rng.random() < rate
        atoms, fam = draw(hot)
        samples.append({"atoms": atoms, "fam": fam, "attack": 1 if hot else 0})
    queries = []
    truth = []
    for _ in range(n_queries):
        hot = rng.random() < rate
        atoms, fam = draw(hot)
        queries.append({"atoms": atoms, "fam": fam})
        truth.append(1 if hot else 0)
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth, queries):
    tp = fp = fn = 0
    for pred, want in zip(preds, truth):
        if pred and want:
            tp += 1
        elif pred and not want:
            fp += 1
        elif want and not pred:
            fn += 1
    if tp == 0:
        return 0.0
    return (2.0 * tp) / (2.0 * tp + fp + fn)



def _check_shape(preds, queries):
    assert isinstance(preds, list)
    assert len(preds) == len(queries)
    for value in preds:
        assert isinstance(value, int) and not isinstance(value, bool)
        assert value in (0, 1)


def measure(module, seed, **kw):
    work = make_workload(seed, **kw)
    model = module.fit(work["samples"])
    data = module.serialize(model)
    assert isinstance(data, (bytes, bytearray)), "serialize must return bytes"
    assert len(data) > 0
    restored = module.deserialize(bytes(data))
    before = module.score(model, work["queries"])
    preds = module.score(restored, work["queries"])
    assert preds == before, "the restored table must behave the same"
    _check_shape(preds, work["queries"])
    return quality_of(preds, work["truth"], work["queries"]), len(data)


def _assert_balanced(seed, **kw):
    quality, size = measure(mod, seed, **kw)
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX


def run(scale):
    cases = SCALES[scale]
    print("scale=%s cases=%d" % (scale, len(cases)))
    bad = 0
    for index, case in enumerate(cases):
        dist = case["dist"]
        params = dict(case["kwargs"])
        seed = 7000 + 17 * index
        quality, size = measure(mod, seed, dist=dist, **params)
        quality_ok = quality >= QUALITY_MIN
        size_ok = size <= SIZE_MAX
        print(
            "  dist=%d space=%s quality=%.4f (min %.2f %s) size=%d (max %d %s) %s"
            % (
                dist,
                params.get("space", "-"),
                quality,
                QUALITY_MIN,
                "ok" if quality_ok else "FAIL",
                size,
                SIZE_MAX,
                "ok" if size_ok else "FAIL",
                "ok" if quality_ok and size_ok else "FAIL",
            )
        )
        if not (quality_ok and size_ok):
            bad += 1
    print("  summary: %d/%d cases pass" % (len(cases) - bad, len(cases)))
    return 0 if bad == 0 else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="benchmark the current build")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args(argv)
    return run(args.scale)


if __name__ == "__main__":
    sys.exit(main())
