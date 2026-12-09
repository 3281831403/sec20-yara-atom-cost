"""Public acceptance tests for sec20-yara-atom-cost.

Every case restores the shipped table from its bytes and only then scores, so
the byte ceiling and the quality floor are both checked in the same run.
"""

from __future__ import annotations

import random

import yaraatom as mod

QUALITY_MIN = 0.82
SIZE_MAX = 120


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

def test_mixed_family_corpus():
    _assert_balanced(61, dist=0, space=36)

def test_noisy_family_corpus():
    _assert_balanced(62, dist=1, space=42)

def test_dense_family_corpus():
    _assert_balanced(63, dist=2, space=48)

def test_wide_family_corpus():
    _assert_balanced(64, dist=3, space=48, n_samples=1900, n_queries=760)

def test_atom_table_is_stable():
    first = measure(mod, 65, dist=1, space=42)
    second = measure(mod, 65, dist=1, space=42)
    assert first == second
    assert first[0] >= QUALITY_MIN
    assert first[1] <= SIZE_MAX
