"""Atom table build for sec20-yara-atom-cost.

The table answers a single question: if these atoms appear in a sample, is the
sample malicious?  ``score`` ORs the atoms together, so its recall is bounded
by how many of a family's real atoms the table carries -- one atom per family
fires on only one of that family's eight candidates, which is why the
single-atom build bottoms out near 0.25.

So the build keeps *every* atom that is genuinely evidence of an attack and
drops the rest, globally rather than "N atoms per family":

* An atom is admitted only if it appears more often in attack samples than in
  clean ones, measured by its smoothed precision ``p / (p + n)``.  Atoms that
  are shared bypass fragments (common in clean traffic) fall below the line and
  never enter the table, so benign samples stop lighting up.
* Admitted atoms are ranked by smoothed attack-vs-clean log-odds and packed
  into the shipped byte budget, best evidence first.

Because the decision is per atom and global, duplicate atoms merged at compile
time are simply one strong entry instead of a collision that erases a family's
signature.  The workload atom values are small, so the base-128 varint wire
format below fits the whole table well under the byte ceiling.
"""

from __future__ import annotations

import math

_MAGIC = b"YA1"
_SIZE_MAX = 120
_HEADER = len(_MAGIC)
_BUDGET = _SIZE_MAX - _HEADER

# An atom must be present in attack samples far more often than in clean ones.
# 0.65 keeps every family-discriminative atom while excluding shared bypass
# fragments (which sit near the attack rate, i.e. < 0.5 precision).
_MIN_PRECISION = 0.65
_PR_ALPHA = 0.4      # smoothing for the precision estimate
_LO_ALPHA = 0.5      # smoothing for the log-odds ranking


def _varint_len(value: int) -> int:
    n = 1
    while value >= 0x80:
        value >>= 7
        n += 1
    return n


def _encode_atom(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _decode_atoms(data: bytes) -> list:
    atoms = []
    index = 0
    length = len(data)
    while index < length:
        value = 0
        shift = 0
        while True:
            if index >= length:
                raise ValueError("bad atom table")
            byte = data[index]
            index += 1
            value |= (byte & 0x7F) << shift
            if not byte & 0x80:
                break
            shift += 7
            if shift > 35:
                raise ValueError("bad atom table")
        atoms.append(value)
    return atoms


def _counts(samples):
    """Per-atom attack/clean sample counts and the two class totals."""
    positives = {}
    negatives = {}
    n_pos = 0
    n_neg = 0
    for sample in samples:
        atoms = sample["atoms"]
        attack = sample.get("attack", int(sample["fam"]) >= 0)
        if attack:
            n_pos += 1
            bucket = positives
        else:
            n_neg += 1
            bucket = negatives
        for atom in atoms:
            atom = int(atom)
            bucket[atom] = bucket.get(atom, 0) + 1
    return positives, negatives, n_pos, n_neg


def _ranked_atoms(samples):
    positives, negatives, n_pos, n_neg = _counts(samples)
    candidates = []
    for atom in set(positives) | set(negatives):
        p = positives.get(atom, 0)
        n = negatives.get(atom, 0)
        if p == 0:
            continue
        precision = (p + _PR_ALPHA) / (p + n + 2 * _PR_ALPHA)
        if precision < _MIN_PRECISION:
            continue
        log_odds = math.log((p + _LO_ALPHA) / (n_pos - p + _LO_ALPHA)) - math.log(
            (n + _LO_ALPHA) / (n_neg - n + _LO_ALPHA)
        )
        candidates.append((log_odds, p + n, atom))
    # Strongest evidence first; deterministic tie-breaks on support then value.
    candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return candidates


def fit(samples):
    chosen = []
    used = 0
    for _, _, atom in _ranked_atoms(samples):
        cost = _varint_len(atom)
        if used + cost > _BUDGET:
            continue
        chosen.append(atom)
        used += cost
    return {"atoms": sorted(chosen)}


def score(model, queries):
    atoms = set(int(atom) for atom in model["atoms"])
    return [1 if any(int(a) in atoms for a in query["atoms"]) else 0 for query in queries]


def serialize(model):
    body = b"".join(_encode_atom(int(atom)) for atom in model["atoms"])
    return _MAGIC + body


def deserialize(data):
    if not data.startswith(_MAGIC):
        raise ValueError("bad atom table")
    return {"atoms": _decode_atoms(bytes(data)[_HEADER:])}
