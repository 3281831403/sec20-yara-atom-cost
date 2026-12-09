"""Atom table (current build).

One atom per family, picked by how often it shows up in that family's samples.
That is compact and it is enough while a family only has a single atom to offer.
"""

from __future__ import annotations

import struct

_FAMILIES = 6
_MAGIC = b"YA0"


def fit(samples):
    counts = {}
    for sample in samples:
        fam = int(sample["fam"])
        if fam < 0:
            continue
        for atom in sample["atoms"]:
            key = (fam, int(atom))
            counts[key] = counts.get(key, 0) + 1
    picks = []
    for fam in range(_FAMILIES):
        best = None
        best_n = -1
        for (owner, atom), seen in sorted(counts.items()):
            if owner != fam:
                continue
            if seen > best_n or (seen == best_n and best is not None and atom < best):
                best = atom
                best_n = seen
        if best is not None:
            picks.append(best)
    return {"atoms": sorted(set(picks))}


def score(model, queries):
    atoms = set(model["atoms"])
    out = []
    for query in queries:
        out.append(1 if any(int(a) in atoms for a in query["atoms"]) else 0)
    return out


def serialize(model):
    atoms = model["atoms"]
    body = b"".join(struct.pack("<H", atom) for atom in atoms)
    return _MAGIC + struct.pack("<H", len(atoms)) + body


def deserialize(data):
    if not data.startswith(_MAGIC) or len(data) < len(_MAGIC) + 2:
        raise ValueError("bad atom table")
    count = struct.unpack("<H", data[len(_MAGIC):len(_MAGIC) + 2])[0]
    start = len(_MAGIC) + 2
    if len(data) != start + 2 * count:
        raise ValueError("bad atom table")
    atoms = [struct.unpack("<H", data[start + 2 * i:start + 2 * i + 2])[0] for i in range(count)]
    return {"atoms": atoms}
