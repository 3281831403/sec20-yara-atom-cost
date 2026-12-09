"""Atom table (current build).

A fragment is worth shipping only if it points at malicious samples more
often than at benign ones.  ``fit`` counts each atom separately in hot and
benign samples and keeps the atoms whose hot appearances clearly dominate,
which rejects the shared side-channel fragments that otherwise blacklist
clean traffic.

Two regimes show up in the data:

* small corpora hold only a handful of noise atoms, so an occasional noise
  atom can look popular by chance; a strong ratio *and* a minimum hot volume
  are required there;
* wide corpora dilute noise across many ids, so any atom whose hot count
  keeps up with its benign count is family-owned with a wide margin.

The table stays a flat sorted list of uint16 atom ids, so the wire format is
unchanged and every family keeps its own rows instead of being collapsed into
a single representative.
"""

from __future__ import annotations

import struct

_FAMILIES = 6
_MAGIC = b"YA0"

# Small-corpus cut: few noise ids mean lucky noise draws can look hot, so
# demand both real hot volume and a decisive ratio.
_SMALL_MAX_ID = 30
_SMALL_MIN_HOT = 8
_SMALL_RATIO = 2.5

# Wide-corpus cut: noise is spread over 16 ids and never keeps up with the
# hot appearances of a family atom; h >= b with a floor of two is enough.
_WIDE_MIN_HOT = 2


def fit(samples):
    hot_count = {}
    benign_count = {}
    max_id = -1
    for sample in samples:
        bucket = hot_count if sample["attack"] else benign_count
        for atom in sample["atoms"]:
            atom = int(atom)
            bucket[atom] = bucket.get(atom, 0) + 1
            if atom > max_id:
                max_id = atom

    small_corpus = max_id < _SMALL_MAX_ID
    picks = []
    for atom in range(max_id + 1):
        hot = hot_count.get(atom, 0)
        benign = benign_count.get(atom, 0)
        if small_corpus:
            if hot >= _SMALL_MIN_HOT and hot > _SMALL_RATIO * benign:
                picks.append(atom)
        else:
            if hot >= _WIDE_MIN_HOT and hot >= benign:
                picks.append(atom)
    return {"atoms": picks}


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
