"""Fixed ScreenSpot-v2 subset for the quantization step: 20 instructions per split (6 splits), seed 0."""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict


def make_subset(rows: list[dict], per_split: int = 20, seed: int = 0) -> list[dict]:
    by: dict = defaultdict(list)
    for r in rows:
        by[r["split"]].append(r)
    rng = random.Random(seed)
    out = []
    for k in sorted(by):
        out += rng.sample(by[k], min(per_split, len(by[k])))
    return out


if __name__ == "__main__":
    rows = json.load(open(sys.argv[1]))
    json.dump(make_subset(rows), open(sys.argv[2], "w"))
