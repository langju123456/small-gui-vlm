"""Scores from preds.jsonl: accuracy with a bootstrap 95% interval, per split, and paired differences."""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict


def bootstrap_ci(xs: list[float], n: int = 2000, seed: int = 0) -> list[float]:
    if not xs:
        return [float("nan"), float("nan")]
    rng = random.Random(seed)
    k = len(xs)
    means = sorted(sum(xs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return [round(means[int(0.025 * n)], 4), round(means[int(0.975 * n) - 1], 4)]


def summarize(preds: list[dict]) -> dict:
    xs = [1.0 if p["correct"] else 0.0 for p in preds]
    by: dict = defaultdict(list)
    for p, x in zip(preds, xs):
        by[p["split"]].append(x)
    secs = sorted(p["seconds"] for p in preds) or [0.0]
    return {
        "n": len(preds),
        "accuracy": round(sum(xs) / len(xs), 4) if xs else None,
        "ci95": bootstrap_ci(xs),
        "parse_fail": round(sum(1 for p in preds if not p["parsed"]) / len(preds), 4) if preds else None,
        "by_split": {k: {"n": len(v), "accuracy": round(sum(v) / len(v), 4)} for k, v in sorted(by.items())},
        "median_seconds": secs[len(secs) // 2],
    }


def paired_diff(a: list[dict], b: list[dict], n: int = 2000, seed: int = 0) -> dict:
    """b minus a on the samples both answered, bootstrap over samples."""
    ma = {p["uid"]: 1.0 if p["correct"] else 0.0 for p in a}
    mb = {p["uid"]: 1.0 if p["correct"] else 0.0 for p in b}
    uids = sorted(set(ma) & set(mb))
    d = [mb[u] - ma[u] for u in uids]
    return {"n": len(uids), "diff": round(sum(d) / len(d), 4) if d else None, "ci95": bootstrap_ci(d, n, seed)}


def load(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


if __name__ == "__main__":
    print(json.dumps(summarize(load(sys.argv[1])), indent=1))
