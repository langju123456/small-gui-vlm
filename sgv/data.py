"""Eval data shared by every step: ScreenSpot-v2 (all 1272) and the fixed ScreenSpot-Pro subset.

The Pro subset is drawn with seed 0, 200 instructions stratified by `group`; rebuilding it in a later
kernel gives the same rows because the annotation files and the sampling code are the same.
"""

from __future__ import annotations

import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path


def prepare_data(DATA: Path) -> dict:
    from huggingface_hub import hf_hub_download, snapshot_download

    info: dict = {}
    ss2 = DATA / "ss2"
    ss2.mkdir(parents=True, exist_ok=True)
    rows = []
    for plat in ("mobile", "desktop", "web"):
        p = hf_hub_download("OS-Copilot/ScreenSpot-v2", f"screenspot_{plat}_v2.json", repo_type="dataset")
        for i, r in enumerate(json.load(open(p))):
            rows.append({**r, "platform": plat, "uid": f"{plat}-{i:04d}"})
    info["ss2_first_row_keys"] = sorted(rows[0].keys())
    z = hf_hub_download("OS-Copilot/ScreenSpot-v2", "screenspotv2_image.zip", repo_type="dataset")
    with zipfile.ZipFile(z) as zf:
        zf.extractall(ss2)
    imgs = {p.name: p for p in ss2.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
    for r in rows:
        r["image_path"] = str(imgs[r["img_filename"]])
        r["box_xyxy"] = [r["bbox"][0], r["bbox"][1], r["bbox"][0] + r["bbox"][2], r["bbox"][1] + r["bbox"][3]]
        r["split"] = f"{r['platform']}-{r['data_type']}"
    json.dump(rows, open(DATA / "ss2.json", "w"))
    info["ss2_n"] = len(rows)

    ann_dir = Path(snapshot_download("likaixin/ScreenSpot-Pro", repo_type="dataset", allow_patterns=["annotations/*"]))
    pro = []
    for f in sorted((ann_dir / "annotations").glob("*.json")):
        for r in json.load(open(f)):
            pro.append({**r, "ann_file": f.name})
    info["pro_total"] = len(pro)
    info["pro_first_row_keys"] = sorted(pro[0].keys())
    by_group: dict = defaultdict(list)
    for r in pro:
        by_group[r.get("group", r["ann_file"])].append(r)
    rng = random.Random(0)
    groups = sorted(by_group)
    per = {g: max(1, round(200 * len(by_group[g]) / len(pro))) for g in groups}
    while sum(per.values()) > 200:
        g = max(per, key=per.get)
        per[g] -= 1
    while sum(per.values()) < 200:
        g = max(groups, key=lambda g: len(by_group[g]) - per[g])
        per[g] += 1
    subset = []
    for g in groups:
        subset += rng.sample(by_group[g], per[g])
    for i, r in enumerate(subset):
        p = hf_hub_download("likaixin/ScreenSpot-Pro", f"images/{r['img_filename']}", repo_type="dataset")
        r["image_path"] = p
        r["box_xyxy"] = list(r["bbox"])  # ScreenSpot-Pro boxes are x1, y1, x2, y2
        r["split"] = f"{r.get('group', '?')}-{r.get('ui_type', '?')}"
        r["uid"] = f"pro-{i:03d}"
    json.dump(subset, open(DATA / "pro.json", "w"))
    info["pro_subset_per_group"] = per
    return info
