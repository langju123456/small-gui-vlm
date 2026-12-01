"""Kaggle script kernel body for step 2 (LoRA SFT, two seeds, then eval). Bundled by kaggle/build.py.

Data: 750 screenshots from each of four ZonUI-3B training sources (seed 0), points converted to
relative 0..1 using each file's own img_size. GPU 0 trains seed 0, GPU 1 trains seed 1, same data,
different order and LoRA init. Each adapter is then evaluated on ScreenSpot-v2 (all 1272) and the
step-1 ScreenSpot-Pro subset with exactly the step-1 protocol.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

OUT = Path("/kaggle/working/out")
DATA = Path("/kaggle/tmp/data")
BASE = "Qwen/Qwen2.5-VL-3B-Instruct"
PIP = ["transformers==4.51.3", "accelerate==1.6.0", "qwen-vl-utils==0.0.11", "peft==0.15.2"]
SMOKE = os.environ.get("SGV_SMOKE") == "1"
PER_SOURCE = 8 if SMOKE else 750
SOURCES = {
    "desktop": "showlab/ShowUI-desktop",
    "web": "zonghanHZH/ShowUI-web-8k",
    "mobile": "zonghanHZH/AMEX-8k",
    "mixed": "zonghanHZH/UGround-V1-8k",
}
TRAIN_MINUTES = 210
SMOKE_TRAIN = ["--max-samples", "16", "--accum", "4"] if SMOKE else []
SMOKE_EVAL = ["--limit", "30"] if SMOKE else []


def sh(cmd: str) -> str:
    print("$", cmd, flush=True)
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(res.stdout[-3000:], res.stderr[-3000:], flush=True)
    return res.stdout


def prepare_train() -> dict:
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    api = HfApi()
    rng = random.Random(0)
    info, rows = {}, []
    for src, repo in SOURCES.items():
        files = api.list_repo_files(repo, repo_type="dataset")
        metas = [f for f in files if f.startswith("metadata/") and f.endswith(".json")]
        meta = "metadata/hf_train.json" if "metadata/hf_train.json" in metas else metas[0]
        items = json.load(open(hf_hub_download(repo, meta, repo_type="dataset")))
        items = [it for it in items if it.get("element") and it.get("img_url")]
        # balanced sources (ZonUI samples each source equally): a small pool is drawn with replacement,
        # each visit then gets its own random subset of that screenshot's elements
        pick = rng.sample(items, PER_SOURCE) if len(items) >= PER_SOURCE else rng.choices(items, k=PER_SOURCE)
        local = Path(snapshot_download(repo, repo_type="dataset", max_workers=16,
                                       allow_patterns=sorted({f"images/{it['img_url']}" for it in pick})))
        kept = 0
        for it in pick:
            p = local / "images" / it["img_url"]
            if not p.exists():
                continue
            w, h = it["img_size"]
            els = []
            for e in it["element"]:
                pt = e.get("point")
                if not pt or not e.get("instruction"):
                    continue
                if max(pt) > 1.5:  # absolute pixels of the listed img_size -> relative
                    pt = [pt[0] / w, pt[1] / h]
                els.append({"instruction": e["instruction"], "point": pt})
            if els:
                rows.append({"image_path": str(p), "source": src, "element": els})
                kept += 1
        info[src] = {"repo": repo, "meta": meta, "pool": len(items), "picked": len(pick), "kept": kept,
                     "first_keys": sorted(items[0].keys()), "first_element_keys": sorted(items[0]["element"][0].keys())}
    json.dump(rows, open(DATA / "train.json", "w"))
    info["rows"] = len(rows)
    return info


def lane(gpu: int, seed: int) -> None:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": "/kaggle/working/src"}
    run = OUT / f"sft_seed{seed}"
    run.mkdir(parents=True, exist_ok=True)
    with open(run / "train.log", "w") as fh:
        rc = subprocess.run([sys.executable, "-m", "sgv.sft", "--model", BASE, "--train", str(DATA / "train.json"),
                             "--out", str(run), "--seed", str(seed), "--max-minutes", str(TRAIN_MINUTES)] + SMOKE_TRAIN,
                            env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    print(f"TRAIN seed{seed} rc={rc}", flush=True)
    if not (run / "adapter").exists():
        return
    for data in ("ss2", "pro"):
        f = DATA / f"{data}.json"
        if not f.exists():
            continue
        with open(run / f"eval_{data}.log", "w") as fh:
            rc = subprocess.run([sys.executable, "-m", "sgv.run_eval", "--model", BASE, "--processor", BASE,
                                 "--adapter", str(run / "adapter"), "--prompt", "zonui", "--data", str(f),
                                 "--out", str(run / f"eval_{data}")] + SMOKE_EVAL, env=env, stdout=fh,
                                stderr=subprocess.STDOUT).returncode
        print(f"EVAL seed{seed} {data} rc={rc}", flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    report: dict = {"started": time.time()}
    try:
        sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
        sh(f"{sys.executable} -m pip install -q " + " ".join(PIP))
        report["data_train"] = prepare_train()
        from sgv.data import prepare_data
        report["data_eval"] = prepare_data(DATA)
        json.dump(report, open(OUT / "report.json", "w"), indent=1, default=str)
        threads = [threading.Thread(target=lane, args=(g, g)) for g in (0, 1)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        report["result"] = "ok"
    except Exception:  # noqa: BLE001
        report["result"] = "error"
        report["error"] = traceback.format_exc()
    report["elapsed_s"] = round(time.time() - report["started"])
    json.dump(report, open(OUT / "report.json", "w"), indent=1, default=str)
    print("REPORT", json.dumps({k: report.get(k) for k in ("result", "elapsed_s")}), flush=True)


if __name__ == "__main__":
    main()
