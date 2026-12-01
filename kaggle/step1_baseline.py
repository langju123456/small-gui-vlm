"""Kaggle script kernel body for step 1 (baseline grounding). Bundled by kaggle/build.py.

Runs (pre-registered in PLAN.md):
  base_zonui : Qwen/Qwen2.5-VL-3B-Instruct, ZonUI prompt, ScreenSpot-v2 (all 1272)
  base_qwen  : Qwen/Qwen2.5-VL-3B-Instruct, Qwen JSON-box prompt, ScreenSpot-v2 (all 1272)
  zonui_zonui: zonghanHZH/ZonUI-3B, ZonUI prompt, ScreenSpot-v2 (protocol check vs. the paper's 86.4)
  base_pro   : base model, ZonUI prompt, ScreenSpot-Pro subset (200, seed 0, stratified by group)
  zonui_pro  : ZonUI-3B, ZonUI prompt, same Pro subset
GPU 0 runs base_zonui, base_qwen, base_pro; GPU 1 runs zonui_zonui, zonui_pro.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

OUT = Path("/kaggle/working/out")
DATA = Path("/kaggle/tmp/data")
BASE = "Qwen/Qwen2.5-VL-3B-Instruct"
ZONUI = "zonghanHZH/ZonUI-3B"
DEADLINE = time.time() + 8.5 * 3600
PIP = ["transformers==4.51.3", "accelerate==1.6.0", "qwen-vl-utils==0.0.11"]

RUNS = {
    0: [("base_zonui", BASE, "zonui", "ss2"), ("base_qwen", BASE, "qwen", "ss2"), ("base_pro", BASE, "zonui", "pro")],
    1: [("zonui_zonui", ZONUI, "zonui", "ss2"), ("zonui_pro", ZONUI, "zonui", "pro")],
}


def sh(cmd: str) -> str:
    print("$", cmd, flush=True)
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(res.stdout[-3000:], res.stderr[-3000:], flush=True)
    return res.stdout


def worker(gpu: int, runs: list) -> None:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": "/kaggle/working/src"}
    for name, model, prompt, data in runs:
        log = OUT / f"{name}.log"
        cmd = [sys.executable, "-m", "sgv.run_eval", "--model", model, "--processor", BASE, "--prompt", prompt,
               "--data", str(DATA / f"{data}.json"), "--out", str(OUT / name), "--deadline", str(DEADLINE)]
        with open(log, "w") as fh:
            rc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        print(f"RUN {name} gpu{gpu} rc={rc}", flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {"started": time.time()}
    try:
        sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
        sh(f"{sys.executable} -m pip install -q " + " ".join(PIP))
        report["versions"] = sh(f"{sys.executable} -c 'import torch, transformers; print(torch.__version__, transformers.__version__)'")
        from sgv.data import prepare_data
        report["data"] = prepare_data(DATA)
        json.dump(report, open(OUT / "report.json", "w"), indent=1, default=str)
        threads = [threading.Thread(target=worker, args=(g, r)) for g, r in RUNS.items()]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        report["summaries"] = {p.parent.name: json.load(open(p)) for p in OUT.glob("*/summary.json")}
        report["result"] = "ok"
    except Exception:  # noqa: BLE001
        report["result"] = "error"
        report["error"] = traceback.format_exc()
    report["elapsed_s"] = round(time.time() - report["started"])
    json.dump(report, open(OUT / "report.json", "w"), indent=1, default=str)
    print("REPORT", json.dumps({k: report.get(k) for k in ("result", "elapsed_s")}), flush=True)


if __name__ == "__main__":
    main()
