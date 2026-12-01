"""Grounding eval with MLX on Apple silicon: accuracy, latency and peak memory for one model.

Same protocol as sgv.run_eval: the screenshot is resized with Qwen2.5-VL smart_resize (256-1280 visual
tokens) *before* it reaches the processor, so the model answers in pixels of that resized image and
the point is mapped back the same way. Runs under hard limits so the machine stays usable:
MLX memory limit (default 16 GB), small cache limit, batch 1; launch it with
`nice -n 15 taskpolicy -b`.

python -m sgv.mlx_eval --model mlx-community/Qwen2.5-VL-3B-Instruct-4bit --data subset.json --out DIR
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sgv.grounding import FACTOR, MAX_TOKENS, MIN_TOKENS, ZONUI_SYSTEM, inside, parse_point, smart_resize
from sgv.score import summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--memory-limit-gb", type=float, default=16.0)
    ap.add_argument("--cache-limit-gb", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=64)
    a = ap.parse_args()

    import mlx.core as mx
    from mlx_vlm import generate, load
    from PIL import Image

    mx.set_memory_limit(int(a.memory_limit_gb * 2**30))
    mx.set_cache_limit(int(a.cache_limit_gb * 2**30))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = json.load(open(a.data))
    min_px, max_px = MIN_TOKENS * FACTOR * FACTOR, MAX_TOKENS * FACTOR * FACTOR

    t0 = time.time()
    model, processor = load(a.model)
    load_s = time.time() - t0
    mx.reset_peak_memory()
    preds = []
    pf = open(out / "preds.jsonl", "w")
    for r in rows:
        img = Image.open(r["image_path"]).convert("RGB")
        w, h = img.size
        nh, nw = smart_resize(h, w, min_pixels=min_px, max_pixels=max_px)
        small = img.resize((nw, nh), Image.BICUBIC)
        small_path = out / "tmp.png"
        small.save(small_path)
        # same message layout as the transformers runs: system text, image, instruction
        msgs = [{"role": "user", "content": [{"type": "text", "text": ZONUI_SYSTEM}, {"type": "image"},
                                             {"type": "text", "text": r["instruction"]}]}]
        prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        t1 = time.time()
        res = generate(model, processor, prompt, image=[str(small_path)], max_tokens=a.max_tokens,
                       temperature=0.0, verbose=False)
        dt = time.time() - t1
        text = res.text if hasattr(res, "text") else str(res)
        pt = parse_point(text)
        pred = None
        if pt:
            x, y = pt[0] * w / nw, pt[1] * h / nh
            pred = (min(max(x, 0.0), w - 1.0), min(max(y, 0.0), h - 1.0))
        rec = {"uid": r["uid"], "split": r["split"], "answer": text, "point": pred, "parsed": pt is not None,
               "correct": bool(pred and inside(pred, r["box_xyxy"])), "seconds": round(dt, 3),
               "prompt_tps": getattr(res, "prompt_tps", None), "generation_tps": getattr(res, "generation_tps", None)}
        pf.write(json.dumps(rec) + "\n")
        pf.flush()
        preds.append(rec)
    s = summarize(preds)
    s.update({"model": a.model, "n_rows": len(rows), "load_seconds": round(load_s, 1),
              "peak_memory_gb": round(mx.get_peak_memory() / 2**30, 2),
              "memory_limit_gb": a.memory_limit_gb})
    json.dump(s, open(out / "summary.json", "w"), indent=1)
    print(json.dumps({k: s[k] for k in ("n", "accuracy", "ci95", "parse_fail", "median_seconds", "peak_memory_gb")}))


if __name__ == "__main__":
    main()
